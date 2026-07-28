# coding=utf-8
# Copyright 2022 Microsoft Research, Inc. and The HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""One-dimensional ResNet with an MTLR survival head for ECG modeling.

This module contains

- the one-dimensional ResNet encoder;
- the Hugging Face-compatible ``ResNetModel``;
- the multi-event MTLR head used by the project;
- ``ResNetForSurvival_pretrained``, which supports both:
  - ECG-only pretraining with ``config.d_otherfeatures = 0``; and
  - downstream ECG + covariate training with ``config.d_otherfeatures > 0``.

"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Union

import torch
from torch import Tensor, nn
from transformers.activations import ACT2FN
from transformers.modeling_outputs import (
    BaseModelOutputWithNoAttention,
    BaseModelOutputWithPoolingAndNoAttention,
    ImageClassifierOutputWithNoAttention,
)
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import logging

from configuration_resnet import ResNetConfig
from survival_local.loss import mtlr_nll
from survival_local.survival import encode_survival


LOGGER = logging.get_logger(__name__)

# The released architecture expects a 12 x 4096 ECG and produces a final
# feature map of shape [batch, 320, 16].
ENCODER_OUTPUT_CHANNELS = 320
ENCODER_OUTPUT_LENGTH = 16
ENCODER_FLAT_FEATURES = ENCODER_OUTPUT_CHANNELS * ENCODER_OUTPUT_LENGTH


class ResNetConvLayer(nn.Module):
    """Conv1d followed by batch normalization and an optional activation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 17,
        stride: int = 1,
        padding: int = 8,
        activation: Optional[str] = "relu",
    ) -> None:
        super().__init__()
        self.convolution = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.normalization = nn.BatchNorm1d(out_channels)
        self.activation = (
            ACT2FN[activation] if activation is not None else nn.Identity()
        )

    def forward(self, input_tensor: Tensor) -> Tensor:
        hidden_state = self.convolution(input_tensor)
        hidden_state = self.normalization(hidden_state)
        return self.activation(hidden_state)


class ResNetConvOnlyLayer(nn.Module):
    """Conv1d without normalization or activation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 17,
        stride: int = 1,
        padding: int = 8,
    ) -> None:
        super().__init__()
        self.convolution = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )

    def forward(self, input_tensor: Tensor) -> Tensor:
        return self.convolution(input_tensor)


class ResNetEmbeddings(nn.Module):
    """Initial convolutional stem for a 12-lead ECG."""

    def __init__(self, config: ResNetConfig) -> None:
        super().__init__()
        self.embedder = ResNetConvLayer(
            config.num_channels,
            config.embedding_size,
            kernel_size=17,
            stride=4,
            padding=7,
            activation=None,
        )
        self.num_channels = int(config.num_channels)

    def forward(self, pixel_values: Tensor) -> Tensor:
        if pixel_values.ndim != 3:
            raise ValueError(
                "pixel_values must have shape [batch, channels, samples], "
                f"but received {tuple(pixel_values.shape)}."
            )
        if pixel_values.shape[1] != self.num_channels:
            raise ValueError(
                "The ECG channel dimension does not match the configuration: "
                f"received {pixel_values.shape[1]}, expected {self.num_channels}."
            )
        return self.embedder(pixel_values)


class ResNetShortCut(nn.Module):
    """Residual projection and architecture-specific temporal downsampling."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
    ) -> None:
        super().__init__()
        self.pooler = (
            nn.MaxPool1d(
                kernel_size=4,
                stride=4,
                padding=0,
                dilation=1,
                ceil_mode=False,
            )
            if out_channels != ENCODER_OUTPUT_CHANNELS
            else nn.Identity()
        )
        self.convolution = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=1,
            stride=stride,
            bias=False,
        )

    def forward(self, input_tensor: Tensor) -> Tensor:
        return self.convolution(self.pooler(input_tensor))


class ResNetBasicLayer(nn.Module):
    """Residual block used by the released one-dimensional ResNet."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        padding: int = 7,
        activation: str = "relu",
        dropout_rate: float = 0.2,
    ) -> None:
        super().__init__()
        del activation  # The original residual block has no post-add activation.

        should_apply_shortcut = in_channels != out_channels or stride != 1
        self.shortcut = (
            ResNetShortCut(in_channels, out_channels, stride=1)
            if should_apply_shortcut
            else nn.Identity()
        )

        self.layer1 = nn.Sequential(
            ResNetConvLayer(
                in_channels,
                out_channels,
                stride=1,
                padding=8,
            ),
            nn.Dropout(dropout_rate),
        )
        self.layer2_conv = nn.Sequential(
            ResNetConvOnlyLayer(
                out_channels,
                out_channels,
                stride=stride,
                padding=padding,
            )
        )
        self.layer2_ext = nn.Sequential(
            nn.BatchNorm1d(out_channels),
            nn.Dropout(dropout_rate),
        )

    def forward(self, hidden_state: Tensor) -> Tensor:
        residual = self.shortcut(hidden_state)
        hidden_state = self.layer1(hidden_state)
        hidden_state = self.layer2_conv(hidden_state)
        hidden_state = hidden_state + residual
        return self.layer2_ext(hidden_state)


class ResNetBottleNeckLayer(nn.Module):
    """Optional bottleneck residual block supported by ``ResNetConfig``."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        activation: str = "relu",
        reduction: int = 4,
        downsample_in_bottleneck: bool = False,
    ) -> None:
        super().__init__()

        should_apply_shortcut = in_channels != out_channels or stride != 1
        reduced_channels = out_channels // reduction

        self.shortcut = (
            ResNetShortCut(in_channels, out_channels, stride=stride)
            if should_apply_shortcut
            else nn.Identity()
        )
        self.layer = nn.Sequential(
            ResNetConvLayer(
                in_channels,
                reduced_channels,
                kernel_size=1,
                stride=stride if downsample_in_bottleneck else 1,
            ),
            ResNetConvLayer(
                reduced_channels,
                reduced_channels,
                stride=stride if not downsample_in_bottleneck else 1,
            ),
            ResNetConvLayer(
                reduced_channels,
                out_channels,
                kernel_size=1,
                activation=None,
            ),
        )
        self.activation = ACT2FN[activation]

    def forward(self, hidden_state: Tensor) -> Tensor:
        residual = self.shortcut(hidden_state)
        hidden_state = self.layer(hidden_state)
        return self.activation(hidden_state + residual)


class ResNetStage(nn.Module):
    """A stage composed of stacked residual blocks."""

    def __init__(
        self,
        config: ResNetConfig,
        in_channels: int,
        out_channels: int,
        stride: int = 4,
        padding: int = 7,
        depth: int = 2,
    ) -> None:
        super().__init__()

        if depth < 1:
            raise ValueError("Each ResNet stage must contain at least one block.")

        if config.layer_type == "bottleneck":
            first_layer: nn.Module = ResNetBottleNeckLayer(
                in_channels,
                out_channels,
                stride=stride,
                activation=config.hidden_act,
                downsample_in_bottleneck=config.downsample_in_bottleneck,
            )
            remaining_layers = [
                ResNetBottleNeckLayer(
                    out_channels,
                    out_channels,
                    activation=config.hidden_act,
                )
                for _ in range(depth - 1)
            ]
        else:
            first_layer = ResNetBasicLayer(
                in_channels,
                out_channels,
                stride=stride,
                padding=padding,
                activation=config.hidden_act,
            )
            remaining_layers = [
                ResNetBasicLayer(
                    out_channels,
                    out_channels,
                    activation=config.hidden_act,
                )
                for _ in range(depth - 1)
            ]

        self.layers = nn.Sequential(first_layer, *remaining_layers)

    def forward(self, input_tensor: Tensor) -> Tensor:
        return self.layers(input_tensor)


class ResNetEncoder(nn.Module):
    """Stacked one-dimensional ResNet stages."""

    def __init__(self, config: ResNetConfig) -> None:
        super().__init__()

        if len(config.hidden_sizes) != len(config.depths):
            raise ValueError(
                "config.hidden_sizes and config.depths must have the same length."
            )
        if not config.hidden_sizes:
            raise ValueError("The ResNet configuration contains no stages.")

        stages: List[nn.Module] = [
            ResNetStage(
                config,
                config.embedding_size,
                config.hidden_sizes[0],
                stride=4 if config.downsample_in_first_stage else 1,
                padding=7 if config.downsample_in_first_stage else 8,
                depth=config.depths[0],
            )
        ]

        final_stage_index = len(config.depths) - 1
        for stage_index, (in_channels, out_channels, depth) in enumerate(
            zip(
                config.hidden_sizes[:-1],
                config.hidden_sizes[1:],
                config.depths[1:],
            ),
            start=1,
        ):
            is_final_stage = stage_index == final_stage_index
            stages.append(
                ResNetStage(
                    config,
                    in_channels,
                    out_channels,
                    stride=1 if is_final_stage else 4,
                    padding=8 if is_final_stage else 7,
                    depth=depth,
                )
            )

        self.stages = nn.ModuleList(stages)

    def forward(
        self,
        hidden_state: Tensor,
        output_hidden_states: bool = False,
        return_dict: bool = True,
    ) -> Union[BaseModelOutputWithNoAttention, tuple[Tensor, ...]]:
        hidden_states = () if output_hidden_states else None

        for stage_module in self.stages:
            if output_hidden_states:
                hidden_states = hidden_states + (hidden_state,)
            hidden_state = stage_module(hidden_state)

        if output_hidden_states:
            hidden_states = hidden_states + (hidden_state,)

        if not return_dict:
            return tuple(
                value
                for value in (hidden_state, hidden_states)
                if value is not None
            )

        return BaseModelOutputWithNoAttention(
            last_hidden_state=hidden_state,
            hidden_states=hidden_states,
        )


class ResNetPreTrainedModel(PreTrainedModel):
    """Base class providing configuration and weight initialization."""

    config_class = ResNetConfig
    base_model_prefix = "resnet"
    main_input_name = "pixel_values"
    _no_split_modules = ["ResNetConvLayer", "ResNetShortCut"]

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Conv1d):
            nn.init.kaiming_normal_(
                module.weight,
                mode="fan_out",
                nonlinearity="relu",
            )
        elif isinstance(module, nn.Linear):
            nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5))
            if module.bias is not None:
                fan_in, _ = nn.init._calculate_fan_in_and_fan_out(
                    module.weight
                )
                bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
                nn.init.uniform_(module.bias, -bound, bound)
        elif isinstance(module, (nn.BatchNorm1d, nn.GroupNorm)):
            if module.weight is not None:
                nn.init.constant_(module.weight, 1)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)


class ResNetModel(ResNetPreTrainedModel):
    """One-dimensional ResNet encoder without a prediction head."""

    def __init__(self, config: ResNetConfig) -> None:
        super().__init__(config)
        self.embedder = ResNetEmbeddings(config)
        self.encoder = ResNetEncoder(config)
        self.post_init()

    def forward(
        self,
        pixel_values: Tensor,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[
        BaseModelOutputWithPoolingAndNoAttention,
        tuple[Tensor, ...],
    ]:
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        return_dict = (
            return_dict
            if return_dict is not None
            else self.config.use_return_dict
        )

        embedding_output = self.embedder(pixel_values)
        encoder_outputs = self.encoder(
            embedding_output,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        last_hidden_state = encoder_outputs[0]
        pooled_output = last_hidden_state

        if not return_dict:
            return (
                last_hidden_state,
                pooled_output,
                *encoder_outputs[1:],
            )

        return BaseModelOutputWithPoolingAndNoAttention(
            last_hidden_state=last_hidden_state,
            pooler_output=pooled_output,
            hidden_states=encoder_outputs.hidden_states,
        )


class mtlr_me(nn.Module):
    """Multi-event MTLR head.
    """

    def __init__(
        self,
        in_features: int,
        num_time_bins_list: Sequence[int],
        config: Any,
        num_events: int = 1,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()

        del config  # Retained in the signature for checkpoint/API compatibility.

        if num_events != len(num_time_bins_list):
            raise ValueError(
                "num_events must equal the number of supplied time-bin counts."
            )

        self.in_features = int(in_features)
        self.num_time_bins_list = [
            int(num_time_bins) for num_time_bins in num_time_bins_list
        ]
        self.num_events = int(num_events)

        self.mtlr_weight_list = nn.ParameterList()
        self.mtlr_bias_list = nn.ParameterList()
        self.G_list = nn.ParameterList()

        for num_time_bins in self.num_time_bins_list:
            if num_time_bins < 2:
                raise ValueError(
                    "Each MTLR outcome must contain at least two intervals."
                )

            weight = torch.zeros(
                self.in_features,
                num_time_bins - 1,
                dtype=dtype,
            )
            bias = torch.zeros(num_time_bins - 1, dtype=dtype)
            coding_matrix = torch.tril(
                torch.ones(
                    num_time_bins - 1,
                    num_time_bins,
                    dtype=dtype,
                )
            )

            self.mtlr_weight_list.append(nn.Parameter(weight))
            self.mtlr_bias_list.append(nn.Parameter(bias))
            self.G_list.append(nn.Parameter(coding_matrix))

        self.reset_parameters()

    def forward(self, features: Tensor) -> List[Tensor]:
        if features.ndim != 2:
            raise ValueError(
                "MTLR input must have shape [batch, features], "
                f"but received {tuple(features.shape)}."
            )
        if features.shape[1] != self.in_features:
            raise ValueError(
                "MTLR feature width does not match the configured input: "
                f"received {features.shape[1]}, expected {self.in_features}."
            )

        results: List[Tensor] = []
        for weight, bias, coding_matrix in zip(
            self.mtlr_weight_list,
            self.mtlr_bias_list,
            self.G_list,
        ):
            interval_logits = features @ weight + bias
            results.append(interval_logits @ coding_matrix)
        return results

    def reset_parameters(self) -> None:
        for weight in self.mtlr_weight_list:
            nn.init.xavier_normal_(weight)
        for bias in self.mtlr_bias_list:
            nn.init.constant_(bias, 0.0)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"num_time_bins={self.num_time_bins_list}"
        )


class ResNetForSurvival_pretrained(ResNetPreTrainedModel):
    """ResNet encoder with configurable covariate fusion and an MTLR head.

    Set ``config.d_otherfeatures = 0`` for ECG-only pretraining. Set it to the
    number of additional covariates for downstream fusion models.

    The class is always initialized from configuration. Downstream scripts
    should load only the saved encoder state into ``model.resnet`` after model
    construction.
    """

    def __init__(
        self,
        config: ResNetConfig,
        time_bin_list: Optional[Sequence[Any]] = None,
    ) -> None:
        super().__init__(config)

        if int(config.num_labels) <= 0:
            raise ValueError("config.num_labels must be positive.")
        if int(config.d_otherfeatures) < 0:
            raise ValueError("config.d_otherfeatures cannot be negative.")
        if int(config.n_events) != len(config.num_time_bins_list):
            raise ValueError(
                "config.n_events must match config.num_time_bins_list."
            )

        self.num_labels = int(config.num_labels)
        self.time_bin_list = (
            list(time_bin_list) if time_bin_list is not None else None
        )

        self.resnet = ResNetModel(config)
        self.Flatten = nn.Flatten()

        dropout_rate = float(
            getattr(config, "config_mtlr", {}).get("dropout_rate", 0.2)
        )
        if not 0.0 <= dropout_rate < 1.0:
            raise ValueError("The configured dropout rate must lie in [0, 1).")

        self.classifier = nn.Sequential(
            nn.Linear(ENCODER_FLAT_FEATURES, self.num_labels),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        )

        fusion_width = self.num_labels + int(config.d_otherfeatures)
        self.intermediate_layers = nn.Sequential(
            nn.Linear(
                fusion_width,
                int(config.d_model_classification1),
            ),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(
                int(config.d_model_classification1),
                int(config.d_model_classification2),
            ),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        )

        self.me_model = mtlr_me(
            in_features=int(config.d_model_classification2),
            num_time_bins_list=config.num_time_bins_list,
            num_events=int(config.n_events),
            config=config.config_mtlr,
            dtype=torch.float32,
        )

        self.post_init()

    def _prepare_additional_features(
        self,
        additionalfeatures: Optional[Tensor],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[Tensor]:
        expected_width = int(self.config.d_otherfeatures)

        if expected_width == 0:
            return None
        if additionalfeatures is None:
            raise ValueError(
                "additionalfeatures must be supplied when "
                f"config.d_otherfeatures={expected_width}."
            )
        if additionalfeatures.ndim != 2:
            raise ValueError(
                "additionalfeatures must have shape [batch, features], "
                f"but received {tuple(additionalfeatures.shape)}."
            )
        if additionalfeatures.shape != (batch_size, expected_width):
            raise ValueError(
                "additionalfeatures has the wrong shape: "
                f"received {tuple(additionalfeatures.shape)}, expected "
                f"({batch_size}, {expected_width})."
            )

        return additionalfeatures.to(device=device, dtype=dtype)

    def _compute_survival_loss(
        self,
        logits: Sequence[Tensor],
        labels: Sequence[Tensor],
    ) -> Tensor:
        if self.time_bin_list is None:
            raise ValueError(
                "time_bin_list is required when survival labels are supplied."
            )
        if len(labels) != 2:
            raise ValueError(
                "labels must contain [event_time, event_indicator]."
            )
        if len(logits) != len(self.time_bin_list):
            raise ValueError(
                "The number of MTLR outputs does not match time_bin_list."
            )

        times = labels[0].reshape(-1)
        events = labels[1].reshape(-1)
        if times.shape != events.shape:
            raise ValueError(
                "Event times and event indicators must have the same shape."
            )

        loss = logits[0].new_zeros(())
        for event_index, (event_logits, time_bins) in enumerate(
            zip(logits, self.time_bin_list)
        ):

            if len(logits) == 1:
                event_times = times
                event_indicators = events
            else:
                if labels[0].ndim != 2 or labels[1].ndim != 2:
                    raise ValueError(
                        "Multi-event labels must have shape [batch, events]."
                    )
                event_times = labels[0][:, event_index]
                event_indicators = labels[1][:, event_index]

            target = encode_survival(
                event_times.detach().cpu(),
                event_indicators.detach().cpu(),
                time_bins,
            ).to(
                device=event_logits.device,
                dtype=event_logits.dtype,
            )
            event_indicators = event_indicators.to(
                device=event_logits.device,
                dtype=event_logits.dtype,
            )

            loss = loss + mtlr_nll(
                logits=event_logits,
                target=target,
                event=event_indicators,
                model=self.me_model,
                C1=self.config.C1,
                average=False,
            )

        return loss

    def forward(
        self,
        pixel_values: Optional[Tensor] = None,
        additionalfeatures: Optional[Tensor] = None,
        labels: Optional[Sequence[Tensor]] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **unused_kwargs: Any,
    ) -> Union[
        ImageClassifierOutputWithNoAttention,
        tuple[Any, ...],
    ]:
        del unused_kwargs

        if pixel_values is None:
            raise ValueError("pixel_values must be supplied.")

        return_dict = (
            return_dict
            if return_dict is not None
            else self.config.use_return_dict
        )

        outputs = self.resnet(
            pixel_values,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        pooled_output = outputs.pooler_output if return_dict else outputs[1]

        flattened = self.Flatten(pooled_output)
        if flattened.shape[1] != ENCODER_FLAT_FEATURES:
            raise ValueError(
                "Unexpected encoder output size after flattening: "
                f"received {flattened.shape[1]}, expected "
                f"{ENCODER_FLAT_FEATURES}. Confirm that ECG inputs have "
                "shape [batch, 12, 4096] and that the released ResNet "
                "configuration is being used."
            )

        features = self.classifier(flattened)
        additionalfeatures = self._prepare_additional_features(
            additionalfeatures,
            batch_size=features.shape[0],
            device=features.device,
            dtype=features.dtype,
        )
        if additionalfeatures is not None:
            features = torch.cat(
                (features, additionalfeatures),
                dim=1,
            )

        features = self.intermediate_layers(features)
        logits = self.me_model(features)

        loss = (
            self._compute_survival_loss(logits, labels)
            if labels is not None
            else None
        )

        if not return_dict:
            output = (logits,) + outputs[2:]
            return (loss,) + output if loss is not None else output

        return ImageClassifierOutputWithNoAttention(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
        )


__all__ = [
    "ResNetModel",
    "ResNetPreTrainedModel",
    "ResNetForSurvival_pretrained",
]
