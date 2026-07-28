#!/usr/bin/env python3
"""Fine-tune CARDIA-ECG for MACE-free or CVD-free survival prediction.

This script intentionally contains only model-development code. Final test-set
inference, bootstrap confidence intervals should be performed in a separate evaluation script.

The ECG arrays loaded by this script must already have undergone the separate
ECG preprocessing pipeline described in the manuscript.

The directory supplied through ``--encoder-path`` must contain the ResNet
encoder from CARDIA-ECG-A saved with ``model.resnet.save_pretrained(...)``.
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset
from transformers import (
    EarlyStoppingCallback,
    EvalPrediction,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

import modeling_resnet2 as modeling_resnet
from configuration_resnet import ResNetConfig
from SurvivalEVAL.Evaluator import LifelinesEvaluator
from survival_local.torchmtlr.model import mtlr_survival
#from ecg_io import load_ecg_tensor, sample_one_row_per_patient
print(
    "Imported modeling_resnet2 from:",
    modeling_resnet.__file__,
)


LOGGER = logging.getLogger("cardia_ecg.finetune")

FEATURE_COLUMNS: Tuple[str, ...] = ("SEX", "age_ecg")
TIME_COLUMN = "MACE time"
EVENT_COLUMN = "MACE event"
ECG_ID_COLUMN = "ecgId"
PATIENT_ID_COLUMN = "PATID"
EXPECTED_MTLR_INTERVALS = 304


def is_main_process() -> bool:
    """Return True only for rank 0 under torchrun/DDP."""

    return int(os.environ.get("RANK", "0")) == 0


@dataclass(frozen=True)
class CohortSpec:
    """Paths and eligibility rule for a downstream cohort."""

    cohort_path: str
    split_path: str
    time_bins_path: str
    eligibility_time_column: str
    default_output_dir: str

# UPDATE PATH LOCATIONS CORRECTLY (I am putting )
COHORTS: Mapping[str, CohortSpec] = {
    "no_prior_mace": CohortSpec(
        cohort_path=(
            "data/cohorts/no_prior_mace_cohort.pkl"
        ),
        split_path=(
            "data/splits/no_prior_mace_split.pkl"
        ),
        time_bins_path=(
            "data/time_bins/mtlr_time_bins.pkl"
        ),
        eligibility_time_column="Time_until_MACE",
        default_output_dir="outputs/no_prior_mace",
    ),
    "no_prior_cvd": CohortSpec(
        cohort_path=(
            "data/cohorts/no_prior_cvd_cohort.pkl"
        ),
        split_path=(
             "data/splits/no_prior_cvd_shared_test_split.pkl"
        ),
        
        time_bins_path=(
           "data/time_bins/mtlr_time_bins.pkl"
        ),
        eligibility_time_column="Time_until_MACE",
        default_output_dir="outputs/no_prior_cvd",
    ),
}


@dataclass
class SplitData:
    """Patient-disjoint development and held-out test splits."""

    additionalfeatures_dev: pd.DataFrame
    train_df: pd.DataFrame
    additionalfeatures_train: pd.DataFrame
    y_train: pd.DataFrame
    val_df: pd.DataFrame
    additionalfeatures_val: pd.DataFrame
    y_val: pd.DataFrame
    test_df: pd.DataFrame
    additionalfeatures_test: pd.DataFrame
    y_test: pd.DataFrame


@dataclass
class RunMetadata:
    cohort: str
    cohort_path: str
    split_path: str
    encoder_path: str
    encoder_source: str
    config_path: str
    time_bins_path: str
    output_dir: str
    feature_columns: List[str]
    freeze_encoder: bool
    seed: int
    train_ecgs: int
    validation_ecgs: int
    test_ecgs: int
    train_patients: int
    validation_patients: int
    test_patients: int


def load_pickle(path: Path) -> Any:
    """Load a pickle file with an explicit existence check."""

    if not path.is_file():
        raise FileNotFoundError(f"Required file does not exist: {path}")
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="utf-8")


def save_pickle(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)



def load_split(path: Path) -> SplitData:
    """Load the fixed 60/10/30 patient-level split artifact."""

    payload = load_pickle(path)
    if not isinstance(payload, (tuple, list)) or len(payload) != 10:
        raise ValueError(
            "The split pickle must contain exactly 10 objects: development features, "
            "train dataframe/features/labels, validation dataframe/features/labels, "
            "and test dataframe/features/labels."
        )
    split = SplitData(*payload)
    validate_split(split)
    return split


def _patient_ids(df: pd.DataFrame, split_name: str) -> set:
    if PATIENT_ID_COLUMN not in df.columns:
        raise ValueError(f"{split_name} dataframe is missing {PATIENT_ID_COLUMN!r}.")
    return set(df[PATIENT_ID_COLUMN].dropna().unique())


def validate_split(split: SplitData) -> None:
    """Check schema, index alignment, and patient-level disjointness."""

    for name, df in (
        ("train", split.train_df),
        ("validation", split.val_df),
        ("test", split.test_df),
    ):
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"{name}_df must be a pandas DataFrame.")
        missing = {ECG_ID_COLUMN, PATIENT_ID_COLUMN}.difference(df.columns)
        if missing:
            raise ValueError(f"{name}_df is missing columns: {sorted(missing)}")
        if df[ECG_ID_COLUMN].duplicated().any():
            raise ValueError(f"{name}_df contains duplicate {ECG_ID_COLUMN} values.")

    train_patients = _patient_ids(split.train_df, "train")
    val_patients = _patient_ids(split.val_df, "validation")
    test_patients = _patient_ids(split.test_df, "test")

    overlaps = {
        "train-validation": train_patients & val_patients,
        "train-test": train_patients & test_patients,
        "validation-test": val_patients & test_patients,
    }
    overlap_counts = {name: len(ids) for name, ids in overlaps.items() if ids}
    if overlap_counts:
        raise ValueError(f"Patient overlap detected across splits: {overlap_counts}")

    for name, frame, expected_df in (
        ("training features", split.additionalfeatures_train, split.train_df),
        ("validation features", split.additionalfeatures_val, split.val_df),
        ("test features", split.additionalfeatures_test, split.test_df),
        ("training labels", split.y_train, split.train_df),
        ("validation labels", split.y_val, split.val_df),
        ("test labels", split.y_test, split.test_df),
    ):
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{name} must be a pandas DataFrame.")
        missing_ids = set(expected_df[ECG_ID_COLUMN]).difference(frame.index)
        if missing_ids:
            example = next(iter(missing_ids))
            raise ValueError(f"{name} is not indexed by ECG ID; missing example: {example}")

    for name, labels in (
        ("training labels", split.y_train),
        ("validation labels", split.y_val),
        ("test labels", split.y_test),
    ):
        missing = {TIME_COLUMN, EVENT_COLUMN}.difference(labels.columns)
        if missing:
            raise ValueError(f"{name} is missing columns: {sorted(missing)}")

    LOGGER.info(
        "Loaded split: train=%s ECGs/%s patients; validation=%s ECGs/%s patients; "
        "test=%s ECGs/%s patients",
        f"{len(split.train_df):,}",
        f"{len(train_patients):,}",
        f"{len(split.val_df):,}",
        f"{len(val_patients):,}",
        f"{len(split.test_df):,}",
        f"{len(test_patients):,}",
    )


def _encode_sex(
    series: pd.Series,
    split_name: str,
) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(np.float32)

    return series.map(
        {
            "M": 1,
            "F": 0,
        }
    ).astype(np.float32)


def fit_feature_preprocessor(
    split: SplitData,
    feature_columns: Sequence[str],
) -> Tuple[Pipeline, List[str], Dict[str, pd.DataFrame]]:
    """

    Sex is encoded as F=0/M=1. Missing age was excluded before creation of the
    fixed split. Zero-variance variables are identified on the development set,
    while mean imputation and standardization are fit on the training split only.
    """

    requested_columns = list(feature_columns)
    frames = {
        "development": split.additionalfeatures_dev.copy(),
        "training": split.additionalfeatures_train.copy(),
        "validation": split.additionalfeatures_val.copy(),
        "test": split.additionalfeatures_test.copy(),
    }

    for name, frame in frames.items():
        missing = set(requested_columns).difference(frame.columns)
        if missing:
            raise ValueError(f"{name} feature matrix is missing: {sorted(missing)}")
        frame.loc[:, "SEX"] = _encode_sex(frame["SEX"], name)

    zero_variance = [
        column
        for column in requested_columns
        if frames["development"][column].nunique(dropna=False) <= 1
    ]
    used_columns = [
        column for column in requested_columns if column not in zero_variance
    ]
    if zero_variance:
        LOGGER.warning(
            "Dropping zero-variance development features: %s",
            zero_variance,
        )
    if not used_columns:
        raise ValueError("No requested features remain after preprocessing.")

    train_ids = split.train_df[ECG_ID_COLUMN].tolist()
    val_ids = split.val_df[ECG_ID_COLUMN].tolist()
    test_ids = split.test_df[ECG_ID_COLUMN].tolist()

    x_train = frames["training"].loc[train_ids, used_columns].astype(np.float32)
    x_val = frames["validation"].loc[val_ids, used_columns].astype(np.float32)
    x_test = frames["test"].loc[test_ids, used_columns].astype(np.float32)

    preprocessor = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor.fit(x_train)

    def transform(frame: pd.DataFrame) -> pd.DataFrame:
        values = preprocessor.transform(frame)
        result = pd.DataFrame(
            values,
            index=frame.index,
            columns=used_columns,
            dtype=np.float32,
        )
        if not np.isfinite(result.to_numpy()).all():
            raise ValueError("Non-finite values remain after feature preprocessing.")
        return result

    return preprocessor, used_columns, {
        "train": transform(x_train),
        "validation": transform(x_val),
        "test": transform(x_test),
    }


def load_time_bins(path: Path) -> List[np.ndarray]:
    """Load the fixed common MTLR time grid used in the reported models."""

    raw_bins = load_pickle(path)
    if torch.is_tensor(raw_bins):
        raw_bins = raw_bins.detach().cpu().numpy()
    if isinstance(raw_bins, np.ndarray) and raw_bins.ndim == 1:
        raw_bins = [raw_bins]
    if not isinstance(raw_bins, (list, tuple)) or len(raw_bins) != 1:
        raise ValueError(
            "The time-bin pickle must contain one single-event time-bin array."
        )

    values = raw_bins[0]
    if torch.is_tensor(values):
        values = values.detach().cpu().numpy()
    bins = np.asarray(values, dtype=np.float32).reshape(-1)

    if bins.size == 0:
        raise ValueError("The MTLR time-bin array is empty.")
    if not np.isfinite(bins).all():
        raise ValueError("MTLR time bins contain NaN or infinite values.")
    if bins[0] <= 0 or np.any(np.diff(bins) <= 0):
        raise ValueError("MTLR finite cutpoints must be positive and strictly increasing.")
    if bins.size + 1 != EXPECTED_MTLR_INTERVALS:
        raise ValueError(
            f"Expected {EXPECTED_MTLR_INTERVALS} MTLR intervals, "
            f"but the supplied file defines {bins.size + 1}."
        )

    LOGGER.info("Loaded fixed MTLR time bins from %s", path)
    return [bins]


class ECGDataset(Dataset):
    """ECG-instance dataset used for model fitting."""

    def __init__(
        self,
        df: pd.DataFrame,
        labels: pd.DataFrame,
        additional_features: pd.DataFrame,
        np_path_template: str,
        input_size: int = 4096,
    ) -> None:
        self.df = df.reset_index(drop=True).copy()
        self.labels = labels
        self.additional_features = additional_features
        self.np_path_template = np_path_template
        self.input_size = input_size

    def __len__(self) -> int:
        return len(self.df)

    def _load_ecg(self, ecg_id: str) -> torch.Tensor:
        path = Path(
            self.np_path_template % ecg_id
        )
    
        ecg = np.load(
            path,
            allow_pickle=False,
        )
    
        return torch.as_tensor(
            ecg,
            dtype=torch.float32,
        )

    def __getitem__(self, index: int) -> Dict[str, Any]:
        row = self.df.iloc[index]
        ecg_id = row[ECG_ID_COLUMN]

        try:
            ecg = self._load_ecg(ecg_id)
        except Exception:
            new_index = (index + 1) % len(self)
            return self.__getitem__(new_index)

        label_row = self.labels.loc[ecg_id]
        feature_values = self.additional_features.loc[
            ecg_id
        ].to_numpy(dtype=np.float32)

        return {
            "leads": ecg,
            "additionalfeatures": torch.as_tensor(
                feature_values,
                dtype=torch.float32,
            ),
            "time": torch.tensor(
                float(label_row[TIME_COLUMN]),
                dtype=torch.float32,
            ),
            "event": torch.tensor(
                float(label_row[EVENT_COLUMN]),
                dtype=torch.float32,
            ),
            "PATID": row[PATIENT_ID_COLUMN],
            "ecgId": ecg_id,
        }


class OneECGPerPatientDataset(ECGDataset):
    """Deterministically resampled validation dataset with one ECG per patient."""

    def __init__(self, *args: Any, seed: int = 42, **kwargs: Any) -> None:
        source_df = kwargs["df"] if "df" in kwargs else args[0]
        self.full_df = source_df.copy()
        self.base_seed = seed
        self.resample_index = 0
        super().__init__(*args, **kwargs)
        self.resample(0)

    def resample(self, resample_index: int) -> None:
        self.resample_index = resample_index
    
        rng = np.random.RandomState(
            self.base_seed + resample_index
        )
    
        sampled = (
            self.full_df.groupby(
                PATIENT_ID_COLUMN,
                group_keys=False,
            )
            .apply(
                lambda group: group.sample(
                    n=1,
                    random_state=rng,
                )
            )
            .reset_index(drop=True)
        )
    
        self.df = sampled


class ECGDataCollator:
    """Batch ECG waveforms, demographic covariates, and survival labels."""

    def __call__(
        self,
        features: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
        return {
            "pixel_values": torch.stack(
                [item["leads"] for item in features]
            ),
            "additionalfeatures": torch.stack(
                [item["additionalfeatures"] for item in features]
            ),
            "labels": [
                torch.stack([item["time"] for item in features]),
                torch.stack([item["event"] for item in features]),
            ],
        }

class ResampleValidationCallback(TrainerCallback):
    """Select a reproducible new ECG per validation patient after each evaluation."""

    def __init__(self, validation_dataset: OneECGPerPatientDataset) -> None:
        self.validation_dataset = validation_dataset
        self.evaluation_count = 0

    def on_evaluate(self, args: TrainingArguments, state: Any, control: Any, **kwargs: Any) -> None:
        self.evaluation_count += 1
        self.validation_dataset.resample(self.evaluation_count)


class ValidationMetricPrinterCallback(TrainerCallback):
    """Print validation AUROC at 2, 5, and 10 years after each evaluation."""

    @staticmethod
    def _format(metrics: Mapping[str, Any], name: str) -> str:
        value = metrics.get(name)
        if value is None or not np.isfinite(float(value)):
            return "NA"
        return f"{float(value):.4f}"

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: Any,
        control: Any,
        metrics: Optional[Dict[str, float]] = None,
        **kwargs: Any,
    ) -> None:
        if not metrics:
            return
        LOGGER.info(
            "Validation step %s | AUROC: 2y=%s, 5y=%s, 10y=%s",
            state.global_step,
            self._format(metrics, "eval_auc_2y"),
            self._format(metrics, "eval_auc_5y"),
            self._format(metrics, "eval_auc_10y"),
        )


def configure_survival_model(
    config_path: Path,
    encoder_path: Path,
    time_bin_list: Sequence[np.ndarray],
    n_features: int,
    freeze_encoder: bool,
    model_class_name: str,
) -> torch.nn.Module:
    """Initialize the survival head and load only the saved ResNet encoder weights."""

    if not config_path.is_file():
        raise FileNotFoundError(f"ResNet configuration not found: {config_path}")
    if not encoder_path.is_dir():
        raise FileNotFoundError(f"Saved ResNet encoder directory not found: {encoder_path}")

    config = ResNetConfig.from_pretrained(str(config_path))
    config.d_otherfeatures = n_features
    config.d_model_classification1 = 4096
    config.d_model_classification2 = 4096
    config.num_labels = 4096
    config.C1 = 0.01
    config.n_events = 1
    config.num_time_bins_list = [len(time_bin_list[0]) + 1]
    config.time_bin_list = [np.asarray(time_bin_list[0], dtype=float).tolist()]
    config.config_mtlr = {
        "dropout_rate": 0.2,
        "kernel_size": 17,
        "net_filter_size": [64, 128, 196, 256, 320],
        "net_seq_lengh": [5120, 1280, 320, 80, 20],
    }

    print(config)

    if not hasattr(modeling_resnet, model_class_name):
        raise AttributeError(
            f"modeling_resnet2 does not define {model_class_name!r}. "
        )
    survival_model_class = getattr(modeling_resnet, model_class_name)
    model = survival_model_class(config=config, time_bin_list=list(time_bin_list))

    # The checkpoint contains only model.resnet, saved via model.resnet.save_pretrained(...).
    saved_encoder, loading_info = (
        modeling_resnet.ResNetModel.from_pretrained(
            str(encoder_path),
            output_loading_info=True,
        )
    )
    
    loading_problems = {
        key: loading_info.get(key)
        for key in (
            "missing_keys",
            "unexpected_keys",
            "mismatched_keys",
            "error_msgs",
        )
        if loading_info.get(key)
    }
    
    if loading_problems:
        raise RuntimeError(
            "The pretrained encoder did not load exactly: "
            f"{loading_problems}"
        )

    
    load_result = model.resnet.load_state_dict(saved_encoder.state_dict(), strict=True)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError(
            "Unexpected encoder state-dict mismatch: "
            f"missing={load_result.missing_keys}, unexpected={load_result.unexpected_keys}"
        )
    del saved_encoder

    # Freeze or unfreeze the ResNet encoder parameters.
    for parameter in model.resnet.parameters():
        parameter.requires_grad = not freeze_encoder

    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    LOGGER.info(
        "Loaded encoder from %s; trainable parameters: %s/%s (%.2f%%)",
        encoder_path,
        f"{trainable:,}",
        f"{total:,}",
        100.0 * trainable / total,
    )
    return model


def _extract_logits(predictions: Any) -> np.ndarray:
    logits = predictions
    while isinstance(logits, (tuple, list)):
        if not logits:
            raise ValueError("Trainer returned an empty predictions object.")
        logits = logits[0]
    logits = np.asarray(logits)
    if logits.ndim == 3 and logits.shape[1] == 1:
        logits = logits[:, 0, :]
    if logits.ndim != 2:
        raise ValueError(f"Expected single-event MTLR logits with shape [N, T], got {logits.shape}.")
    return logits


def _extract_labels(label_ids: Any) -> Tuple[np.ndarray, np.ndarray]:
    if not isinstance(label_ids, (tuple, list)) or len(label_ids) != 2:
        raise ValueError("Expected label_ids=[event_time, event_indicator].")
    times = np.asarray(label_ids[0]).reshape(-1)
    events = np.asarray(label_ids[1]).reshape(-1)
    return times, events


def preprocess_logits_for_metrics(logits: Any, labels: Any) -> torch.Tensor:
    """Retain only the single-event MTLR logits during Trainer evaluation."""

    del labels
    while isinstance(logits, (tuple, list)):
        if not logits:
            raise ValueError("Model returned an empty logits object.")
        logits = logits[0]
    if logits.ndim == 3 and logits.shape[1] == 1:
        logits = logits[:, 0, :]
    return logits


def make_validation_metrics(
    time_bin_list: Sequence[np.ndarray],
    horizons_years: Sequence[int] = (2, 5, 10),
) -> Callable[[EvalPrediction], Dict[str, float]]:
    """Compute AUROC using the SurvivalEVAL implementation."""

    column_times = np.concatenate(
        ([0.0], np.asarray(time_bin_list[0], dtype=np.float64))
    )

    def compute_metrics(prediction: EvalPrediction) -> Dict[str, float]:
        logits = _extract_logits(prediction.predictions)
        times, events = _extract_labels(prediction.label_ids)

        survival = mtlr_survival(torch.as_tensor(logits, dtype=torch.float32))
        survival_df = pd.DataFrame.from_records(
            survival.detach().cpu().numpy(),
            columns=column_times,
        )

        evaluator = LifelinesEvaluator(
            survival_df.T,
            times,
            events,
            times,
            events,
        )

        metrics: Dict[str, float] = {}
        for year in horizons_years:
            horizon_days = float(year * 365)
            metrics[f"auc_{year}y"] = float(
                evaluator.auc(target_time=horizon_days)
            )

        return metrics

    return compute_metrics


def make_training_arguments(args: argparse.Namespace, output_dir: Path) -> TrainingArguments:
    """Construct TrainingArguments across compatible Transformers releases."""

    kwargs: Dict[str, Any] = {
        "output_dir": str(output_dir / "checkpoints"),
        "do_train": True,
        "do_eval": True,
        "per_device_train_batch_size": args.train_batch_size,
        "per_device_eval_batch_size": args.eval_batch_size,
        "learning_rate": args.learning_rate,
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": args.weight_decay,
        "num_train_epochs": args.num_train_epochs,
        "logging_first_step": True,
        "logging_steps": args.logging_steps,
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "eval_steps": args.eval_steps,
        "save_total_limit": args.save_total_limit,
        "metric_for_best_model": "auc_10y",
        "greater_is_better": True,
        "load_best_model_at_end": True,
        "remove_unused_columns": False,
        "dataloader_pin_memory": args.dataloader_pin_memory,
        "seed": args.seed,
        "data_seed": args.seed,
        "optim": "adamw_torch",
        "lr_scheduler_type": "linear",
        "report_to": [],
        "disable_tqdm": False,
    }

    
    parameters = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in parameters:
        kwargs["eval_strategy"] = "steps"
    else:
        kwargs["evaluation_strategy"] = "steps"

    return TrainingArguments(**kwargs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune the CARDIA-ECG MTLR survival model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--cohort", choices=sorted(COHORTS), required=True)
    parser.add_argument(
        "--encoder-path",
        type=Path,
        required=True,
        help=(
            "Directory containing only the CARDIA-ECG-A ResNet encoder "
            "from Alberta-wide right-censored survival pretraining."
        ),
    )
    parser.add_argument(
        "--encoder-source",
        default="CARDIA-ECG-A Alberta-wide survival pretraining",
        help="Encoder provenance recorded in run metadata.",
    )
    parser.add_argument("--config-path", type=Path, default=Path("config/resnet_config.json"))
    parser.add_argument("--cohort-path", type=Path, default=None)
    parser.add_argument("--split-path", type=Path, default=None)
    parser.add_argument(
        "--time-bins-path",
        type=Path,
        default=None,
        help=(
            "Optional override for the fixed common MTLR time-bin pickle. "
            "If omitted, the cohort specification loads the reported time-bin file."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--np-path-template",
        default=(
            "data/ecg_arrays/%s.xml.npy.tmp.npy"
        ),
    )
    parser.add_argument("--input-size", type=int, default=4096)
    parser.add_argument(
        "--model-class-name",
        default="ResNetForSurvival_pretrained",
        help="Survival class defined in modeling_resnet2.py.",
    )
    parser.add_argument("--unfreeze-encoder", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-batch-size", type=int, default=4000)
    parser.add_argument("--eval-batch-size", type=int, default=4000)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--num-train-epochs", type=float, default=500)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--eval-steps", type=int, default=1)
    parser.add_argument("--save-steps", type=int, default=1)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--early-stopping-patience", type=int, default=100)
    parser.add_argument("--dataloader-pin-memory", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    set_seed(args.seed)

    cohort_spec = COHORTS[args.cohort]
    cohort_path = args.cohort_path or Path(cohort_spec.cohort_path)
    split_path = args.split_path or Path(cohort_spec.split_path)
    time_bins_path = args.time_bins_path or Path(cohort_spec.time_bins_path)
    output_dir = args.output_dir or Path(cohort_spec.default_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    
    split = load_split(split_path)

    preprocessor, feature_columns, processed_features = fit_feature_preprocessor(
        split, FEATURE_COLUMNS
    )
    if is_main_process():
        joblib.dump(
            preprocessor,
            output_dir / "age_sex_preprocessor.joblib",
        )

    time_bin_list = load_time_bins(time_bins_path)
    if is_main_process():
        save_pickle(time_bin_list, output_dir / "time_bin_list.pkl")

    train_dataset = ECGDataset(
        df=split.train_df,
        labels=split.y_train,
        additional_features=processed_features["train"],
        np_path_template=args.np_path_template,
        input_size=args.input_size,
    )
    validation_dataset = OneECGPerPatientDataset(
        df=split.val_df,
        labels=split.y_val,
        additional_features=processed_features["validation"],
        np_path_template=args.np_path_template,
        input_size=args.input_size,
        seed=args.seed,
    )

    model = configure_survival_model(
        config_path=args.config_path,
        encoder_path=args.encoder_path,
        time_bin_list=time_bin_list,
        n_features=len(feature_columns),
        freeze_encoder=not args.unfreeze_encoder,
        model_class_name=args.model_class_name,
    )

    training_args = make_training_arguments(args, output_dir)
    metadata = RunMetadata(
        cohort=args.cohort,
        cohort_path=str(cohort_path),
        split_path=str(split_path),
        encoder_path=str(args.encoder_path),
        encoder_source=args.encoder_source,
        config_path=str(args.config_path),
        time_bins_path=str(time_bins_path),
        output_dir=str(output_dir),
        feature_columns=feature_columns,
        freeze_encoder=not args.unfreeze_encoder,
        seed=args.seed,
        train_ecgs=len(split.train_df),
        validation_ecgs=len(split.val_df),
        test_ecgs=len(split.test_df),
        train_patients=split.train_df[PATIENT_ID_COLUMN].nunique(),
        validation_patients=split.val_df[PATIENT_ID_COLUMN].nunique(),
        test_patients=split.test_df[PATIENT_ID_COLUMN].nunique(),
    )
    if is_main_process():
        with (output_dir / "run_metadata.json").open(
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(asdict(metadata), handle, indent=2)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=ECGDataCollator(),
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        compute_metrics=make_validation_metrics(time_bin_list),
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=args.early_stopping_patience
            ),
            ValidationMetricPrinterCallback(),
            ResampleValidationCallback(validation_dataset),
        ],
    )

    trainer.train()

    # load_best_model_at_end=True means this exports the selected validation checkpoint.
    best_model_dir = output_dir / "best_model"
    trainer.save_model(str(best_model_dir))
    if trainer.is_world_process_zero():
        trainer.state.save_to_json(
            str(output_dir / "trainer_state.json")
        )
        best_model_info = {
            "best_model_checkpoint": trainer.state.best_model_checkpoint,
            "best_validation_auc_10y": trainer.state.best_metric,
            "global_step": trainer.state.global_step,
        }
        with (output_dir / "best_model_info.json").open(
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(best_model_info, handle, indent=2)
    LOGGER.info("Selected checkpoint: %s", trainer.state.best_model_checkpoint)
    LOGGER.info("Best validation 10-year AUROC: %s", trainer.state.best_metric)
    LOGGER.info("Best model saved to %s", best_model_dir)
    LOGGER.info("Held-out test data were loaded and validated but were not evaluated.")


if __name__ == "__main__":
    main()
