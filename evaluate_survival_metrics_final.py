#!/usr/bin/env python3
"""Evaluate CARDIA-ECG and reproduce the final survival-performance metrics.

1. Run model inference once for every ECG in the held-out test split using
   ``ECGDataset``.
2. Cache ECG-level MTLR survival predictions.
3. For each sampling iteration, randomly select one cached ECG prediction per
   patient using ``numpy.random.default_rng(seed + iteration)``.
4. Submit each ``(sampling iteration, bootstrap replicate)`` pair as one
   independent joblib task. Each task bootstraps the selected patients with
   replacement.
5. Pool bootstrap estimates across sampling iterations and report the mean and
   empirical 2.5th and 97.5th percentiles.
6. For ``no_prior_cvd``, apply the original cohort-specific eligibility
   filter to the shared test split before inference.

Only the final survival-performance metrics are calculated:

- Harrell's C-index;
- IPCW integrated Brier score;
- time-dependent AUROC at 2, 5, and 10 years; and
- IPCW Brier score at 2, 5, and 10 years.

"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import pickle
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

import modeling_resnet2 as modeling_resnet
import SurvivalEVAL
from SurvivalEVAL.Evaluator import LifelinesEvaluator
from survival_local.torchmtlr.model import mtlr_survival
from ecg_io import load_ecg_tensor


LOGGER = logging.getLogger("cardia_ecg.evaluate_metrics")

FEATURE_COLUMNS: Tuple[str, ...] = ("SEX", "age_ecg")
TIME_COLUMN = "MACE time"
EVENT_COLUMN = "MACE event"
ECG_ID_COLUMN = "ecgId"
PATIENT_ID_COLUMN = "PATID"
EXPECTED_MTLR_INTERVALS = 304
HORIZON_YEARS: Tuple[int, ...] = (2, 5, 10)

METRIC_NAMES: Tuple[str, ...] = (
    "c_index",
    "ibs",
    "auc_2y",
    "auc_5y",
    "auc_10y",
    "brier_2y",
    "brier_5y",
    "brier_10y",
)

METRIC_LABELS: Mapping[str, str] = {
    "c_index": "C-index",
    "ibs": "IBS",
    "auc_2y": "Time-dependent AUROC, 2 years",
    "auc_5y": "Time-dependent AUROC, 5 years",
    "auc_10y": "Time-dependent AUROC, 10 years",
    "brier_2y": "Brier score, 2 years",
    "brier_5y": "Brier score, 5 years",
    "brier_10y": "Brier score, 10 years",
}


@dataclass(frozen=True)
class CohortSpec:
    """Default files required for one Alberta evaluation cohort."""

    split_path: str
    time_bins_path: str
    test_eligibility_path: Optional[str] = None


COHORTS: Mapping[str, CohortSpec] = {
    "no_prior_mace": CohortSpec(
        split_path=(
            "data/splits/no_prior_mace_split.pkl"
        ),
        time_bins_path=(
            "data/time_bins/mtlr_time_bins.pkl"
        ),
    ),
    "no_prior_cvd": CohortSpec(
        split_path=(
            "data/splits/no_prior_cvd_shared_test_split.pkl"
        ),
        time_bins_path=(
            "data/time_bins/mtlr_time_bins.pkl"
        ),

        test_eligibility_path=(
             "data/cohorts/no_prior_cvd_cohort.pkl"
        ),
    ),
}


@dataclass
class SplitData:
    """Fixed patient-disjoint 60/10/30 split artifact."""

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
class PredictionBundle:
    """Cached ECG-level survival predictions and aligned metadata."""

    survival: np.ndarray
    times: np.ndarray
    events: np.ndarray
    patient_ids: np.ndarray
    ecg_ids: np.ndarray
    column_times: np.ndarray


@dataclass
class EvaluationMetadata:
    cohort: str
    model_path: str
    model_class_name: str
    split_path: str
    preprocessor_path: str
    time_bins_path: str
    test_eligibility_path: Optional[str]
    output_dir: str
    feature_columns: List[str]
    seed: int
    n_ecg_samples: int
    n_bootstrap: int
    n_jobs: int
    effective_n_jobs: int
    joblib_backend: str
    parallelization_unit: str
    bootstrap_task_count: int
    inference_batch_size: int
    dataloader_num_workers: int
    train_ecgs: int
    validation_ecgs: int
    test_ecgs: int
    train_patients: int
    validation_patients: int
    test_patients: int
    inference_dataset: str
    inference_strategy: str
    censoring_reference: str
    survivaleval_version: str
    torch_version: str
    numpy_version: str
    pandas_version: str
    point_estimate_definition: str
    confidence_interval_definition: str


# -----------------------------------------------------------------------------
# Input loading and validation
# -----------------------------------------------------------------------------


def load_pickle(path: Path) -> Any:
    """Load a pickle file after verifying that it exists."""

    if not path.is_file():
        raise FileNotFoundError(f"Required file does not exist: {path}")
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="utf-8")


def load_split(path: Path) -> SplitData:
    """Load and validate the fixed split artifact."""

    payload = load_pickle(path)
    if not isinstance(payload, (tuple, list)) or len(payload) != 10:
        raise ValueError(
            "The split pickle must contain exactly 10 objects: development "
            "features, train dataframe/features/labels, validation dataframe/"
            "features/labels, and test dataframe/features/labels."
        )

    split = SplitData(*payload)
    validate_split(split)
    return split


def apply_test_eligibility_filter(
    split: SplitData,
    eligibility_path: Optional[Path],
) -> SplitData:
    """Restrict the shared MACE-free test split to no-prior-CVD-eligible ECGs.

    Starting from the test split shared with the MACE-free cohort, retain only
    test ECGs that are present in the no-prior-CVD cohort after excluding rows
    with ``Time_until_MACE < 0``.
    """

    if eligibility_path is None:
        return split

    eligibility = load_pickle(eligibility_path)
    if not isinstance(eligibility, pd.DataFrame):
        raise TypeError(
            "The test-eligibility artifact must be a pandas DataFrame."
        )

    required_columns = {ECG_ID_COLUMN, "Time_until_MACE"}
    missing_columns = required_columns.difference(eligibility.columns)
    if missing_columns:
        raise ValueError(
            "The test-eligibility artifact is missing columns: "
            f"{sorted(missing_columns)}"
        )

    eligible_rows = eligibility.loc[
        ~(eligibility["Time_until_MACE"] < 0)
    ]
    eligible_ecg_ids = set(eligible_rows[ECG_ID_COLUMN].tolist())

    test_mask = split.test_df[ECG_ID_COLUMN].isin(eligible_ecg_ids)
    filtered_test_df = split.test_df.loc[test_mask].copy()

    filtered_ecg_ids = filtered_test_df[ECG_ID_COLUMN].tolist()
    if not filtered_ecg_ids:
        raise ValueError(
            "The cohort-specific eligibility filter removed every test ECG."
        )

    filtered_features = split.additionalfeatures_test.loc[
        split.additionalfeatures_test.index.isin(filtered_ecg_ids)
    ].copy()
    filtered_labels = split.y_test.loc[
        split.y_test.index.isin(filtered_ecg_ids)
    ].copy()

    filtered_split = SplitData(
        additionalfeatures_dev=split.additionalfeatures_dev,
        train_df=split.train_df,
        additionalfeatures_train=split.additionalfeatures_train,
        y_train=split.y_train,
        val_df=split.val_df,
        additionalfeatures_val=split.additionalfeatures_val,
        y_val=split.y_val,
        test_df=filtered_test_df,
        additionalfeatures_test=filtered_features,
        y_test=filtered_labels,
    )
    validate_split(filtered_split)

    LOGGER.info(
        "Applied cohort-specific test eligibility from %s: "
        "%s -> %s ECGs; %s patients",
        eligibility_path,
        f"{len(split.test_df):,}",
        f"{len(filtered_test_df):,}",
        f"{filtered_test_df[PATIENT_ID_COLUMN].nunique():,}",
    )
    return filtered_split


def _patient_ids(df: pd.DataFrame, split_name: str) -> set:
    if PATIENT_ID_COLUMN not in df.columns:
        raise ValueError(
            f"{split_name} dataframe is missing {PATIENT_ID_COLUMN!r}."
        )
    return set(df[PATIENT_ID_COLUMN].dropna().unique())


def _validate_label_frame(
    labels: pd.DataFrame,
    expected_df: pd.DataFrame,
    split_name: str,
) -> None:
    if not isinstance(labels, pd.DataFrame):
        raise TypeError(f"{split_name} labels must be a pandas DataFrame.")
    if not labels.index.is_unique:
        raise ValueError(
            f"{split_name} label index must contain unique ECG IDs."
        )

    missing_columns = {TIME_COLUMN, EVENT_COLUMN}.difference(labels.columns)
    if missing_columns:
        raise ValueError(
            f"{split_name} labels are missing columns: "
            f"{sorted(missing_columns)}"
        )

    ecg_ids = expected_df[ECG_ID_COLUMN].tolist()
    missing_ids = set(ecg_ids).difference(labels.index)
    if missing_ids:
        example = next(iter(missing_ids))
        raise ValueError(
            f"{split_name} labels are not indexed by ECG ID; "
            f"missing example: {example}"
        )

    selected = labels.loc[ecg_ids, [TIME_COLUMN, EVENT_COLUMN]]
    times = selected[TIME_COLUMN].to_numpy(dtype=float)
    events = selected[EVENT_COLUMN].to_numpy(dtype=float)

    if not np.isfinite(times).all() or np.any(times < 0):
        raise ValueError(
            f"{split_name} survival times must be finite and nonnegative."
        )
    if not np.isfinite(events).all() or not np.isin(events, [0, 1]).all():
        raise ValueError(
            f"{split_name} event indicators must be binary 0/1 values."
        )


def validate_split(split: SplitData) -> None:
    """Check split schema, index alignment, and patient disjointness."""

    dataframes = {
        "train": split.train_df,
        "validation": split.val_df,
        "test": split.test_df,
    }
    feature_frames = {
        "train": split.additionalfeatures_train,
        "validation": split.additionalfeatures_val,
        "test": split.additionalfeatures_test,
    }
    label_frames = {
        "train": split.y_train,
        "validation": split.y_val,
        "test": split.y_test,
    }

    for split_name, dataframe in dataframes.items():
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError(f"{split_name}_df must be a pandas DataFrame.")

        missing = {ECG_ID_COLUMN, PATIENT_ID_COLUMN}.difference(
            dataframe.columns
        )
        if missing:
            raise ValueError(
                f"{split_name}_df is missing columns: {sorted(missing)}"
            )
        if dataframe[ECG_ID_COLUMN].duplicated().any():
            raise ValueError(
                f"{split_name}_df contains duplicate {ECG_ID_COLUMN} values."
            )
        if dataframe[PATIENT_ID_COLUMN].isna().any():
            raise ValueError(
                f"{split_name}_df contains missing patient identifiers."
            )

        features = feature_frames[split_name]
        if not isinstance(features, pd.DataFrame):
            raise TypeError(
                f"{split_name} features must be a pandas DataFrame."
            )
        if not features.index.is_unique:
            raise ValueError(
                f"{split_name} feature index must contain unique ECG IDs."
            )

        missing_feature_ids = set(
            dataframe[ECG_ID_COLUMN]
        ).difference(features.index)
        if missing_feature_ids:
            example = next(iter(missing_feature_ids))
            raise ValueError(
                f"{split_name} features are not indexed by ECG ID; "
                f"missing example: {example}"
            )

        _validate_label_frame(
            label_frames[split_name],
            dataframe,
            split_name,
        )

    train_patients = _patient_ids(split.train_df, "train")
    validation_patients = _patient_ids(split.val_df, "validation")
    test_patients = _patient_ids(split.test_df, "test")

    overlaps = {
        "train-validation": train_patients & validation_patients,
        "train-test": train_patients & test_patients,
        "validation-test": validation_patients & test_patients,
    }
    overlap_counts = {
        name: len(patient_ids)
        for name, patient_ids in overlaps.items()
        if patient_ids
    }
    if overlap_counts:
        raise ValueError(
            f"Patient overlap detected across splits: {overlap_counts}"
        )

    LOGGER.info(
        "Loaded split: train=%s ECGs/%s patients; validation=%s ECGs/%s "
        "patients; test=%s ECGs/%s patients",
        f"{len(split.train_df):,}",
        f"{len(train_patients):,}",
        f"{len(split.val_df):,}",
        f"{len(validation_patients):,}",
        f"{len(split.test_df):,}",
        f"{len(test_patients):,}",
    )


def _encode_sex(series: pd.Series) -> pd.Series:
    """Preserve numeric coding or map female/male to 0/1."""

    if pd.api.types.is_numeric_dtype(series):
        encoded = pd.to_numeric(
            series,
            errors="coerce",
        ).astype(np.float32)
    else:
        normalized = series.astype("string").str.strip().str.upper()
        encoded = normalized.map(
            {"F": 0.0, "M": 1.0}
        ).astype(np.float32)

    observed = encoded.dropna().to_numpy()
    if observed.size and not np.isin(observed, [0.0, 1.0]).all():
        raise ValueError(
            "Sex values must be F/M or numeric 0/1 before preprocessing."
        )
    return encoded


def load_time_bins(path: Path) -> List[np.ndarray]:
    """Load the fixed single-event MTLR time grid."""

    raw_bins = load_pickle(path)

    if torch.is_tensor(raw_bins):
        raw_bins = raw_bins.detach().cpu().numpy()
    if isinstance(raw_bins, np.ndarray) and raw_bins.ndim == 1:
        raw_bins = [raw_bins]

    if not isinstance(raw_bins, (list, tuple)) or len(raw_bins) != 1:
        raise ValueError(
            "The time-bin pickle must contain one time-bin array."
        )

    values = raw_bins[0]
    if torch.is_tensor(values):
        values = values.detach().cpu().numpy()

    bins = np.asarray(values, dtype=np.float32).reshape(-1)

    if bins.size == 0:
        raise ValueError("The MTLR time-bin array is empty.")
    if not np.isfinite(bins).all():
        raise ValueError(
            "MTLR time bins contain NaN or infinite values."
        )
    if bins[0] <= 0 or np.any(np.diff(bins) <= 0):
        raise ValueError(
            "MTLR cutpoints must be positive and strictly increasing."
        )
    if bins.size + 1 != EXPECTED_MTLR_INTERVALS:
        raise ValueError(
            f"Expected {EXPECTED_MTLR_INTERVALS} MTLR intervals, but the "
            f"supplied file defines {bins.size + 1}."
        )

    LOGGER.info("Loaded fixed MTLR time bins from %s", path)
    return [bins]


def _load_feature_columns(
    training_output_dir: Path,
    preprocessor: Any,
) -> List[str]:
    metadata_path = training_output_dir / "run_metadata.json"
    if metadata_path.is_file():
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)

        columns = metadata.get("feature_columns")
        if isinstance(columns, list) and columns:
            return [str(column) for column in columns]

    feature_names = getattr(
        preprocessor,
        "feature_names_in_",
        None,
    )
    if feature_names is not None and len(feature_names) > 0:
        return [str(column) for column in feature_names]

    return list(FEATURE_COLUMNS)


def transform_saved_test_features(
    split: SplitData,
    preprocessor_path: Path,
    training_output_dir: Path,
) -> Tuple[List[str], pd.DataFrame]:
    """Apply the exact age/sex preprocessor saved during training."""

    if not preprocessor_path.is_file():
        raise FileNotFoundError(
            f"Saved age/sex preprocessor not found: {preprocessor_path}"
        )

    preprocessor = joblib.load(preprocessor_path)
    feature_columns = _load_feature_columns(
        training_output_dir,
        preprocessor,
    )

    frame = split.additionalfeatures_test.copy()
    missing_columns = set(feature_columns).difference(frame.columns)
    if missing_columns:
        raise ValueError(
            "Test features are missing columns required by the saved "
            f"preprocessor: {sorted(missing_columns)}"
        )

    if "SEX" in feature_columns:
        frame.loc[:, "SEX"] = _encode_sex(frame["SEX"])

    test_ecg_ids = split.test_df[ECG_ID_COLUMN].tolist()
    selected = frame.loc[
        test_ecg_ids,
        feature_columns,
    ].astype(np.float32)

    transformed_values = preprocessor.transform(selected)
    transformed = pd.DataFrame(
        transformed_values,
        index=selected.index,
        columns=feature_columns,
        dtype=np.float32,
    )

    if not np.isfinite(transformed.to_numpy()).all():
        raise ValueError(
            "Non-finite test feature values remain after applying the "
            "saved preprocessor."
        )

    LOGGER.info(
        "Loaded age/sex preprocessor from %s",
        preprocessor_path,
    )
    return feature_columns, transformed


# -----------------------------------------------------------------------------
# ECG dataset and one-time inference
# -----------------------------------------------------------------------------


class ECGDataset(Dataset):
    """ECG-instance dataset used for one-time held-out inference."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        labels: pd.DataFrame,
        additional_features: pd.DataFrame,
        np_path_template: str,
        input_size: int = 4096,
    ) -> None:
        self.dataframe = dataframe.reset_index(drop=True).copy()
        self.labels = labels
        self.additional_features = additional_features
        self.np_path_template = np_path_template
        self.input_size = input_size

    def __len__(self) -> int:
        return len(self.dataframe)

    def _load_ecg(self, ecg_id: Any) -> torch.Tensor:
        return load_ecg_tensor(
            self.np_path_template,
            ecg_id,
            self.input_size,
        )

    def __getitem__(self, index: int) -> Dict[str, Any]:
        row = self.dataframe.iloc[index]
        ecg_id = row[ECG_ID_COLUMN]
        label_row = self.labels.loc[ecg_id]

        feature_values = self.additional_features.loc[
            ecg_id
        ].to_numpy(dtype=np.float32)

        return {
            "leads": self._load_ecg(ecg_id),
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


class ECGDataCollator:
    """Batch ECG waveforms, covariates, outcomes, and identifiers."""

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
            "PATIDs": [item["PATID"] for item in features],
            "ecgIds": [item["ecgId"] for item in features],
        }


def _resolve_model_class_name(
    model_path: Path,
    requested_name: Optional[str],
) -> str:
    if requested_name:
        return requested_name

    config_path = model_path / "config.json"
    if config_path.is_file():
        with config_path.open("r", encoding="utf-8") as handle:
            config_dict = json.load(handle)

        architectures = config_dict.get("architectures", [])
        if isinstance(architectures, list):
            for class_name in architectures:
                if (
                    isinstance(class_name, str)
                    and hasattr(modeling_resnet, class_name)
                ):
                    return class_name

    for fallback_name in (
        "ResNetForSurvival_pretrained",
    ):
        if hasattr(modeling_resnet, fallback_name):
            return fallback_name

    raise AttributeError(
        "Could not infer a survival-model class from config.json. Supply "
        "--model-class-name explicitly."
    )


def load_survival_model(
    model_path: Path,
    model_class_name: Optional[str],
    time_bin_list: Sequence[np.ndarray],
    device: torch.device,
) -> Tuple[torch.nn.Module, str]:
    """Load the selected best model or checkpoint."""

    if not model_path.is_dir():
        raise FileNotFoundError(
            f"Saved model directory not found: {model_path}"
        )

    resolved_name = _resolve_model_class_name(
        model_path,
        model_class_name,
    )
    if not hasattr(modeling_resnet, resolved_name):
        raise AttributeError(
            f"modeling_resnet2.py does not define {resolved_name!r}."
        )

    model_class = getattr(modeling_resnet, resolved_name)

    # Load the configuration separately. This prevents NumPy time-bin arrays
    # from being inserted into the Hugging Face configuration and then failing
    # JSON serialization during from_pretrained().
    config = model_class.config_class.from_pretrained(
        str(model_path)
    )
    model = model_class.from_pretrained(
        str(model_path),
        config=config,
        time_bin_list=list(time_bin_list),
    )

    model.to(device)
    model.eval()

    configured_bins = getattr(
        model.config,
        "num_time_bins_list",
        None,
    )
    if configured_bins is not None:
        configured_bins = [
            int(value) for value in configured_bins
        ]
        expected_bins = [len(time_bin_list[0]) + 1]
        if configured_bins != expected_bins:
            raise ValueError(
                "Model checkpoint and supplied time-bin file disagree: "
                f"model={configured_bins}, supplied={expected_bins}."
            )

    LOGGER.info(
        "Loaded %s from %s",
        resolved_name,
        model_path,
    )
    return model, resolved_name


def _extract_model_logits(output: Any) -> torch.Tensor:
    logits = output.logits if hasattr(output, "logits") else output

    while isinstance(logits, (tuple, list)):
        if not logits:
            raise ValueError(
                "Model returned an empty logits object."
            )
        logits = logits[0]

    if not torch.is_tensor(logits):
        logits = torch.as_tensor(logits)

    if logits.ndim == 3 and logits.shape[1] == 1:
        logits = logits[:, 0, :]

    if logits.ndim != 2:
        raise ValueError(
            "Expected single-event MTLR logits with shape [N, T], got "
            f"{tuple(logits.shape)}."
        )

    return logits


def _resolve_column_times(
    time_bin_list: Sequence[np.ndarray],
) -> np.ndarray:
    cutpoints = np.asarray(
        time_bin_list[0],
        dtype=np.float64,
    ).reshape(-1)
    return np.concatenate(([0.0], cutpoints))


def _prepare_survival_and_times(
    survival: np.ndarray,
    column_times: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    survival = np.asarray(survival)

    if survival.ndim == 3 and survival.shape[1] == 1:
        survival = survival[:, 0, :]

    if survival.ndim != 2:
        raise ValueError(
            f"Expected survival array [N, T], got {survival.shape}."
        )

    column_times = np.asarray(
        column_times,
        dtype=float,
    ).reshape(-1)

    if survival.shape[1] == len(column_times) - 1:
        column_times = column_times[1:]

    if survival.shape[1] != len(column_times):
        raise ValueError(
            f"Survival predictions have {survival.shape[1]} columns, "
            f"but the time grid has {len(column_times)} values."
        )

    survival = np.ascontiguousarray(
        survival,
        dtype=np.float32,
    )
    return survival, column_times


def predict_all_test_ecgs(
    model: torch.nn.Module,
    test_df: pd.DataFrame,
    labels: pd.DataFrame,
    additional_features: pd.DataFrame,
    np_path_template: str,
    input_size: int,
    time_bin_list: Sequence[np.ndarray],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
) -> PredictionBundle:
    """Run one inference pass for every ECG in the held-out test split."""

    dataset = ECGDataset(
        dataframe=test_df,
        labels=labels,
        additional_features=additional_features,
        np_path_template=np_path_template,
        input_size=input_size,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=ECGDataCollator(),
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    logits_batches: List[np.ndarray] = []
    time_batches: List[np.ndarray] = []
    event_batches: List[np.ndarray] = []
    patient_ids: List[Any] = []
    ecg_ids: List[Any] = []

    expected_intervals = len(time_bin_list[0]) + 1

    with torch.inference_mode():
        for batch in tqdm(
            dataloader,
            desc="Predicting all test ECGs",
        ):
            leads = batch["pixel_values"].to(
                device,
                non_blocking=pin_memory,
            )
            additional = batch["additionalfeatures"].to(
                device,
                non_blocking=pin_memory,
            )
            # Labels are unnecessary for prediction-only inference.
            output = model(
                pixel_values=leads,
                additionalfeatures=additional,
            )
            logits = _extract_model_logits(output)

            if logits.shape[1] != expected_intervals:
                raise ValueError(
                    "Model output width does not match the supplied MTLR "
                    f"grid: logits={logits.shape[1]}, "
                    f"expected={expected_intervals}."
                )

            logits_batches.append(
                logits.detach().cpu().numpy()
            )
            time_batches.append(
                batch["labels"][0].numpy()
            )
            event_batches.append(
                batch["labels"][1].numpy()
            )
            patient_ids.extend(batch["PATIDs"])
            ecg_ids.extend(batch["ecgIds"])

    if not logits_batches:
        raise RuntimeError(
            "The test DataLoader produced no batches."
        )

    logits_np = np.concatenate(
        logits_batches,
        axis=0,
    )
    times_np = np.concatenate(
        time_batches,
    ).astype(float, copy=False)
    events_np = np.concatenate(
        event_batches,
    ).astype(int, copy=False)

    survival_tensor = mtlr_survival(
        torch.as_tensor(
            logits_np,
            dtype=torch.float32,
        )
    )
    survival_np, column_times = _prepare_survival_and_times(
        survival_tensor.detach().cpu().numpy(),
        _resolve_column_times(time_bin_list),
    )

    if not np.isfinite(survival_np).all():
        raise ValueError(
            "MTLR survival predictions contain NaN or infinite values."
        )
    if (
        np.any(survival_np < -1e-6)
        or np.any(survival_np > 1.0 + 1e-6)
    ):
        raise ValueError(
            "MTLR survival probabilities fall outside [0, 1]."
        )
    if np.any(np.diff(survival_np, axis=1) > 1e-5):
        raise ValueError(
            "MTLR survival curves are not non-increasing over time."
        )

    returned_ecg_ids = np.asarray(ecg_ids)
    expected_ecg_ids = test_df[ECG_ID_COLUMN].to_numpy()

    if not np.array_equal(
        returned_ecg_ids,
        expected_ecg_ids,
    ):
        raise RuntimeError(
            "Prediction order does not match the test dataframe."
        )

    returned_patient_ids = np.asarray(patient_ids)
    expected_patient_ids = test_df[
        PATIENT_ID_COLUMN
    ].to_numpy()

    if not np.array_equal(
        returned_patient_ids,
        expected_patient_ids,
    ):
        raise RuntimeError(
            "Prediction patient IDs do not match the test dataframe."
        )

    if len(survival_np) != len(test_df):
        raise RuntimeError(
            f"Expected {len(test_df)} prediction rows but obtained "
            f"{len(survival_np)}."
        )

    LOGGER.info(
        "Generated and cached predictions for %s test ECGs/%s patients",
        f"{len(test_df):,}",
        f"{test_df[PATIENT_ID_COLUMN].nunique():,}",
    )

    return PredictionBundle(
        survival=survival_np,
        times=times_np,
        events=events_np,
        patient_ids=returned_patient_ids,
        ecg_ids=returned_ecg_ids,
        column_times=column_times,
    )


# -----------------------------------------------------------------------------
# Final survival metrics
# -----------------------------------------------------------------------------


def validate_survivaleval_api() -> None:
    """Fail early when the required IPCW API is unavailable."""

    required_methods = {
        "integrated_brier_score": (
            LifelinesEvaluator.integrated_brier_score
        ),
        "brier_score": LifelinesEvaluator.brier_score,
    }

    for method_name, method in required_methods.items():
        parameters = inspect.signature(method).parameters
        if "IPCW_weighted" not in parameters:
            raise RuntimeError(
                f"Installed SurvivalEVAL {method_name}() does not expose "
                "IPCW_weighted. Use the repository's pinned SurvivalEVAL "
                "version."
            )




def compute_final_metrics(
    survival: np.ndarray,
    y_time: np.ndarray,
    y_event: np.ndarray,
    column_times: np.ndarray,
    reference_time: np.ndarray,
    reference_event: np.ndarray,
) -> np.ndarray:
    """Calculate the final table metrics for one patient-level sample."""

    survival, column_times = _prepare_survival_and_times(
        survival,
        column_times,
    )
    survival_df = pd.DataFrame(
        survival,
        columns=column_times,
        copy=False,
    )

    # Argument order:
    #   1. test/evaluation survival curves
    #   2. test/evaluation event times
    #   3. test/evaluation event indicators
    #   4. training-reference event times
    #   5. training-reference event indicators
    evaluator = LifelinesEvaluator(
        survival_df.T,
        np.asarray(y_time, dtype=float),
        np.asarray(y_event, dtype=int),
        np.asarray(reference_time, dtype=float),
        np.asarray(reference_event, dtype=int),
    )

    metrics: Dict[str, float] = {
        "c_index": float(evaluator.concordance()[0]),
        "ibs": float(
            evaluator.integrated_brier_score(
                num_points=None,
                IPCW_weighted=True,
            )
        ),
    }

    for year in HORIZON_YEARS:
        horizon_days = float(year * 365)
        metrics[f"auc_{year}y"] = float(
            evaluator.auc(target_time=horizon_days)
        )
        metrics[f"brier_{year}y"] = float(
            evaluator.brier_score(
                target_time=horizon_days,
                IPCW_weighted=True,
            )
        )

    values = np.asarray(
        [metrics[name] for name in METRIC_NAMES],
        dtype=float,
    )
    if not np.isfinite(values).all():
        invalid = [
            name
            for name, value in zip(METRIC_NAMES, values)
            if not np.isfinite(value)
        ]
        raise RuntimeError(
            "One or more final metrics were undefined in a bootstrap "
            f"sample: {invalid}. The run was stopped rather than silently "
            "excluding those replicates."
        )
    return values


def _build_patient_position_groups(
    patient_ids: np.ndarray,
) -> List[np.ndarray]:
    """Group cached ECG positions by patient in first-occurrence order."""

    positions_by_patient: Dict[Any, List[int]] = {}

    for position, patient_id in enumerate(patient_ids):
        positions_by_patient.setdefault(
            patient_id,
            [],
        ).append(position)

    groups = [
        np.asarray(positions, dtype=np.int64)
        for positions in positions_by_patient.values()
    ]

    if not groups:
        raise ValueError(
            "No patient groups were constructed from test predictions."
        )

    return groups


def _sample_one_ecg_per_patient(
    patient_groups: Sequence[np.ndarray],
    seed: int,
) -> np.ndarray:
    """Select one cached ECG position per patient as in the original function."""

    rng = np.random.default_rng(seed)

    return np.fromiter(
        (
            group[rng.integers(len(group))]
            for group in patient_groups
        ),
        dtype=np.int64,
        count=len(patient_groups),
    )


def _bootstrap_metric_worker(
    iteration: int,
    bootstrap_index: int,
    selected_positions_matrix: np.ndarray,
    survival_all: np.ndarray,
    times_all: np.ndarray,
    events_all: np.ndarray,
    column_times: np.ndarray,
    reference_time: np.ndarray,
    reference_event: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Evaluate one ``(sampling iteration, bootstrap replicate)`` task.

    The one-ECG-per-patient sample is fixed for the sampling iteration. This
    task then resamples those patients with replacement and calculates all
    retained survival metrics for that single bootstrap replicate.
    """

    selected_positions = selected_positions_matrix[iteration]
    sample_size = len(selected_positions)

    bootstrap_seed = (
        seed
        + 1_000_003 * (iteration + 1)
        + bootstrap_index
    )
    rng = np.random.default_rng(bootstrap_seed)
    relative_positions = rng.integers(
        0,
        sample_size,
        size=sample_size,
        dtype=np.int64,
    )
    bootstrap_positions = selected_positions[relative_positions]

    return compute_final_metrics(
        survival_all[bootstrap_positions],
        times_all[bootstrap_positions],
        events_all[bootstrap_positions],
        column_times,
        reference_time,
        reference_event,
    )


@contextmanager
def tqdm_joblib(
    progress_bar: tqdm,
) -> Iterable[None]:
    """Update a tqdm progress bar as joblib tasks complete."""

    class TqdmBatchCompletionCallback(
        joblib.parallel.BatchCompletionCallBack
    ):
        def __call__(
            self,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            progress_bar.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)

    original_callback = (
        joblib.parallel.BatchCompletionCallBack
    )
    joblib.parallel.BatchCompletionCallBack = (
        TqdmBatchCompletionCallback
    )

    try:
        yield
    finally:
        joblib.parallel.BatchCompletionCallBack = (
            original_callback
        )
        progress_bar.close()


def evaluate_cached_predictions(
    predictions: PredictionBundle,
    reference_time: np.ndarray,
    reference_event: np.ndarray,
    n_iterations: int,
    n_bootstrap: int,
    seed: int,
    n_jobs: int,
    backend: str,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Run one parallel joblib task per iteration-bootstrap pair.

    For ``n_iterations=10`` and ``n_bootstrap=1000``, this submits exactly
    10,000 independent tasks. With ``n_jobs=-1``, joblib may use all CPUs
    available to the current process or scheduler allocation.
    """

    patient_groups = _build_patient_position_groups(
        predictions.patient_ids
    )

    expected_patients = len(patient_groups)
    selected_position_sets: List[np.ndarray] = []
    selected_ecg_rows: List[pd.DataFrame] = []

    for iteration in range(n_iterations):
        selected_positions = _sample_one_ecg_per_patient(
            patient_groups,
            seed + iteration,
        )

        if len(selected_positions) != expected_patients:
            raise RuntimeError(
                "One-ECG-per-patient sampling returned an unexpected "
                "number of rows."
            )

        selected_patient_ids = predictions.patient_ids[
            selected_positions
        ]
        if len(np.unique(selected_patient_ids)) != expected_patients:
            raise RuntimeError(
                "One-ECG-per-patient sampling produced duplicate patients."
            )

        selected_position_sets.append(selected_positions)
        selected_ecg_rows.append(
            pd.DataFrame(
                {
                    "sampling_iteration": iteration,
                    PATIENT_ID_COLUMN: selected_patient_ids,
                    ECG_ID_COLUMN: predictions.ecg_ids[
                        selected_positions
                    ],
                    "cached_prediction_position": selected_positions,
                }
            )
        )

    selected_positions_matrix = np.ascontiguousarray(
        np.stack(selected_position_sets, axis=0),
        dtype=np.int64,
    )

    task_pairs = [
        (iteration, bootstrap_index)
        for iteration in range(n_iterations)
        for bootstrap_index in range(n_bootstrap)
    ]

    effective_n_jobs = joblib.effective_n_jobs(n_jobs)
    LOGGER.info(
        "Scheduled %s patient-level bootstrap replicates as %s joblib "
        "tasks, one task per (sampling iteration, bootstrap replicate) "
        "pair (backend=%s, requested n_jobs=%s, effective workers=%s)",
        f"{n_iterations * n_bootstrap:,}",
        f"{len(task_pairs):,}",
        backend,
        n_jobs,
        effective_n_jobs,
    )

    progress_bar = tqdm(
        total=len(task_pairs),
        desc="Patient-level bootstrap replicates",
    )

    parallel_kwargs: Dict[str, Any] = {
        "n_jobs": n_jobs,
        "backend": backend,
        "batch_size": 1,
    }

    # Process backends share large NumPy arrays through joblib memory maps.
    if backend != "threading":
        parallel_kwargs.update(
            {
                "prefer": "processes",
                "max_nbytes": "1M",
                "mmap_mode": "r",
            }
        )

    with tqdm_joblib(progress_bar):
        bootstrap_metrics = Parallel(
            **parallel_kwargs,
        )(
            delayed(_bootstrap_metric_worker)(
                iteration,
                bootstrap_index,
                selected_positions_matrix,
                predictions.survival,
                predictions.times,
                predictions.events,
                predictions.column_times,
                reference_time,
                reference_event,
                seed,
            )
            for iteration, bootstrap_index in task_pairs
        )

    bootstrap_metrics_array = np.asarray(
        bootstrap_metrics,
        dtype=float,
    )

    expected_rows = n_iterations * n_bootstrap
    if bootstrap_metrics_array.shape != (
        expected_rows,
        len(METRIC_NAMES),
    ):
        raise RuntimeError(
            "Unexpected bootstrap output shape: "
            f"{bootstrap_metrics_array.shape}; expected "
            f"({expected_rows}, {len(METRIC_NAMES)})."
        )

    if not np.isfinite(bootstrap_metrics_array).all():
        raise RuntimeError(
            "Bootstrap output contains non-finite final metric values."
        )

    return (
        bootstrap_metrics_array,
        pd.concat(
            selected_ecg_rows,
            ignore_index=True,
        ),
    )


# -----------------------------------------------------------------------------
# Final metric output
# -----------------------------------------------------------------------------


def summarize_metrics(
    bootstrap_metrics: np.ndarray,
) -> pd.DataFrame:
    """Summarize the pooled bootstrap estimates reported in the paper."""

    estimates = np.mean(
        bootstrap_metrics,
        axis=0,
    )
    lower = np.percentile(
        bootstrap_metrics,
        2.5,
        axis=0,
    )
    upper = np.percentile(
        bootstrap_metrics,
        97.5,
        axis=0,
    )

    return pd.DataFrame(
        {
            "metric": METRIC_NAMES,
            "label": [
                METRIC_LABELS[name]
                for name in METRIC_NAMES
            ],
            "estimate": estimates,
            "lower_95": lower,
            "upper_95": upper,
        }
    )


def bootstrap_metrics_dataframe(
    bootstrap_metrics: np.ndarray,
    n_iterations: int,
    n_bootstrap: int,
) -> pd.DataFrame:
    expected_rows = n_iterations * n_bootstrap

    if len(bootstrap_metrics) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} bootstrap rows, got "
            f"{len(bootstrap_metrics)}."
        )

    dataframe = pd.DataFrame(
        bootstrap_metrics,
        columns=METRIC_NAMES,
    )
    dataframe.insert(
        0,
        "bootstrap_within_iteration",
        np.tile(
            np.arange(n_bootstrap, dtype=int),
            n_iterations,
        ),
    )
    dataframe.insert(
        0,
        "sampling_iteration",
        np.repeat(
            np.arange(n_iterations, dtype=int),
            n_bootstrap,
        ),
    )
    return dataframe


def _format_metric(
    metric: str,
    estimate: float,
    lower: float,
    upper: float,
) -> str:

    if metric == "c_index" or metric.startswith("auc_"):
        return (
            f"{100.0 * estimate:.1f} "
            f"({100.0 * lower:.1f}–"
            f"{100.0 * upper:.1f})"
        )

    return (
        f"{estimate:.3f} "
        f"({lower:.3f}–{upper:.3f})"
    )


def manuscript_table_dataframe(
    summary: pd.DataFrame,
) -> pd.DataFrame:
    formatted_values = {
        row.metric: _format_metric(
            row.metric,
            float(row.estimate),
            float(row.lower_95),
            float(row.upper_95),
        )
        for row in summary.itertuples(index=False)
    }

    return pd.DataFrame(
        [
            {
                "C-Index": formatted_values["c_index"],
                "IBS": formatted_values["ibs"],
                "AUROC 2Yr": formatted_values["auc_2y"],
                "AUROC 5Yr": formatted_values["auc_5y"],
                "AUROC 10Yr": formatted_values["auc_10y"],
                "Brier 2Yr": formatted_values["brier_2y"],
                "Brier 5Yr": formatted_values["brier_5y"],
                "Brier 10Yr": formatted_values["brier_10y"],
            }
        ]
    )


def print_summary(
    summary: pd.DataFrame,
) -> None:
    LOGGER.info(
        "Held-out test-set survival metrics"
    )

    for row in summary.itertuples(index=False):
        LOGGER.info(
            "%s: %s",
            row.label,
            _format_metric(
                row.metric,
                float(row.estimate),
                float(row.lower_95),
                float(row.upper_95),
            ),
        )


# -----------------------------------------------------------------------------
# Command-line interface
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate CARDIA-ECG final table metrics on a held-out "
            "test split."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--cohort",
        choices=sorted(COHORTS),
        required=True,
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Saved best_model or checkpoint directory.",
    )
    parser.add_argument(
        "--model-class-name",
        default=None,
        help=(
            "Class defined in modeling_resnet2.py. When omitted, infer "
            "it from config.json and otherwise use the original "
            "survival-model class fallback."
        ),
    )
    parser.add_argument(
        "--training-output-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing age_sex_preprocessor.joblib, "
            "time_bin_list.pkl, and run_metadata.json."
        ),
    )
    parser.add_argument(
        "--split-path",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--preprocessor-path",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--time-bins-path",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--test-eligibility-path",
        type=Path,
        default=None,
        help=(
            "Optional cohort artifact used to restrict the shared test "
            "split. By default this is applied only to no_prior_cvd."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--np-path-template",
        default=(
            "data/ecg_arrays/%s.xml.npy.tmp.npy"
        ),
    )
    parser.add_argument(
        "--input-size",
        type=int,
        default=4096,
    )
    parser.add_argument(
        "--device",
        default="cuda",
    )
    parser.add_argument(
        "--inference-batch-size",
        type=int,
        default=700,
    )
    parser.add_argument(
        "--dataloader-num-workers",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--dataloader-pin-memory",
        action="store_true",
    )
    parser.add_argument(
        "--n-ecg-samples",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=1000,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--joblib-backend",
        choices=(
            "loky",
            "threading",
            "multiprocessing",
        ),
        default="loky",
    )
    parser.add_argument(
        "--save-bootstrap-details",
        action="store_true",
        help=(
            "Save all pooled bootstrap metric estimates to CSV."
        ),
    )

    args = parser.parse_args()

    if args.inference_batch_size <= 0:
        parser.error(
            "--inference-batch-size must be positive."
        )
    if args.dataloader_num_workers < 0:
        parser.error(
            "--dataloader-num-workers cannot be negative."
        )
    if args.n_ecg_samples <= 0:
        parser.error(
            "--n-ecg-samples must be positive."
        )
    if args.n_bootstrap <= 0:
        parser.error(
            "--n-bootstrap must be positive."
        )
    if args.n_jobs == 0:
        parser.error(
            "--n-jobs cannot be zero."
        )

    return args


def resolve_paths(
    args: argparse.Namespace,
) -> Dict[str, Path]:
    cohort_spec = COHORTS[args.cohort]

    if args.training_output_dir is not None:
        training_output_dir = args.training_output_dir
    elif args.model_path.name == "best_model":
        training_output_dir = args.model_path.parent
    elif args.model_path.parent.name == "checkpoints":
        training_output_dir = args.model_path.parent.parent
    else:
        training_output_dir = args.model_path.parent

    split_path = (
        args.split_path
        or Path(cohort_spec.split_path)
    )
    preprocessor_path = (
        args.preprocessor_path
        or training_output_dir / "age_sex_preprocessor.joblib"
    )

    saved_time_bins = (
        training_output_dir / "time_bin_list.pkl"
    )
    if args.time_bins_path is not None:
        time_bins_path = args.time_bins_path
    elif saved_time_bins.is_file():
        time_bins_path = saved_time_bins
    else:
        time_bins_path = Path(
            cohort_spec.time_bins_path
        )

    output_dir = (
        args.output_dir
        or training_output_dir / "evaluation_metrics"
    )

    if args.test_eligibility_path is not None:
        test_eligibility_path: Optional[Path] = args.test_eligibility_path
    elif cohort_spec.test_eligibility_path is not None:
        test_eligibility_path = Path(cohort_spec.test_eligibility_path)
    else:
        test_eligibility_path = None

    return {
        "model_path": args.model_path,
        "training_output_dir": training_output_dir,
        "split_path": split_path,
        "preprocessor_path": preprocessor_path,
        "time_bins_path": time_bins_path,
        "test_eligibility_path": test_eligibility_path,
        "output_dir": output_dir,
    }


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
    )

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    paths = resolve_paths(args)
    output_dir = paths["output_dir"]
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if (
        args.device.startswith("cuda")
        and not torch.cuda.is_available()
    ):
        raise RuntimeError(
            "CUDA was requested but is not available."
        )

    device = torch.device(args.device)

    split = load_split(paths["split_path"])
    split = apply_test_eligibility_filter(
        split,
        paths["test_eligibility_path"],
    )
    (
        feature_columns,
        transformed_test_features,
    ) = transform_saved_test_features(
        split,
        paths["preprocessor_path"],
        paths["training_output_dir"],
    )

    time_bin_list = load_time_bins(
        paths["time_bins_path"]
    )
    validate_survivaleval_api()

    model, model_class_name = load_survival_model(
        paths["model_path"],
        args.model_class_name,
        time_bin_list,
        device,
    )

    configured_feature_count = getattr(
        model.config,
        "d_otherfeatures",
        None,
    )
    if (
        configured_feature_count is not None
        and int(configured_feature_count)
        != len(feature_columns)
    ):
        raise ValueError(
            "Saved preprocessor and model checkpoint disagree on the "
            "number of demographic features: "
            f"preprocessor={len(feature_columns)}, "
            f"model={configured_feature_count}."
        )

    predictions = predict_all_test_ecgs(
        model=model,
        test_df=split.test_df,
        labels=split.y_test,
        additional_features=transformed_test_features,
        np_path_template=args.np_path_template,
        input_size=args.input_size,
        time_bin_list=time_bin_list,
        device=device,
        batch_size=args.inference_batch_size,
        num_workers=args.dataloader_num_workers,
        pin_memory=args.dataloader_pin_memory,
    )

    train_ecg_ids = split.train_df[
        ECG_ID_COLUMN
    ].tolist()
    reference_time = split.y_train.loc[
        train_ecg_ids,
        TIME_COLUMN,
    ].to_numpy(dtype=float)
    reference_event = split.y_train.loc[
        train_ecg_ids,
        EVENT_COLUMN,
    ].to_numpy(dtype=int)

    (
        bootstrap_metrics,
        selected_ecgs,
    ) = evaluate_cached_predictions(
        predictions=predictions,
        reference_time=reference_time,
        reference_event=reference_event,
        n_iterations=args.n_ecg_samples,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        n_jobs=args.n_jobs,
        backend=args.joblib_backend,
    )

    summary = summarize_metrics(
        bootstrap_metrics,
    )
    manuscript_table = manuscript_table_dataframe(
        summary
    )

    summary.to_csv(
        output_dir / "metrics_summary.csv",
        index=False,
    )
    manuscript_table.to_csv(
        output_dir / "manuscript_table_metrics.csv",
        index=False,
    )
    selected_ecgs.to_csv(
        output_dir / "selected_ecgs_by_sampling_iteration.csv",
        index=False,
    )

    if args.save_bootstrap_details:
        bootstrap_metrics_dataframe(
            bootstrap_metrics,
            args.n_ecg_samples,
            args.n_bootstrap,
        ).to_csv(
            output_dir / "metrics_bootstrap.csv",
            index=False,
        )

    effective_n_jobs = joblib.effective_n_jobs(args.n_jobs)
    bootstrap_task_count = args.n_ecg_samples * args.n_bootstrap

    metadata = EvaluationMetadata(
        cohort=args.cohort,
        model_path=str(paths["model_path"]),
        model_class_name=model_class_name,
        split_path=str(paths["split_path"]),
        preprocessor_path=str(
            paths["preprocessor_path"]
        ),
        time_bins_path=str(paths["time_bins_path"]),
        test_eligibility_path=(
            str(paths["test_eligibility_path"])
            if paths["test_eligibility_path"] is not None
            else None
        ),
        output_dir=str(output_dir),
        feature_columns=feature_columns,
        seed=args.seed,
        n_ecg_samples=args.n_ecg_samples,
        n_bootstrap=args.n_bootstrap,
        n_jobs=args.n_jobs,
        effective_n_jobs=effective_n_jobs,
        joblib_backend=args.joblib_backend,
        parallelization_unit="One (ECG-sampling iteration, bootstrap replicate) pair",
        bootstrap_task_count=bootstrap_task_count,
        inference_batch_size=args.inference_batch_size,
        dataloader_num_workers=(
            args.dataloader_num_workers
        ),
        train_ecgs=len(split.train_df),
        validation_ecgs=len(split.val_df),
        test_ecgs=len(split.test_df),
        train_patients=split.train_df[
            PATIENT_ID_COLUMN
        ].nunique(),
        validation_patients=split.val_df[
            PATIENT_ID_COLUMN
        ].nunique(),
        test_patients=split.test_df[
            PATIENT_ID_COLUMN
        ].nunique(),
        inference_dataset="ECGDataset",
        inference_strategy=(
            "One-time inference for every test ECG, followed by "
            "repeated one-cached-ECG-per-patient sampling; each "
            "(sampling iteration, bootstrap replicate) pair is evaluated "
            "as one independent joblib task."
        ),
        censoring_reference=(
            "Training-split ECG-instance event times and indicators "
            "supplied to LifelinesEvaluator."
        ),
        survivaleval_version=str(
            getattr(
                SurvivalEVAL,
                "__version__",
                "unknown",
            )
        ),
        torch_version=str(torch.__version__),
        numpy_version=str(np.__version__),
        pandas_version=str(pd.__version__),
        point_estimate_definition=(
            "Mean of pooled patient-level bootstrap metric estimates "
            "across all ECG-sampling iterations."
        ),
        confidence_interval_definition=(
            "Empirical 2.5th and 97.5th percentiles of pooled "
            "patient-level bootstrap metric estimates across "
            "sampling iterations."
        ),
    )

    with (
        output_dir / "evaluation_metadata.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            asdict(metadata),
            handle,
            indent=2,
        )

    print_summary(summary)
    LOGGER.info(
        "Saved evaluation outputs to %s",
        output_dir,
    )


if __name__ == "__main__":
    main()
