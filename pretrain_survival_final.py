#!/usr/bin/env python3
"""Pretrain CARDIA-ECG-A from random initialization on the Alberta-wide ECG corpus.

This script implements the population-scale supervised survival pretraining stage
for the CARDIA-ECG encoder. It uses raw ECG waveforms only and does not load
pretrained model weights.

Workflow
--------
1. Load the Alberta-wide ECG cohort after upstream linkage and health-coverage
   eligibility processing.
2. Remove every patient assigned to the downstream Alberta MACE-free held-out
   test split.
3. Exclude poor-quality ECGs and ECGs acquired at or after the first MACE.
4. Create a patient-disjoint 90%/10% pretraining train/validation split using
   iterative multilabel stratification on event status and follow-up-time bins.
5. Initialize ``ResNetForSurvival_pretrained``—the same configurable
   survival class used for downstream fine-tuning—from scratch, with
   ``config.d_otherfeatures = 0``.
6. Train every model component using the right-censored MTLR objective.
7. Select the checkpoint with the highest validation 10-year time-dependent
   AUROC and export both the full model and the ResNet encoder.


The ECG arrays loaded by this script must already have undergone the separate
upstream waveform preprocessing pipeline and must have shape
``(12, 4096)``.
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

import numpy as np
import pandas as pd
import torch
from sklearn.utils import shuffle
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
from ecg_io import load_ecg_tensor, sample_one_row_per_patient


LOGGER = logging.getLogger("cardia_ecg.pretrain")

TIME_COLUMN = "MACE time"
EVENT_COLUMN = "MACE event"
ECG_ID_COLUMN = "ecgId"
PATIENT_ID_COLUMN = "PATID"
EXPECTED_MTLR_INTERVALS = 304


def is_main_process() -> bool:
    """Return True only for rank 0 under torchrun/DDP."""

    return int(os.environ.get("RANK", "0")) == 0
@dataclass
class PretrainingSplit:
    """Patient-disjoint pretraining train and validation partitions."""

    train_df: pd.DataFrame
    validation_df: pd.DataFrame
    y_train: pd.DataFrame
    y_validation: pd.DataFrame


@dataclass
class RunMetadata:
    """Machine-readable provenance for one CARDIA-ECG-A pretraining run."""

    model_variant: str
    initialization: str
    cohort_path: str
    downstream_split_path: str
    pretraining_split_path: Optional[str]
    split_source: str
    config_path: str
    time_bins_path: str
    output_dir: str
    np_path_template: str
    model_class_name: str
    input_features: List[str]
    d_otherfeatures: int
    seed: int
    validation_fraction: float
    stratification_time_bins: int
    input_ecgs: int
    filtered_corpus_ecgs: int
    corpus_patients: int
    train_ecgs: int
    validation_ecgs: int
    train_patients: int
    validation_patients: int
    excluded_downstream_test_patients: int
    excluded_downstream_test_ecgs: int
    excluded_quality_ecgs: int
    excluded_nonpositive_followup_ecgs: int
    excluded_missing_outcome_ecgs: int
    removed_duplicate_ecg_rows: int
    time_intervals: int
    checkpoint_metric: str
    early_stopping_patience: int
    train_batch_size_per_device: int
    eval_batch_size_per_device: int
    learning_rate: float
    warmup_ratio: float
    weight_decay: float
    num_train_epochs: float
    eval_steps: int
    save_steps: int
    encoder_trainable: bool
    torch_version: str
    numpy_version: str
    pandas_version: str


def load_pickle(path: Path) -> Any:
    """Load a pickle file after checking that it exists."""

    if not path.is_file():
        raise FileNotFoundError(f"Required file does not exist: {path}")
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="utf-8")


def save_pickle(obj: Any, path: Path) -> None:
    """Save an object using the highest available pickle protocol."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)


def _normalized_identifier(series: pd.Series) -> pd.Series:
    """Normalize identifiers for reliable cross-artifact comparisons."""

    return series.astype("string").str.strip()


def _coerce_exclusion_flag(series: pd.Series, column_name: str) -> pd.Series:
    """Convert a quality-exclusion flag to a strict boolean mask."""

    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)

    if pd.api.types.is_numeric_dtype(series):
        values = pd.to_numeric(series, errors="coerce")
        unexpected = values.dropna()[~values.dropna().isin([0, 1])]
        if not unexpected.empty:
            raise ValueError(
                f"{column_name!r} contains numeric values other than 0/1."
            )
        return values.fillna(0).astype(int).astype(bool)

    normalized = series.astype("string").str.strip().str.lower()
    allowed_true = {"true", "1", "yes", "y"}
    allowed_false = {"false", "0", "no", "n", ""}
    observed = set(normalized.dropna().unique())
    unknown = observed.difference(allowed_true | allowed_false)
    if unknown:
        raise ValueError(
            f"{column_name!r} contains unrecognized flag values: "
            f"{sorted(unknown)[:10]}"
        )
    return normalized.isin(allowed_true)


def load_downstream_test_patients(path: Path) -> set[str]:
    """Read all patient IDs assigned to the downstream Dataset A test split."""

    payload = load_pickle(path)
    if not isinstance(payload, (tuple, list)) or len(payload) != 10:
        raise ValueError(
            "The downstream split pickle must contain the 10-object "
            "train/validation/test payload used by finetune_survival_final.py."
        )

    test_df = payload[7]
    if not isinstance(test_df, pd.DataFrame):
        raise TypeError("Object 8 of the downstream split must be test_df.")
    if PATIENT_ID_COLUMN not in test_df.columns:
        raise ValueError(
            f"Downstream test_df is missing {PATIENT_ID_COLUMN!r}."
        )

    patient_ids = _normalized_identifier(
        test_df[PATIENT_ID_COLUMN]
    ).dropna()
    if patient_ids.empty:
        raise ValueError("The downstream test split contains no patient IDs.")

    return set(patient_ids.tolist())



def _derive_survival_outcomes(
    frame: pd.DataFrame,
    acquisition_column: str,
    first_mace_column: str,
    censoring_date_column: str,
    censoring_indicator_column: str,
) -> pd.DataFrame:
    """Create ECG-anchored MACE time and event columns when needed."""

    result = frame.copy()

    if {TIME_COLUMN, EVENT_COLUMN}.issubset(result.columns):
        result[TIME_COLUMN] = pd.to_numeric(
            result[TIME_COLUMN],
            errors="coerce",
        )
        result[EVENT_COLUMN] = pd.to_numeric(
            result[EVENT_COLUMN],
            errors="coerce",
        )
        return result

    required = {
        acquisition_column,
        first_mace_column,
        censoring_date_column,
    }
    missing = required.difference(result.columns)
    if missing:
        raise ValueError(
            "The cohort must contain either precomputed MACE time/event "
            f"columns or the date columns needed to derive them: {sorted(missing)}"
        )

    acquisition = pd.to_datetime(
        result[acquisition_column],
        errors="coerce",
    )
    first_mace = pd.to_datetime(
        result[first_mace_column],
        errors="coerce",
    )
    censoring_date = pd.to_datetime(
        result[censoring_date_column],
        errors="coerce",
    )

    if censoring_indicator_column in result.columns:
        censoring_bit = pd.to_numeric(
            result[censoring_indicator_column],
            errors="coerce",
        )
        event = 1.0 - censoring_bit
    else:
        event = first_mace.notna().astype(float)

    event = pd.Series(event, index=result.index, dtype=float)
    end_date = first_mace.where(event.eq(1.0), censoring_date)

    result[TIME_COLUMN] = (
        end_date - acquisition
    ).dt.total_seconds() / 86_400.0
    result[EVENT_COLUMN] = event
    return result


def prepare_pretraining_corpus(
    cohort_path: Path,
    downstream_test_patients: set[str],
    quality_exclusion_column: str,
    acquisition_column: str,
    first_mace_column: str,
    censoring_date_column: str,
    censoring_indicator_column: str,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Apply the leakage, quality, outcome, and schema rules for CARDIA-ECG-A."""

    cohort = load_pickle(cohort_path)
    if not isinstance(cohort, pd.DataFrame):
        raise TypeError("The Alberta-wide pretraining cohort must be a DataFrame.")

    counts: Dict[str, int] = {"input_ecgs": int(len(cohort))}
    frame = cohort.copy()

    required_identifiers = {ECG_ID_COLUMN, PATIENT_ID_COLUMN}
    missing_identifiers = required_identifiers.difference(frame.columns)
    if missing_identifiers:
        raise ValueError(
            f"Pretraining cohort is missing columns: {sorted(missing_identifiers)}"
        )

    missing_id_mask = (
        frame[ECG_ID_COLUMN].isna()
        | frame[PATIENT_ID_COLUMN].isna()
    )
    frame = frame.loc[~missing_id_mask].copy()

    frame[ECG_ID_COLUMN] = _normalized_identifier(
        frame[ECG_ID_COLUMN]
    )
    frame[PATIENT_ID_COLUMN] = _normalized_identifier(
        frame[PATIENT_ID_COLUMN]
    )

    empty_id_mask = (
        frame[ECG_ID_COLUMN].eq("")
        | frame[PATIENT_ID_COLUMN].eq("")
    )
    frame = frame.loc[~empty_id_mask].copy()

    downstream_mask = frame[PATIENT_ID_COLUMN].isin(
        downstream_test_patients
    )
    counts["excluded_downstream_test_ecgs"] = int(downstream_mask.sum())
    counts["excluded_downstream_test_patients"] = int(
        frame.loc[downstream_mask, PATIENT_ID_COLUMN].nunique()
    )
    frame = frame.loc[~downstream_mask].copy()

    if quality_exclusion_column in frame.columns:
        quality_mask = _coerce_exclusion_flag(
            frame[quality_exclusion_column],
            quality_exclusion_column,
        )
    else:
        quality_mask = pd.Series(False, index=frame.index)
        LOGGER.warning(
            "Quality exclusion column %r was not present. The input artifact "
            "must already exclude poor-quality ECGs.",
            quality_exclusion_column,
        )
    counts["excluded_quality_ecgs"] = int(quality_mask.sum())
    frame = frame.loc[~quality_mask].copy()

    frame = _derive_survival_outcomes(
        frame=frame,
        acquisition_column=acquisition_column,
        first_mace_column=first_mace_column,
        censoring_date_column=censoring_date_column,
        censoring_indicator_column=censoring_indicator_column,
    )

    outcome_missing_mask = (
        ~np.isfinite(pd.to_numeric(frame[TIME_COLUMN], errors="coerce"))
        | ~np.isfinite(pd.to_numeric(frame[EVENT_COLUMN], errors="coerce"))
    )
    counts["excluded_missing_outcome_ecgs"] = int(
        outcome_missing_mask.sum()
    )
    frame = frame.loc[~outcome_missing_mask].copy()

    frame.loc[:, TIME_COLUMN] = pd.to_numeric(
        frame[TIME_COLUMN],
        errors="raise",
    ).astype(float)
    frame.loc[:, EVENT_COLUMN] = pd.to_numeric(
        frame[EVENT_COLUMN],
        errors="raise",
    ).astype(int)

    if not frame[EVENT_COLUMN].isin([0, 1]).all():
        values = sorted(frame[EVENT_COLUMN].unique().tolist())
        raise ValueError(
            f"{EVENT_COLUMN!r} must contain only 0/1, got {values[:10]}."
        )

    nonpositive_mask = frame[TIME_COLUMN].le(0)
    counts["excluded_nonpositive_followup_ecgs"] = int(
        nonpositive_mask.sum()
    )
    frame = frame.loc[~nonpositive_mask].copy()


    if acquisition_column in frame.columns:
        frame.loc[:, acquisition_column] = pd.to_datetime(
            frame[acquisition_column],
            errors="coerce",
        )
        frame = frame.sort_values(
            [PATIENT_ID_COLUMN, acquisition_column, ECG_ID_COLUMN],
            kind="stable",
        )

    inconsistent_ecg_ids = (
        frame.groupby(ECG_ID_COLUMN)[PATIENT_ID_COLUMN]
        .nunique()
        .gt(1)
    )
    if inconsistent_ecg_ids.any():
        example = inconsistent_ecg_ids[
            inconsistent_ecg_ids
        ].index[0]
        raise ValueError(
            f"ECG ID {example!r} is associated with multiple patient IDs."
        )

    before_deduplication = len(frame)
    frame = frame.drop_duplicates(
        subset=ECG_ID_COLUMN,
        keep="first",
    ).reset_index(drop=True)
    counts["removed_duplicate_ecg_rows"] = int(
        before_deduplication - len(frame)
    )

    if frame.empty:
        raise ValueError("No ECGs remain after pretraining-corpus filtering.")

    counts["filtered_corpus_ecgs"] = int(len(frame))
    counts["filtered_corpus_patients"] = int(
        frame[PATIENT_ID_COLUMN].nunique()
    )

    LOGGER.info(
        "Prepared pretraining corpus: %s ECGs from %s patients",
        f"{len(frame):,}",
        f"{frame[PATIENT_ID_COLUMN].nunique():,}",
    )
    return frame, counts


def _patient_index_records(
    cohort: pd.DataFrame,
    acquisition_column: str,
) -> pd.DataFrame:
    """Select one index ECG per patient for split stratification only."""

    sort_columns = [PATIENT_ID_COLUMN]
    if acquisition_column in cohort.columns:
        sort_columns.append(acquisition_column)
    sort_columns.append(ECG_ID_COLUMN)

    ordered = cohort.sort_values(sort_columns, kind="stable")
    patient_index = ordered.drop_duplicates(
        subset=PATIENT_ID_COLUMN,
        keep="first",
    )[
        [PATIENT_ID_COLUMN, TIME_COLUMN, EVENT_COLUMN]
    ].copy()

    if patient_index[PATIENT_ID_COLUMN].duplicated().any():
        raise RuntimeError("Patient index construction produced duplicates.")

    return patient_index.reset_index(drop=True)


def _iterative_patient_train_validation_split(
    patient_index: pd.DataFrame,
    validation_fraction: float,
    n_time_bins: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split patients using iterative multilabel event/time stratification."""

    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must lie strictly between 0 and 1.")
    if n_time_bins < 2:
        raise ValueError("n_time_bins must be at least 2.")

    try:
        from skmultilearn.model_selection import iterative_train_test_split
    except ImportError as exc:
        raise ImportError(
            "scikit-multilearn is required for iterative "
            "multilabel stratification. Install package 'scikit-multilearn'."
        ) from exc

    times = patient_index[TIME_COLUMN].to_numpy(dtype=float)
    events = patient_index[EVENT_COLUMN].to_numpy(dtype=int)

    minimum = float(np.min(times))
    maximum = float(np.max(times))
    if not maximum > minimum:
        raise ValueError(
            "Patient-level follow-up times have no range for stratification."
        )

    edges = np.linspace(
        minimum,
        maximum,
        num=n_time_bins + 1,
        dtype=float,
    )
    time_labels = np.digitize(
        times,
        bins=edges[1:-1],
        right=True,
    )

    row_ids = np.arange(len(patient_index), dtype=np.int64).reshape(-1, 1)

    # Construct a joint stratification label from event status and
    # discretized follow-up time, then encode it as a one-hot
    # multilabel target for iterative stratification.
    joint_labels = events * n_time_bins + time_labels
    multilabel_target = np.eye(
        2 * n_time_bins,
        dtype=np.int64,
    )[joint_labels]

    row_ids, multilabel_target = shuffle(
        row_ids,
        multilabel_target,
        random_state=seed,
    )

    train_rows, _, validation_rows, _ = iterative_train_test_split(
        row_ids,
        multilabel_target,
        test_size=validation_fraction,
    )

    train_rows = np.asarray(train_rows).reshape(-1).astype(np.int64)
    validation_rows = (
        np.asarray(validation_rows).reshape(-1).astype(np.int64)
    )

    train_patients = patient_index.iloc[
        train_rows
    ][PATIENT_ID_COLUMN].to_numpy()
    validation_patients = patient_index.iloc[
        validation_rows
    ][PATIENT_ID_COLUMN].to_numpy()

    if set(train_patients) & set(validation_patients):
        raise RuntimeError("Patient overlap detected after pretraining split.")
    if len(train_patients) + len(validation_patients) != len(patient_index):
        raise RuntimeError("Pretraining split lost or duplicated patients.")

    return train_patients, validation_patients


def load_pretraining_patient_assignments(
    path: Path,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load a fixed patient-level 90%/10% pretraining split artifact.

    Supported formats are:
    - the historical 10-object split payload, where object 2 is train_df and
      object 8 is the 10% internal validation frame stored in the test slot;
    - a dictionary containing ``train_df`` and ``validation_df``.
    """

    if path.suffix.lower() == ".csv":
        assignments = pd.read_csv(path, dtype={PATIENT_ID_COLUMN: "string"})
        required = {PATIENT_ID_COLUMN, "split"}
        missing = required.difference(assignments.columns)
        if missing:
            raise ValueError(
                f"Assignment CSV is missing columns: {sorted(missing)}"
            )
        split_values = assignments["split"].astype("string").str.lower()
        train_patients = _normalized_identifier(
            assignments.loc[split_values.eq("train"), PATIENT_ID_COLUMN]
        ).dropna().unique()
        validation_patients = _normalized_identifier(
            assignments.loc[
                split_values.eq("validation"),
                PATIENT_ID_COLUMN,
            ]
        ).dropna().unique()
    else:
        payload = load_pickle(path)

        if isinstance(payload, Mapping) and {
            "train_patients",
            "validation_patients",
        }.issubset(payload):
            train_patients = np.asarray(
                payload["train_patients"],
                dtype=str,
            )
            validation_patients = np.asarray(
                payload["validation_patients"],
                dtype=str,
            )
        else:
            if isinstance(payload, Mapping):
                train_df = payload.get("train_df")
                validation_df = payload.get("validation_df")
            elif isinstance(payload, (tuple, list)) and len(payload) == 10:
                train_df = payload[1]
                validation_df = payload[7]
            else:
                raise ValueError(
                    "Unsupported pretraining split format. Supply the "
                    "historical 10-object payload, an assignment CSV, or a "
                    "dictionary containing patient assignments."
                )

            for name, frame in (
                ("train_df", train_df),
                ("validation_df", validation_df),
            ):
                if not isinstance(frame, pd.DataFrame):
                    raise TypeError(f"{name} must be a pandas DataFrame.")
                if PATIENT_ID_COLUMN not in frame.columns:
                    raise ValueError(
                        f"{name} is missing {PATIENT_ID_COLUMN!r}."
                    )

            train_patients = _normalized_identifier(
                train_df[PATIENT_ID_COLUMN]
            ).dropna().unique()
            validation_patients = _normalized_identifier(
                validation_df[PATIENT_ID_COLUMN]
            ).dropna().unique()

    if set(train_patients) & set(validation_patients):
        raise ValueError(
            "The fixed pretraining split contains overlapping patients."
        )
    if len(train_patients) == 0 or len(validation_patients) == 0:
        raise ValueError(
            "The fixed pretraining split has an empty partition."
        )

    return train_patients, validation_patients


def create_pretraining_split(
    cohort: pd.DataFrame,
    validation_fraction: float,
    n_time_bins: int,
    seed: int,
    acquisition_column: str,
    fixed_split_path: Optional[Path] = None,
) -> Tuple[PretrainingSplit, str]:
    """Create patient-disjoint ECG-instance training and validation frames."""

    if fixed_split_path is not None:
        train_patients, validation_patients = (
            load_pretraining_patient_assignments(fixed_split_path)
        )
        split_source = f"fixed artifact: {fixed_split_path}"

        corpus_patients = set(cohort[PATIENT_ID_COLUMN].unique())
        assigned_patients = set(train_patients) | set(validation_patients)
        missing_from_corpus = assigned_patients.difference(corpus_patients)
        unassigned = corpus_patients.difference(assigned_patients)

        if missing_from_corpus:
            raise ValueError(
                "The fixed pretraining split contains patients absent from "
                f"the filtered corpus: {len(missing_from_corpus):,}."
            )
        if unassigned:
            raise ValueError(
                "The fixed pretraining split does not assign every filtered "
                f"corpus patient: {len(unassigned):,} unassigned."
            )
    else:
        patient_index = _patient_index_records(
            cohort,
            acquisition_column=acquisition_column,
        )
        train_patients, validation_patients = (
            _iterative_patient_train_validation_split(
                patient_index=patient_index,
                validation_fraction=validation_fraction,
                n_time_bins=n_time_bins,
                seed=seed,
            )
        )
        split_source = (
            "generated iterative joint event/time patient split"
        )

    train_df = cohort.loc[
        cohort[PATIENT_ID_COLUMN].isin(train_patients)
    ].copy()
    validation_df = cohort.loc[
        cohort[PATIENT_ID_COLUMN].isin(validation_patients)
    ].copy()

    if train_df.empty or validation_df.empty:
        raise ValueError("Pretraining train/validation split is empty.")

    train_df = train_df.reset_index(drop=True)
    validation_df = validation_df.reset_index(drop=True)

    for name, frame in (
        ("training", train_df),
        ("validation", validation_df),
    ):
        if frame[ECG_ID_COLUMN].duplicated().any():
            raise ValueError(f"{name} split contains duplicate ECG IDs.")

    overlap = set(train_df[PATIENT_ID_COLUMN]) & set(
        validation_df[PATIENT_ID_COLUMN]
    )
    if overlap:
        raise ValueError(
            f"Patient overlap detected between train and validation: "
            f"{len(overlap)} patients."
        )

    y_full = cohort.set_index(ECG_ID_COLUMN)[
        [TIME_COLUMN, EVENT_COLUMN]
    ]

    train_ecg_ids = train_df[ECG_ID_COLUMN].tolist()
    validation_ecg_ids = validation_df[ECG_ID_COLUMN].tolist()

    result = PretrainingSplit(
        train_df=train_df,
        validation_df=validation_df,
        y_train=y_full.loc[train_ecg_ids].copy(),
        y_validation=y_full.loc[validation_ecg_ids].copy(),
    )

    LOGGER.info(
        "Pretraining split: train=%s ECGs/%s patients; "
        "validation=%s ECGs/%s patients",
        f"{len(train_df):,}",
        f"{train_df[PATIENT_ID_COLUMN].nunique():,}",
        f"{len(validation_df):,}",
        f"{validation_df[PATIENT_ID_COLUMN].nunique():,}",
    )
    return result, split_source



def load_time_bins(path: Path) -> List[np.ndarray]:
    """Load the fixed single-event 304-interval MTLR grid."""

    raw_bins = load_pickle(path)
    if torch.is_tensor(raw_bins):
        raw_bins = raw_bins.detach().cpu().numpy()
    if isinstance(raw_bins, np.ndarray) and raw_bins.ndim == 1:
        raw_bins = [raw_bins]

    if not isinstance(raw_bins, (list, tuple)) or len(raw_bins) != 1:
        raise ValueError(
            "The time-bin pickle must contain one single-event array."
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
        raise ValueError(
            "MTLR finite cutpoints must be positive and strictly increasing."
        )
    if bins.size + 1 != EXPECTED_MTLR_INTERVALS:
        raise ValueError(
            f"Expected {EXPECTED_MTLR_INTERVALS} MTLR intervals, "
            f"but the supplied file defines {bins.size + 1}."
        )

    LOGGER.info("Loaded fixed MTLR time bins from %s", path)
    return [bins]


class ECGDataset(Dataset):
    """ECG-instance dataset used for ECG-only survival pretraining."""

    def __init__(
        self,
        df: pd.DataFrame,
        labels: pd.DataFrame,
        np_path_template: str,
        input_size: int = 4096,
    ) -> None:
        self.df = df.reset_index(drop=True).copy()
        self.labels = labels
        self.np_path_template = np_path_template
        self.input_size = input_size

    def __len__(self) -> int:
        return len(self.df)

    def _load_ecg(self, ecg_id: str) -> torch.Tensor:
        return load_ecg_tensor(
            self.np_path_template,
            ecg_id,
            self.input_size,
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

        return {
            "leads": ecg,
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
    """Deterministically resampled validation set with one ECG per patient."""

    def __init__(self, *args: Any, seed: int = 42, **kwargs: Any) -> None:
        source_df = kwargs["df"] if "df" in kwargs else args[0]
        self.full_df = source_df.reset_index(drop=True).copy()
        self.base_seed = seed
        self.resample_index = 0
        super().__init__(*args, **kwargs)
        self.resample(0)

    def resample(self, resample_index: int) -> None:
        """Choose one ECG per patient using a deterministic evaluation seed."""

        self.resample_index = int(resample_index)
        self.df = sample_one_row_per_patient(
            self.full_df,
            PATIENT_ID_COLUMN,
            self.base_seed + self.resample_index,
        )


class ECGDataCollator:
    """Batch ECG waveforms and right-censored survival labels."""

    def __call__(
        self,
        features: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
        return {
            "pixel_values": torch.stack(
                [item["leads"] for item in features]
            ),
            "labels": [
                torch.stack([item["time"] for item in features]),
                torch.stack([item["event"] for item in features]),
            ],
        }


class ResampleValidationCallback(TrainerCallback):
    """Select a reproducible new ECG per validation patient after evaluation."""

    def __init__(self, validation_dataset: OneECGPerPatientDataset) -> None:
        self.validation_dataset = validation_dataset
        self.evaluation_count = 0

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: Any,
        control: Any,
        **kwargs: Any,
    ) -> None:
        del args, state, control, kwargs
        self.evaluation_count += 1
        self.validation_dataset.resample(self.evaluation_count)


class ValidationMetricPrinterCallback(TrainerCallback):
    """Log validation AUROC at 2-, 5-, and 10-year horizons."""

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
        del args, control, kwargs
        if not metrics:
            return
        LOGGER.info(
            "Validation step %s | AUROC: 2y=%s, 5y=%s, 10y=%s",
            state.global_step,
            self._format(metrics, "eval_auc_2y"),
            self._format(metrics, "eval_auc_5y"),
            self._format(metrics, "eval_auc_10y"),
        )


def configure_pretraining_model(
    config_path: Path,
    time_bin_list: Sequence[np.ndarray],
    model_class_name: str,
) -> torch.nn.Module:
    """Initialize the complete ECG-only pretraining network from scratch."""

    if not config_path.is_file():
        raise FileNotFoundError(
            f"ResNet configuration not found: {config_path}"
        )
    if not hasattr(modeling_resnet, model_class_name):
        raise AttributeError(
            f"modeling_resnet2.py does not define {model_class_name!r}."
        )

    # Loading a configuration file does not load model weights.
    config = ResNetConfig.from_pretrained(str(config_path))
    config.architectures = [model_class_name]
    # ECG-only pretraining: no age, sex, or other tabular covariates.
    config.d_otherfeatures = 0

    
    config.d_model_classification1 = 4096
    config.d_model_classification2 = 4096
    config.num_labels = 4096
    config.C1 = 0.01
    config.n_events = 1
    config.num_time_bins_list = [len(time_bin_list[0]) + 1]
    config.time_bin_list = [
        np.asarray(time_bin_list[0], dtype=float).tolist()
    ]
    config.config_mtlr = {
        "dropout_rate": 0.2,
        "kernel_size": 17,
        "net_filter_size": [64, 128, 196, 256, 320],
        "net_seq_lengh": [5120, 1280, 320, 80, 20],
    }

    model_class = getattr(modeling_resnet, model_class_name)


    model = model_class(
        config=config,
        time_bin_list=list(time_bin_list),
    )

    if model.__class__.__name__ != model_class_name:
        raise RuntimeError(
            "Constructed model class does not match the requested class: "
            f"{model.__class__.__name__!r} vs {model_class_name!r}."
        )
    if int(getattr(model.config, "d_otherfeatures", -1)) != 0:
        raise RuntimeError(
            "CARDIA-ECG-A pretraining must be ECG-only "
            "(config.d_otherfeatures=0)."
        )

    for parameter in model.parameters():
        parameter.requires_grad = True

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    total = sum(parameter.numel() for parameter in model.parameters())
    if trainable != total:
        raise RuntimeError(
            "Pretraining must optimize the complete model, but some "
            "parameters are frozen."
        )

    LOGGER.info(
        "Initialized %s from scratch; trainable parameters: %s/%s",
        model_class_name,
        f"{trainable:,}",
        f"{total:,}",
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
        raise ValueError(
            "Expected single-event MTLR logits with shape [N, T], got "
            f"{logits.shape}."
        )
    return logits


def _extract_labels(label_ids: Any) -> Tuple[np.ndarray, np.ndarray]:
    if not isinstance(label_ids, (tuple, list)) or len(label_ids) != 2:
        raise ValueError(
            "Expected label_ids=[event_time, event_indicator]."
        )
    times = np.asarray(label_ids[0]).reshape(-1)
    events = np.asarray(label_ids[1]).reshape(-1)
    return times, events


def preprocess_logits_for_metrics(
    logits: Any,
    labels: Any,
) -> torch.Tensor:
    """Retain only the single-event MTLR logits during validation."""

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
    """Compute validation time-dependent AUROC using SurvivalEVAL."""

    column_times = np.concatenate(
        ([0.0], np.asarray(time_bin_list[0], dtype=np.float64))
    )

    def compute_metrics(
        prediction: EvalPrediction,
    ) -> Dict[str, float]:
        logits = _extract_logits(prediction.predictions)
        times, events = _extract_labels(prediction.label_ids)

        survival = mtlr_survival(
            torch.as_tensor(logits, dtype=torch.float32)
        )
        survival_values = survival.detach().cpu().numpy()

        if survival_values.shape[1] != len(column_times):
            raise ValueError(
                "Validation survival output and fixed time grid disagree: "
                f"{survival_values.shape[1]} vs {len(column_times)}."
            )

        survival_df = pd.DataFrame(
            survival_values,
            columns=column_times,
            copy=False,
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
            metrics[f"auc_{year}y"] = float(
                evaluator.auc(
                    target_time=float(year * 365)
                )
            )
        return metrics

    return compute_metrics


def make_training_arguments(
    args: argparse.Namespace,
    output_dir: Path,
) -> TrainingArguments:
    """Construct the pretraining TrainingArguments."""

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
        "dataloader_num_workers": args.dataloader_num_workers,
        "seed": args.seed,
        "data_seed": args.seed,
        "optim": "adamw_torch",
        "lr_scheduler_type": "linear",
        "report_to": [],
        "disable_tqdm": False,
        "fp16": args.fp16,
        "bf16": args.bf16,
    }

    parameters = inspect.signature(
        TrainingArguments.__init__
    ).parameters
    if "eval_strategy" in parameters:
        kwargs["eval_strategy"] = "steps"
    else:
        kwargs["evaluation_strategy"] = "steps"

    if "save_safetensors" in parameters:
        kwargs["save_safetensors"] = True

    return TrainingArguments(**kwargs)


def _save_encoder(
    trainer: Trainer,
    path: Path,
) -> None:
    """Save the selected best ResNet encoder for downstream transfer."""

    path.mkdir(parents=True, exist_ok=True)
    model = trainer.model

    accelerator = getattr(trainer, "accelerator", None)
    if accelerator is not None:
        model = accelerator.unwrap_model(model)

    if not hasattr(model, "resnet"):
        raise AttributeError(
            "The selected model does not expose a .resnet encoder."
        )

    try:
        model.resnet.save_pretrained(
            str(path),
            safe_serialization=True,
        )
    except TypeError:
        model.resnet.save_pretrained(str(path))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Pretrain CARDIA-ECG-A from scratch using the Alberta-wide "
            "right-censored MACE survival objective."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--cohort-path",
        type=Path,
        default=Path("data/alberta_wide_pretraining_ecgs.pkl"),
        help=(
            "Alberta-wide ECG cohort after upstream linkage and health-"
            "coverage eligibility processing."
        ),
    )
    parser.add_argument(
        "--downstream-split-path",
        type=Path,
        default=Path("data/splits/no_prior_mace_split.pkl"),
        help=(
            "Fixed downstream Dataset A split; every test-set patient is "
            "removed from the pretraining corpus."
        ),
    )
    parser.add_argument(
        "--pretraining-split-path",
        type=Path,
        default=None,
        help=(
            "Optional fixed 90%/10% pretraining split artifact. When omitted, "
            "the script creates the patient-level split deterministically."
        ),
    )
    parser.add_argument(
        "--time-bins-path",
        type=Path,
        default=Path("data/time_bins/mtlr_time_bins.pkl"),
        help="Fixed common 304-interval MTLR time grid.",
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default=Path("config/resnet_config.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/cardia_ecg_a_pretraining"),
    )
    parser.add_argument(
        "--np-path-template",
        default="data/ecg_arrays/%s.xml.npy.tmp.npy",
    )
    parser.add_argument("--input-size", type=int, default=4096)
    parser.add_argument(
        "--model-class-name",
        default="ResNetForSurvival_pretrained",
        help=(
            "The same configurable survival class used for downstream "
            "fine-tuning. During pretraining it is constructed directly from "
            "ResNetConfig with d_otherfeatures=0 and random weights."
        ),
    )

    parser.add_argument(
        "--quality-exclusion-column",
        default="exclude_by_acartifacts",
    )
    parser.add_argument(
        "--acquisition-column",
        default="dateAcquired",
    )
    parser.add_argument(
        "--first-mace-column",
        default="First_MACE_Date",
    )
    parser.add_argument(
        "--censoring-date-column",
        default="Censoring_Date_MACE",
    )
    parser.add_argument(
        "--censoring-indicator-column",
        default="Censoring_Bit_MACE",
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.10,
    )
    parser.add_argument(
        "--stratification-time-bins",
        type=int,
        default=20,
    )

    parser.add_argument("--train-batch-size", type=int, default=4000)
    parser.add_argument("--eval-batch-size", type=int, default=4000)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--num-train-epochs", type=float, default=5000)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--eval-steps", type=int, default=25)
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=500,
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
    precision_group = parser.add_mutually_exclusive_group()
    precision_group.add_argument("--fp16", action="store_true")
    precision_group.add_argument("--bf16", action="store_true")

    args = parser.parse_args()

    positive_integer_names = (
        "input_size",
        "stratification_time_bins",
        "train_batch_size",
        "eval_batch_size",
        "logging_steps",
        "eval_steps",
        "save_steps",
        "save_total_limit",
        "early_stopping_patience",
    )
    for name in positive_integer_names:
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive.")

    if args.dataloader_num_workers < 0:
        parser.error("--dataloader-num-workers cannot be negative.")
    if not 0.0 < args.validation_fraction < 1.0:
        parser.error("--validation-fraction must lie between 0 and 1.")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive.")
    if not 0.0 <= args.warmup_ratio < 1.0:
        parser.error("--warmup-ratio must lie in [0, 1).")
    if args.weight_decay < 0:
        parser.error("--weight-decay cannot be negative.")
    if args.num_train_epochs <= 0:
        parser.error("--num-train-epochs must be positive.")
    if args.save_steps % args.eval_steps != 0:
        parser.error(
            "--save-steps must be a multiple of --eval-steps when "
            "load_best_model_at_end is enabled."
        )

    return args


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
    )
    set_seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CARDIA-ECG pretraining requires CUDA with the released "
            "survival-model implementation."
        )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    downstream_test_patients = load_downstream_test_patients(
        args.downstream_split_path
    )
    cohort, filter_counts = prepare_pretraining_corpus(
        cohort_path=args.cohort_path,
        downstream_test_patients=downstream_test_patients,
        quality_exclusion_column=args.quality_exclusion_column,
        acquisition_column=args.acquisition_column,
        first_mace_column=args.first_mace_column,
        censoring_date_column=args.censoring_date_column,
        censoring_indicator_column=args.censoring_indicator_column,
    )


    split, split_source = create_pretraining_split(
        cohort=cohort,
        validation_fraction=args.validation_fraction,
        n_time_bins=args.stratification_time_bins,
        seed=args.seed,
        acquisition_column=args.acquisition_column,
        fixed_split_path=args.pretraining_split_path,
    )


    train_patient_ids = (
        split.train_df[PATIENT_ID_COLUMN].drop_duplicates().to_numpy()
    )
    validation_patient_ids = (
        split.validation_df[PATIENT_ID_COLUMN]
        .drop_duplicates()
        .to_numpy()
    )
    assignment_frame = pd.DataFrame(
        {
            PATIENT_ID_COLUMN: np.concatenate(
                [train_patient_ids, validation_patient_ids]
            ),
            "split": (
                ["train"] * len(train_patient_ids)
                + ["validation"] * len(validation_patient_ids)
            ),
        }
    )
    if is_main_process():
        assignment_frame.to_csv(
            output_dir / "pretraining_patient_assignments.csv",
            index=False,
        )
        save_pickle(
            {
                "train_patients": train_patient_ids,
                "validation_patients": validation_patient_ids,
                "input_features": ["raw_12_lead_ecg"],
                "d_otherfeatures": 0,
            },
            output_dir / "pretraining_split.pkl",
        )

    time_bin_list = load_time_bins(args.time_bins_path)
    if is_main_process():
        save_pickle(
            time_bin_list,
            output_dir / "time_bin_list.pkl",
        )

    train_dataset = ECGDataset(
        df=split.train_df,
        labels=split.y_train,
        np_path_template=args.np_path_template,
        input_size=args.input_size,
    )
    validation_dataset = OneECGPerPatientDataset(
        df=split.validation_df,
        labels=split.y_validation,
        np_path_template=args.np_path_template,
        input_size=args.input_size,
        seed=args.seed,
    )

    model = configure_pretraining_model(
        config_path=args.config_path,
        time_bin_list=time_bin_list,
        model_class_name=args.model_class_name,
    )
    training_args = make_training_arguments(
        args,
        output_dir,
    )

    metadata = RunMetadata(
        model_variant="CARDIA-ECG-A",
        initialization=(
            "Random initialization of ResNetForSurvival_pretrained with "
            "ECG-only input (d_otherfeatures=0); no model weights loaded"
        ),
        cohort_path=str(args.cohort_path),
        downstream_split_path=str(args.downstream_split_path),
        pretraining_split_path=(
            str(args.pretraining_split_path)
            if args.pretraining_split_path is not None
            else None
        ),
        split_source=split_source,
        config_path=str(args.config_path),
        time_bins_path=str(args.time_bins_path),
        output_dir=str(output_dir),
        np_path_template=args.np_path_template,
        model_class_name=args.model_class_name,
        input_features=["raw_12_lead_ecg"],
        d_otherfeatures=0,
        seed=args.seed,
        validation_fraction=args.validation_fraction,
        stratification_time_bins=args.stratification_time_bins,
        input_ecgs=filter_counts["input_ecgs"],
        filtered_corpus_ecgs=len(cohort),
        corpus_patients=cohort[PATIENT_ID_COLUMN].nunique(),
        train_ecgs=len(split.train_df),
        validation_ecgs=len(split.validation_df),
        train_patients=split.train_df[PATIENT_ID_COLUMN].nunique(),
        validation_patients=split.validation_df[
            PATIENT_ID_COLUMN
        ].nunique(),
        excluded_downstream_test_patients=filter_counts[
            "excluded_downstream_test_patients"
        ],
        excluded_downstream_test_ecgs=filter_counts[
            "excluded_downstream_test_ecgs"
        ],
        excluded_quality_ecgs=filter_counts[
            "excluded_quality_ecgs"
        ],
        excluded_nonpositive_followup_ecgs=filter_counts[
            "excluded_nonpositive_followup_ecgs"
        ],
        excluded_missing_outcome_ecgs=filter_counts[
            "excluded_missing_outcome_ecgs"
        ],
        removed_duplicate_ecg_rows=filter_counts[
            "removed_duplicate_ecg_rows"
        ],
        time_intervals=len(time_bin_list[0]) + 1,
        checkpoint_metric="validation 10-year time-dependent AUROC",
        early_stopping_patience=args.early_stopping_patience,
        train_batch_size_per_device=args.train_batch_size,
        eval_batch_size_per_device=args.eval_batch_size,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        num_train_epochs=args.num_train_epochs,
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        encoder_trainable=True,
        torch_version=str(torch.__version__),
        numpy_version=str(np.__version__),
        pandas_version=str(pd.__version__),
    )
    if is_main_process():
        with (output_dir / "run_metadata.json").open(
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(asdict(metadata), handle, indent=2)

        with (output_dir / "filter_counts.json").open(
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(filter_counts, handle, indent=2)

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

    if trainer.state.best_model_checkpoint is None:
        raise RuntimeError(
            "Training completed without selecting a best checkpoint."
        )

    # load_best_model_at_end=True means trainer.model now contains the selected
    # validation checkpoint.
    best_model_dir = output_dir / "best_model"
    trainer.save_model(str(best_model_dir))
    encoder_dir = output_dir / "encoder"
    if trainer.is_world_process_zero():
        trainer.state.save_to_json(
            str(output_dir / "trainer_state.json")
        )
        _save_encoder(trainer, encoder_dir)

        best_model_info = {
            "best_model_checkpoint": trainer.state.best_model_checkpoint,
            "best_validation_auc_10y": trainer.state.best_metric,
            "global_step": trainer.state.global_step,
            "full_model_dir": str(best_model_dir),
            "encoder_dir": str(encoder_dir),
            "initialization": "from scratch",
        }
        with (output_dir / "best_model_info.json").open(
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(best_model_info, handle, indent=2)

    LOGGER.info(
        "Selected checkpoint: %s",
        trainer.state.best_model_checkpoint,
    )
    LOGGER.info(
        "Best validation 10-year AUROC: %s",
        trainer.state.best_metric,
    )
    LOGGER.info("Best full model saved to %s", best_model_dir)
    LOGGER.info("Transfer encoder saved to %s", encoder_dir)
    LOGGER.info(
        "No downstream held-out test-set evaluation was performed."
    )


if __name__ == "__main__":
    main()
