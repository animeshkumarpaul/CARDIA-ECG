#!/usr/bin/env python3
"""Create CARDIA-ECG downstream split artifacts.

Dataset A (no prior MACE)
-------------------------
Create the original patient-level 60%/10%/30% train/validation/test split
using iterative stratification on event status and follow-up time.

Dataset B (no prior CVD)
------------------------
Do not create a new random split. Load the Dataset A split and retain the
Dataset A train, validation, and test patient assignments after restricting
to ECGs in the no-prior-CVD cohort.

The saved pickle contains the historical 10 objects used by the training and
evaluation scripts.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.utils import shuffle


PATIENT_ID_COLUMN = "PATID"
ECG_ID_COLUMN = "ecgId"
TIME_COLUMN = "MACE time"
EVENT_COLUMN = "MACE event"
ELIGIBILITY_TIME_COLUMN = "Time_until_MACE"

SEX_COLUMN = "SEX"
AGE_COLUMN = "age_ecg"
FEATURE_COLUMNS: Tuple[str, ...] = (SEX_COLUMN, AGE_COLUMN)

ACQUISITION_COLUMN = "dateAcquired"
FIRST_MACE_COLUMN = "First_MACE_Date"
CENSORING_DATE_COLUMN = "Censoring_Date_MACE"
CENSORING_INDICATOR_COLUMN = "Censoring_Bit_MACE"


COHORTS: Mapping[str, Dict[str, Optional[str]]] = {
    "no_prior_mace": {
        "cohort_path": "data/cohorts/no_prior_mace_cohort.pkl",
        "output_path": "data/splits/no_prior_mace_split.pkl",
        "parent_split_path": None,
    },
    "no_prior_cvd": {
        "cohort_path": "data/cohorts/no_prior_cvd_cohort.pkl",
        "output_path": "data/splits/no_prior_cvd_shared_test_split.pkl",
        "parent_split_path": "data/splits/no_prior_mace_split.pkl",
    },
}


def load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="utf-8")


def save_pickle(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)


def normalize_id(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip()


def encode_sex(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype(np.float32)

    return (
        series.astype("string")
        .str.strip()
        .str.upper()
        .map({"F": 0.0, "M": 1.0})
        .astype(np.float32)
    )


def prepare_eligible_ecgs(cohort: pd.DataFrame) -> pd.DataFrame:
    """Apply the cohort eligibility and construct ECG-anchored outcomes."""

    frame = cohort.copy()

    frame[PATIENT_ID_COLUMN] = normalize_id(frame[PATIENT_ID_COLUMN])
    frame[ECG_ID_COLUMN] = normalize_id(frame[ECG_ID_COLUMN])

    frame = frame.loc[
        frame[PATIENT_ID_COLUMN].notna()
        & frame[ECG_ID_COLUMN].notna()
        & frame[PATIENT_ID_COLUMN].ne("")
        & frame[ECG_ID_COLUMN].ne("")
    ].copy()

    eligibility_time = pd.to_numeric(
        frame[ELIGIBILITY_TIME_COLUMN],
        errors="coerce",
    )
    frame = frame.loc[~eligibility_time.lt(0)].copy()

    acquisition = pd.to_datetime(
        frame[ACQUISITION_COLUMN],
        errors="coerce",
    )
    first_mace = pd.to_datetime(
        frame[FIRST_MACE_COLUMN],
        errors="coerce",
    )
    censoring_date = pd.to_datetime(
        frame[CENSORING_DATE_COLUMN],
        errors="coerce",
    )
    censoring_bit = pd.to_numeric(
        frame[CENSORING_INDICATOR_COLUMN],
        errors="coerce",
    )

    end_date = first_mace.where(
        first_mace.notna(),
        censoring_date,
    )

    frame[TIME_COLUMN] = (
        end_date.dt.normalize()
        - acquisition.dt.normalize()
    ).dt.days.astype(float)

    frame[EVENT_COLUMN] = (
        1.0 - censoring_bit
    ).astype(float)

    frame[SEX_COLUMN] = encode_sex(frame[SEX_COLUMN])
    frame[AGE_COLUMN] = pd.to_numeric(
        frame[AGE_COLUMN],
        errors="coerce",
    )

    frame = frame.loc[
        np.isfinite(frame[TIME_COLUMN])
        & np.isfinite(frame[EVENT_COLUMN])
        & frame[TIME_COLUMN].ge(0)
        & frame[EVENT_COLUMN].isin([0.0, 1.0])
        & frame[AGE_COLUMN].notna()
    ].copy()

    return frame[
        [
            PATIENT_ID_COLUMN,
            ECG_ID_COLUMN,
            TIME_COLUMN,
            EVENT_COLUMN,
            *FEATURE_COLUMNS,
        ]
    ].reset_index(drop=True)


def iterative_split(
    x: np.ndarray,
    y: np.ndarray,
    test_size: float,
    seed: int,
):
    from skmultilearn.model_selection import iterative_train_test_split

    x, y = shuffle(
        x,
        y,
        random_state=seed,
    )
    return iterative_train_test_split(
        x,
        y,
        test_size=test_size,
    )


def split_mace_patients(
    patient_df: pd.DataFrame,
    seed: int,
    n_time_edges: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create the original 60%/10%/30% patient split for Dataset A."""

    x = patient_df.to_numpy()
    columns = patient_df.columns

    times = patient_df["time"].to_numpy(dtype=float)
    events = patient_df["event"].to_numpy(dtype=int)

    edges = np.linspace(
        times.min(),
        times.max(),
        num=n_time_edges,
    )
    time_labels = np.digitize(
        times,
        edges,
        right=True,
    )

    stratification_labels = np.stack(
        [time_labels, events],
        axis=1,
    )

    train_values, _, remaining_values, remaining_labels = iterative_split(
        x=x,
        y=stratification_labels,
        test_size=0.40,
        seed=seed,
    )

    validation_values, _, test_values, _ = iterative_split(
        x=remaining_values,
        y=remaining_labels,
        test_size=0.75,
        seed=seed,
    )

    return (
        pd.DataFrame(train_values, columns=columns),
        pd.DataFrame(validation_values, columns=columns),
        pd.DataFrame(test_values, columns=columns),
    )


def build_artifact(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
):
    """Build the historical 10-object split payload."""

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()

    dev_df = pd.concat(
        [train_df, val_df],
        axis=0,
        ignore_index=True,
    )

    for frame in (dev_df, train_df, val_df, test_df):
        frame.set_index(
            ECG_ID_COLUMN,
            drop=False,
            inplace=True,
        )
        frame.index.name = ECG_ID_COLUMN

    additionalfeatures_dev = dev_df.loc[
        :,
        FEATURE_COLUMNS,
    ].astype(np.float32)

    additionalfeatures_train = train_df.loc[
        :,
        FEATURE_COLUMNS,
    ].astype(np.float32)

    additionalfeatures_val = val_df.loc[
        :,
        FEATURE_COLUMNS,
    ].astype(np.float32)

    additionalfeatures_test = test_df.loc[
        :,
        FEATURE_COLUMNS,
    ].astype(np.float32)

    y_train = train_df.loc[
        :,
        [TIME_COLUMN, EVENT_COLUMN],
    ].astype(np.float32)

    y_val = val_df.loc[
        :,
        [TIME_COLUMN, EVENT_COLUMN],
    ].astype(np.float32)

    y_test = test_df.loc[
        :,
        [TIME_COLUMN, EVENT_COLUMN],
    ].astype(np.float32)

    return (
        additionalfeatures_dev,
        train_df,
        additionalfeatures_train,
        y_train,
        val_df,
        additionalfeatures_val,
        y_val,
        test_df,
        additionalfeatures_test,
        y_test,
    )


def create_mace_split(
    eligible_ecgs: pd.DataFrame,
    seed: int,
    n_time_edges: int,
):
    patient_df = (
        eligible_ecgs[
            [
                PATIENT_ID_COLUMN,
                TIME_COLUMN,
                EVENT_COLUMN,
            ]
        ]
        .drop_duplicates(
            subset=PATIENT_ID_COLUMN,
            keep="first",
        )
        .rename(
            columns={
                TIME_COLUMN: "time",
                EVENT_COLUMN: "event",
            }
        )
        .reset_index(drop=True)
    )

    train_patients, val_patients, test_patients = split_mace_patients(
        patient_df=patient_df,
        seed=seed,
        n_time_edges=n_time_edges,
    )

    train_ids = set(train_patients[PATIENT_ID_COLUMN].astype(str))
    val_ids = set(val_patients[PATIENT_ID_COLUMN].astype(str))
    test_ids = set(test_patients[PATIENT_ID_COLUMN].astype(str))

    train_df = eligible_ecgs.loc[
        eligible_ecgs[PATIENT_ID_COLUMN].isin(train_ids)
    ].copy()

    val_df = eligible_ecgs.loc[
        eligible_ecgs[PATIENT_ID_COLUMN].isin(val_ids)
    ].copy()

    test_df = eligible_ecgs.loc[
        eligible_ecgs[PATIENT_ID_COLUMN].isin(test_ids)
    ].copy()

    return build_artifact(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
    )


def create_cvd_subset(
    eligible_ecgs: pd.DataFrame,
    parent_split,
):
    """Preserve Dataset A assignments and restrict them to Dataset B."""

    parent_train_df = parent_split[1]
    parent_val_df = parent_split[4]
    parent_test_df = parent_split[7]

    train_patients = set(
        normalize_id(
            parent_train_df[PATIENT_ID_COLUMN]
        ).dropna()
    )
    val_patients = set(
        normalize_id(
            parent_val_df[PATIENT_ID_COLUMN]
        ).dropna()
    )
    test_patients = set(
        normalize_id(
            parent_test_df[PATIENT_ID_COLUMN]
        ).dropna()
    )

    train_df = eligible_ecgs.loc[
        eligible_ecgs[PATIENT_ID_COLUMN].isin(train_patients)
    ].copy()

    val_df = eligible_ecgs.loc[
        eligible_ecgs[PATIENT_ID_COLUMN].isin(val_patients)
    ].copy()

    test_df = eligible_ecgs.loc[
        eligible_ecgs[PATIENT_ID_COLUMN].isin(test_patients)
    ].copy()

    return build_artifact(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
    )


def summarize_artifact(artifact) -> Dict[str, int]:
    train_df = artifact[1]
    val_df = artifact[4]
    test_df = artifact[7]

    return {
        "train_ecgs": int(len(train_df)),
        "validation_ecgs": int(len(val_df)),
        "test_ecgs": int(len(test_df)),
        "train_patients": int(
            train_df[PATIENT_ID_COLUMN].nunique()
        ),
        "validation_patients": int(
            val_df[PATIENT_ID_COLUMN].nunique()
        ),
        "test_patients": int(
            test_df[PATIENT_ID_COLUMN].nunique()
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create CARDIA-ECG Dataset A or Dataset B split."
    )

    parser.add_argument(
        "--cohort",
        choices=sorted(COHORTS),
        required=True,
    )
    parser.add_argument(
        "--cohort-path",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--stratification-bin-edges",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec = COHORTS[args.cohort]

    cohort_path = (
        args.cohort_path
        or Path(str(spec["cohort_path"]))
    )
    output_path = (
        args.output_path
        or Path(str(spec["output_path"]))
    )

    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"{output_path} already exists. Use --overwrite."
        )

    cohort = load_pickle(cohort_path)
    eligible_ecgs = prepare_eligible_ecgs(cohort)

    if args.cohort == "no_prior_mace":
        artifact = create_mace_split(
            eligible_ecgs=eligible_ecgs,
            seed=args.seed,
            n_time_edges=args.stratification_bin_edges,
        )
        construction_method = (
            "independent patient-level 60/10/30 iterative split"
        )
        parent_split_path = None

    else:
        parent_split_path = Path(
            str(spec["parent_split_path"])
        )
        parent_split = load_pickle(parent_split_path)

        artifact = create_cvd_subset(
            eligible_ecgs=eligible_ecgs,
            parent_split=parent_split,
        )
        construction_method = (
            "subset of Dataset A train, validation, and test assignments"
        )

    save_pickle(
        artifact,
        output_path,
    )

    metadata = {
        "cohort": args.cohort,
        "cohort_path": str(cohort_path),
        "output_path": str(output_path),
        "construction_method": construction_method,
        "parent_split_path": (
            str(parent_split_path)
            if parent_split_path is not None
            else None
        ),
        "seed": (
            args.seed
            if args.cohort == "no_prior_mace"
            else None
        ),
        "stratification_bin_edges": (
            args.stratification_bin_edges
            if args.cohort == "no_prior_mace"
            else None
        ),
        **summarize_artifact(artifact),
    }

    metadata_path = output_path.with_suffix(
        output_path.suffix + ".metadata.json"
    )
    metadata_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    with metadata_path.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            metadata,
            handle,
            indent=2,
        )

    print(f"Saved split: {output_path}")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
