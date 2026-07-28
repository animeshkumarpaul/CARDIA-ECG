"""Shared ECG loading and patient-level sampling utilities.

All scripts use the same strict waveform loader and deterministic
one-ECG-per-patient sampling implementation. Training and pretraining datasets
may catch loader exceptions and move to the next sample; held-out evaluation
does not substitute another ECG.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch


def load_ecg_tensor(
    np_path_template: str,
    ecg_id: Any,
    input_size: int = 4096,
) -> torch.Tensor:
    """Load one preprocessed ECG and enforce the released tensor contract.

    The upstream preprocessing pipeline must save each ECG as a finite
    ``float``-compatible NumPy array with shape ``(12, input_size)``.
    Missing, unreadable, malformed, or non-finite arrays raise an exception.
    The calling dataset determines whether to propagate the exception or skip
    to another training sample.
    """

    path = Path(np_path_template % ecg_id)
    if not path.is_file():
        raise FileNotFoundError(f"ECG array not found: {path}")

    try:
        ecg = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise RuntimeError(
            f"Unable to load ECG {ecg_id!r} from {path}"
        ) from exc

    expected_shape = (12, int(input_size))
    if ecg.shape != expected_shape:
        raise ValueError(
            f"ECG {ecg_id!r} has shape {ecg.shape}; "
            f"expected {expected_shape}."
        )
    if not np.isfinite(ecg).all():
        raise ValueError(
            f"ECG {ecg_id!r} contains NaN or infinite values."
        )

    return torch.as_tensor(ecg, dtype=torch.float32)


def sample_one_row_per_patient(
    dataframe: pd.DataFrame,
    patient_id_column: str,
    seed: int,
) -> pd.DataFrame:
    """Select one row per patient deterministically using NumPy Generator."""

    if patient_id_column not in dataframe.columns:
        raise ValueError(
            f"Dataframe is missing patient column {patient_id_column!r}."
        )
    if dataframe.empty:
        raise ValueError("Cannot sample from an empty dataframe.")

    rng = np.random.default_rng(seed)
    positions_by_patient: Dict[Any, List[int]] = {}
    patient_values = dataframe[patient_id_column].to_numpy()

    for position, patient_id in enumerate(patient_values):
        positions_by_patient.setdefault(patient_id, []).append(position)

    selected_positions = np.fromiter(
        (
            positions[rng.integers(len(positions))]
            for positions in positions_by_patient.values()
        ),
        dtype=np.int64,
        count=len(positions_by_patient),
    )

    sampled = dataframe.iloc[selected_positions].reset_index(drop=True)
    if sampled[patient_id_column].duplicated().any():
        raise RuntimeError(
            "One-ECG-per-patient sampling produced duplicate patients."
        )
    return sampled
