#!/usr/bin/env python3
"""Preprocess Alberta and MIMIC-IV-ECG waveforms for CARDIA-ECG.



Common processing
-----------------
- Use 12-lead ECGs sampled at 500 Hz.
- Retain the first 4,096 samples per lead.
- Apply a 151-tap linear-phase FIR bandpass filter from 0.05 to 47 Hz.
- Apply the filter with ``scipy.signal.lfilter`` along the time axis.
- Independently min-max normalize each lead to [-1, 1]:

      x' = 2 * (x - min(x)) / (max(x) - min(x) + 1e-8) - 1

Alberta-specific processing
---------------------------
- Input files are compressed NumPy arrays named ``*.xml.npy.gz``.
- Arrays may be stored as ``(12, T)`` or ``(T, 12)``.
- Raw values are multiplied by ``5e-3`` before filtering.
- The study ECGs contain more than 4,096 samples.
- Alberta waveform-quality filtering was performed upstream. This script does
  not interpolate or zero non-finite Alberta samples as it does not have non-finite values.

MIMIC-IV-ECG-specific processing
--------------------------------
- Load WFDB physical signals.
- Retain only records sampled at 500 Hz.
- Convert non-finite samples to NaN.
- Linearly interpolate partially non-finite leads in both directions.
- Set entirely non-finite leads to zero.
- Reorder leads to:
  I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6.
- After filtering and normalization, reset originally entirely non-finite
  leads to zero.
- Replace any remaining non-finite output values with zero.


Examples
--------
Alberta::

    python ecg_preprocessing.py alberta \
        --input-dir /path/to/raw/2021_ecg_np \
        --output-dir /path/to/processed/2021_ecg_np2 \
        --workers 32

The default Alberta filename convention is compatible with the released model
scripts and produces ``<ecg_id>.xml.npy.tmp.npy``.

MIMIC-IV-ECG::

    python ecg_preprocessing.py mimic \
        --records-root /path/to/mimic-iv-ecg/files \
        --output-dir /path/to/processed/mimic_ecg \
        --workers 16
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import logging
import math
import os
import platform
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import repeat
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy
from scipy.signal import firwin, lfilter
from tqdm.auto import tqdm


LOGGER = logging.getLogger("cardia_ecg.preprocessing")

FS = 500.0
BANDPASS = (0.05, 47.0)
NUMTAPS = (int(0.3 * FS) | 1)
INPUT_SIZE = 4096
EPS = 1e-8
ALBERTA_SCALE_FACTOR = 5e-3

ALBERTA_INPUT_SUFFIX = ".xml.npy.gz"
ALBERTA_OUTPUT_SUFFIX = ".xml.npy.tmp.npy"

STANDARD_LEADS: Tuple[str, ...] = (
    "I",
    "II",
    "III",
    "aVR",
    "aVL",
    "aVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
)


@dataclass(frozen=True)
class PreprocessingConfig:
    """Configuration shared by worker processes."""

    dataset: str
    output_dir: str
    input_size: int = INPUT_SIZE
    sampling_frequency: float = FS
    low_cutoff_hz: float = BANDPASS[0]
    high_cutoff_hz: float = BANDPASS[1]
    numtaps: int = NUMTAPS
    epsilon: float = EPS
    output_dtype: str = "float32"
    output_suffix: str = ".npy"
    overwrite: bool = False
    verify_existing: bool = False
    alberta_scale_factor: float = ALBERTA_SCALE_FACTOR
    flatten_mimic_output: bool = False


@dataclass
class ProcessingResult:
    """One auditable QC record."""

    dataset: str
    source_path: str
    output_path: str
    status: str
    error: str = ""
    sampling_frequency: str = ""
    input_shape: str = ""
    output_shape: str = ""
    transposed_input: bool = False
    nonfinite_samples_before_repair: int = 0
    entirely_nonfinite_leads: int = 0
    nonfinite_samples_after_repair: int = 0
    output_dtype: str = ""
    lead_order: str = ""


def parse_dtype(name: str) -> np.dtype:
    """Return an allowed NumPy storage dtype."""

    dtype = np.dtype(name)
    if dtype not in (np.dtype("float16"), np.dtype("float32")):
        raise ValueError(
            f"Output dtype must be float16 or float32, received {name!r}."
        )
    return dtype


def validate_config(config: PreprocessingConfig) -> None:
    """Validate the public preprocessing configuration."""

    if config.dataset not in {"alberta", "mimic"}:
        raise ValueError(f"Unsupported dataset: {config.dataset!r}")
    if config.input_size <= 0:
        raise ValueError("input_size must be positive.")
    if config.sampling_frequency <= 0:
        raise ValueError("sampling_frequency must be positive.")
    if config.numtaps <= 0 or config.numtaps % 2 == 0:
        raise ValueError("numtaps must be a positive odd integer.")
    if not 0 < config.low_cutoff_hz < config.high_cutoff_hz:
        raise ValueError("Bandpass cutoffs must satisfy 0 < low < high.")
    if config.high_cutoff_hz >= config.sampling_frequency / 2:
        raise ValueError(
            "The high cutoff must be below the Nyquist frequency."
        )
    if config.epsilon <= 0:
        raise ValueError("epsilon must be positive.")
    if config.alberta_scale_factor <= 0:
        raise ValueError("alberta_scale_factor must be positive.")
    if not config.output_suffix:
        raise ValueError("output_suffix cannot be empty.")
    parse_dtype(config.output_dtype)


@lru_cache(maxsize=16)
def build_fir(
    sampling_frequency: float,
    low_cutoff_hz: float,
    high_cutoff_hz: float,
    numtaps: int,
) -> np.ndarray:
    """Build FIR filter."""

    return firwin(
        numtaps=numtaps,
        cutoff=[low_cutoff_hz, high_cutoff_hz],
        pass_zero=False,
        fs=sampling_frequency,
    )


def standardize_orientation(
    array: np.ndarray,
) -> Tuple[np.ndarray, bool]:
    """Return an ECG with shape ``(12, samples)``."""

    if array.ndim != 2:
        raise ValueError(
            f"Expected a two-dimensional ECG, received shape {array.shape}."
        )
    if array.shape[0] == 12:
        return array, False
    if array.shape[1] == 12:
        return array.T, True

    raise ValueError(
        f"No 12-lead axis was found in ECG shape {array.shape}."
    )


def retain_first_samples(
    ecg: np.ndarray,
    input_size: int,
) -> np.ndarray:
    """Retain the first fixed-length waveform segment."""

    # All ECGs used in the study were longer than 4,096 samples. This is a
    # defensive check for users applying the public script to other datasets.
    if ecg.shape[1] < input_size:
        raise ValueError(
            f"Only {ecg.shape[1]} samples are available; "
            f"{input_size} are required."
        )

    retained = ecg[:, :input_size]
    if retained.shape != (12, input_size):
        raise RuntimeError(
            f"Unexpected retained shape {retained.shape}; "
            f"expected (12, {input_size})."
        )
    return retained


def minmax_to_minus1_plus1(
    ecg: np.ndarray,
    epsilon: float,
) -> np.ndarray:
    """Normalize each lead independently to approximately [-1, 1]."""

    lead_min = ecg.min(axis=1, keepdims=True)
    lead_max = ecg.max(axis=1, keepdims=True)

    return (
        2.0
        * (ecg - lead_min)
        / (lead_max - lead_min + epsilon)
        - 1.0
    )


def filter_and_normalize(
    ecg: np.ndarray,
    config: PreprocessingConfig,
) -> np.ndarray:
    """Apply the common FIR filtering and per-lead normalization."""

    coefficients = build_fir(
        config.sampling_frequency,
        config.low_cutoff_hz,
        config.high_cutoff_hz,
        config.numtaps,
    )

    filtered = lfilter(
        coefficients,
        [1.0],
        ecg,
        axis=1,
    )
    normalized = minmax_to_minus1_plus1(
        filtered,
        config.epsilon,
    )

    return normalized.astype(
        parse_dtype(config.output_dtype),
        copy=False,
    )


def atomic_save_numpy(
    output_path: Path,
    array: np.ndarray,
) -> None:
    """Atomically save an array without allowing suffix modification."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(
        f".{output_path.name}.tmp-{os.getpid()}"
    )

    try:
        with temporary_path.open("wb") as handle:
            np.save(handle, array, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def verify_existing_output(
    output_path: Path,
    config: PreprocessingConfig,
) -> None:
    """Validate the shape of an existing output before skipping it."""

    with output_path.open("rb") as handle:
        existing = np.load(handle, allow_pickle=False)

    expected_shape = (12, config.input_size)
    if existing.shape != expected_shape:
        raise ValueError(
            f"Existing output {output_path} has shape {existing.shape}; "
            f"expected {expected_shape}."
        )


# ---------------------------------------------------------------------------
# Alberta preprocessing
# ---------------------------------------------------------------------------


def alberta_ecg_id(input_path: Path) -> str:
    """Extract the ECG identifier from ``<id>.xml.npy.gz``."""

    if not input_path.name.endswith(ALBERTA_INPUT_SUFFIX):
        raise ValueError(
            f"Expected filename ending in {ALBERTA_INPUT_SUFFIX!r}, "
            f"received {input_path.name!r}."
        )
    return input_path.name[: -len(ALBERTA_INPUT_SUFFIX)]


def alberta_output_path(
    input_path: Path,
    config: PreprocessingConfig,
) -> Path:
    return (
        Path(config.output_dir)
        / f"{alberta_ecg_id(input_path)}{config.output_suffix}"
    )


def process_alberta_record(
    input_path_string: str,
    config: PreprocessingConfig,
) -> ProcessingResult:
    """Process one Alberta compressed NumPy ECG."""

    input_path = Path(input_path_string)
    output_path = alberta_output_path(input_path, config)

    result = ProcessingResult(
        dataset="alberta",
        source_path=str(input_path),
        output_path=str(output_path),
        status="failed",
        sampling_frequency=f"{config.sampling_frequency:g}",
        output_dtype=config.output_dtype,
        lead_order=",".join(STANDARD_LEADS),
    )

    try:
        if output_path.exists() and not config.overwrite:
            if config.verify_existing:
                verify_existing_output(output_path, config)

            result.status = "skipped_existing"
            result.output_shape = f"12x{config.input_size}"
            return result

        with gzip.open(input_path, "rb") as handle:
            raw = np.load(handle, allow_pickle=False)

        result.input_shape = "x".join(str(value) for value in raw.shape)

        ecg, transposed = standardize_orientation(raw)
        result.transposed_input = transposed
        ecg = retain_first_samples(
            ecg,
            config.input_size,
        )

        ecg = ecg.astype(
            np.float32,
            copy=False,
        )
        ecg *= np.float32(
            config.alberta_scale_factor
        )

        # Alberta waveform-quality filtering was completed upstream. This
        # reproduces the historical preprocessing without MIMIC-style repair.
        processed = filter_and_normalize(
            ecg,
            config,
        )

        atomic_save_numpy(
            output_path,
            processed,
        )

        result.status = "processed"
        result.output_shape = "x".join(
            str(value) for value in processed.shape
        )
        return result

    except Exception as exc:
        result.error = (
            f"{type(exc).__name__}: {exc}"
        )
        return result


# ---------------------------------------------------------------------------
# MIMIC-IV-ECG preprocessing
# ---------------------------------------------------------------------------


def normalize_lead_name(name: Any) -> str:
    """Normalize WFDB lead names to the Alberta convention."""

    compact = re.sub(
        r"[^A-Za-z0-9]",
        "",
        str(name),
    ).upper()

    mapping: Mapping[str, str] = {
        "I": "I",
        "II": "II",
        "III": "III",
        "AVR": "aVR",
        "AVL": "aVL",
        "AVF": "aVF",
        "V1": "V1",
        "V2": "V2",
        "V3": "V3",
        "V4": "V4",
        "V5": "V5",
        "V6": "V6",
    }

    if compact not in mapping:
        raise ValueError(
            f"Unrecognized ECG lead name: {name!r}"
        )

    return mapping[compact]


def get_alberta_lead_positions(
    signal_names: Sequence[Any],
) -> np.ndarray:
    """Return the WFDB column positions in Alberta lead order."""

    normalized_names = [
        normalize_lead_name(name)
        for name in signal_names
    ]

    positions: Dict[str, int] = {}

    for position, lead_name in enumerate(
        normalized_names
    ):
        if lead_name in positions:
            raise ValueError(
                f"Duplicate ECG lead: {lead_name}"
            )
        positions[lead_name] = position

    missing = [
        lead_name
        for lead_name in STANDARD_LEADS
        if lead_name not in positions
    ]

    if missing:
        raise ValueError(
            f"Missing required ECG leads: {missing}"
        )

    return np.asarray(
        [
            positions[lead_name]
            for lead_name in STANDARD_LEADS
        ],
        dtype=np.int64,
    )


def interpolate_mimic_signal(
    signal: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Repair non-finite values in a WFDB ``[samples, leads]`` signal.

    Returns
    -------
    repaired_signal
        Repaired signal with shape ``[samples, leads]``.
    entirely_nonfinite_mask
        Boolean mask in the original WFDB channel order.
    nonfinite_before
        Number of non-finite samples before repair.
    nonfinite_after
        Number of non-finite samples remaining after repair.
    """

    repaired = np.asarray(
        signal,
        dtype=np.float32,
    ).copy()

    if repaired.ndim != 2:
        raise ValueError(
            f"Expected signal [samples, leads], "
            f"received {repaired.shape}."
        )

    nonfinite_before = int(
        (~np.isfinite(repaired)).sum()
    )

    repaired[
        ~np.isfinite(repaired)
    ] = np.nan

    entirely_nonfinite_mask = np.zeros(
        repaired.shape[1],
        dtype=bool,
    )

    for channel in range(
        repaired.shape[1]
    ):
        series = pd.Series(
            repaired[:, channel]
        )

        if series.isna().all():
            repaired[:, channel] = 0.0
            entirely_nonfinite_mask[channel] = True

        elif series.isna().any():
            repaired[:, channel] = (
                series.interpolate(
                    method="linear",
                    limit_direction="both",
                )
                .to_numpy(
                    dtype=np.float32
                )
            )

    repaired[
        ~np.isfinite(repaired)
    ] = 0.0

    nonfinite_after = int(
        (~np.isfinite(repaired)).sum()
    )

    return (
        repaired,
        entirely_nonfinite_mask,
        nonfinite_before,
        nonfinite_after,
    )


def mimic_output_path(
    header_path: Path,
    records_root: Path,
    config: PreprocessingConfig,
) -> Path:
    """Create a output path for a WFDB record."""

    relative_record = (
        header_path
        .relative_to(records_root)
        .with_suffix("")
    )

    filename = (
        f"{relative_record.name}"
        f"{config.output_suffix}"
    )

    if config.flatten_mimic_output:
        return (
            Path(config.output_dir)
            / filename
        )

    return (
        Path(config.output_dir)
        / relative_record.parent
        / filename
    )


def process_mimic_record(
    task: Tuple[str, str],
    config: PreprocessingConfig,
) -> ProcessingResult:
    """Process one MIMIC-IV-ECG WFDB record."""

    header_path = Path(task[0])
    records_root = Path(task[1])

    output_path = mimic_output_path(
        header_path,
        records_root,
        config,
    )

    result = ProcessingResult(
        dataset="mimic",
        source_path=str(header_path),
        output_path=str(output_path),
        status="failed",
        output_dtype=config.output_dtype,
        lead_order=",".join(STANDARD_LEADS),
    )

    try:
        if output_path.exists() and not config.overwrite:
            if config.verify_existing:
                verify_existing_output(
                    output_path,
                    config,
                )

            result.status = "skipped_existing"
            result.output_shape = f"12x{config.input_size}"
            return result

        try:
            import wfdb
        except ImportError as exc:
            raise ImportError(
                "MIMIC preprocessing requires the wfdb package."
            ) from exc

        record = wfdb.rdrecord(
            str(
                header_path.with_suffix("")
            ),
            physical=True,
        )

        sampling_frequency = float(
            record.fs
        )
        result.sampling_frequency = (
            f"{sampling_frequency:g}"
        )

        if not math.isclose(
            sampling_frequency,
            config.sampling_frequency,
            rel_tol=0.0,
            abs_tol=1e-6,
        ):
            result.status = (
                "excluded_sampling_frequency"
            )
            result.error = (
                f"Expected {config.sampling_frequency:g} Hz; "
                f"received {sampling_frequency:g} Hz."
            )
            return result

        if record.p_signal is None:
            raise ValueError(
                "WFDB record has no physical signal."
            )

        raw_signal = np.asarray(
            record.p_signal
        )
        result.input_shape = "x".join(
            str(value)
            for value in raw_signal.shape
        )

        (
            repaired_signal,
            entirely_nonfinite_original_order,
            nonfinite_before,
            nonfinite_after,
        ) = interpolate_mimic_signal(
            raw_signal
        )

        positions = get_alberta_lead_positions(
            record.sig_name
        )

        ecg = (
            repaired_signal[:, positions]
            .T
        )

        entirely_nonfinite_alberta_order = (
            entirely_nonfinite_original_order[
                positions
            ]
        )

        ecg = retain_first_samples(
            ecg,
            config.input_size,
        )

        ecg = ecg.astype(
            np.float32,
            copy=False,
        )

        processed = filter_and_normalize(
            ecg,
            config,
        )


        processed[
            entirely_nonfinite_alberta_order,
            :,
        ] = 0.0

        processed = np.nan_to_num(
            processed,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
            copy=False,
        ).astype(
            parse_dtype(
                config.output_dtype
            ),
            copy=False,
        )

        atomic_save_numpy(
            output_path,
            processed,
        )

        result.nonfinite_samples_before_repair = (
            nonfinite_before
        )
        result.entirely_nonfinite_leads = int(
            entirely_nonfinite_alberta_order.sum()
        )
        result.nonfinite_samples_after_repair = (
            nonfinite_after
        )
        result.status = "processed"
        result.output_shape = "x".join(
            str(value)
            for value in processed.shape
        )
        return result

    except Exception as exc:
        result.error = (
            f"{type(exc).__name__}: {exc}"
        )
        return result


# ---------------------------------------------------------------------------
# Batch execution and command-line interface
# ---------------------------------------------------------------------------


def iter_alberta_inputs(
    input_dir: Path,
    recursive: bool,
) -> Iterator[Path]:
    """Yield Alberta compressed NumPy files."""

    pattern = (
        f"*{ALBERTA_INPUT_SUFFIX}"
    )

    if recursive:
        yield from input_dir.rglob(
            pattern
        )
    else:
        yield from input_dir.glob(
            pattern
        )


def iter_mimic_headers(
    records_root: Path,
) -> Iterator[Path]:
    """Yield WFDB header files recursively."""

    yield from records_root.rglob(
        "*.hea"
    )


def resolve_worker_count(
    requested_workers: int,
) -> int:
    if requested_workers < 0:
        raise ValueError(
            "workers cannot be negative."
        )
    if requested_workers > 0:
        return requested_workers

    return max(
        1,
        (os.cpu_count() or 2) - 1,
    )


def result_fieldnames() -> Sequence[str]:
    return list(
        ProcessingResult.__dataclass_fields__
    )


def process_tasks(
    tasks: Sequence[Any],
    worker: Any,
    config: PreprocessingConfig,
    workers: int,
    qc_report_path: Path,
) -> Dict[str, int]:
    """Process all records and stream one QC row per record."""

    qc_report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    counts: Dict[str, int] = {}

    with qc_report_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=result_fieldnames(),
        )
        writer.writeheader()

        executor: Optional[
            ProcessPoolExecutor
        ] = None

        if workers == 1:
            iterator = (
                worker(task, config)
                for task in tasks
            )
        else:
            executor = ProcessPoolExecutor(
                max_workers=workers
            )
            iterator = executor.map(
                worker,
                tasks,
                repeat(config),
                chunksize=16,
            )

        try:
            for result in tqdm(
                iterator,
                total=len(tasks),
                desc=(
                    f"Preprocessing "
                    f"{config.dataset} ECGs"
                ),
            ):
                writer.writerow(
                    asdict(result)
                )
                counts[result.status] = (
                    counts.get(
                        result.status,
                        0,
                    )
                    + 1
                )
        finally:
            if executor is not None:
                executor.shutdown()

    return counts


def write_configuration_report(
    config: PreprocessingConfig,
    output_path: Path,
) -> None:
    """Write preprocessing parameters and software versions."""

    metadata: Dict[str, Any] = {
        "preprocessing": asdict(config),
        "lead_order": list(
            STANDARD_LEADS
        ),
        "normalization_formula": (
            "2*(x-min(x))/(max(x)-min(x)+epsilon)-1"
        ),
        "command": sys.argv,
        "python_version": (
            platform.python_version()
        ),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scipy_version": scipy.__version__,
    }

    try:
        import wfdb
    except ImportError:
        metadata["wfdb_version"] = None
    else:
        metadata["wfdb_version"] = getattr(
            wfdb,
            "__version__",
            "unknown",
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            metadata,
            handle,
            indent=2,
        )


def add_common_arguments(
    parser: argparse.ArgumentParser,
) -> None:
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--input-size",
        type=int,
        default=INPUT_SIZE,
    )
    parser.add_argument(
        "--sampling-frequency",
        type=float,
        default=FS,
    )
    parser.add_argument(
        "--low-cutoff-hz",
        type=float,
        default=BANDPASS[0],
    )
    parser.add_argument(
        "--high-cutoff-hz",
        type=float,
        default=BANDPASS[1],
    )
    parser.add_argument(
        "--numtaps",
        type=int,
        default=NUMTAPS,
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=EPS,
    )
    parser.add_argument(
        "--output-dtype",
        choices=(
            "float16",
            "float32",
        ),
        default=None,
    )
    parser.add_argument(
        "--output-suffix",
        default=None,
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help=(
            "Worker processes. "
            "Zero uses CPU count minus one."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )
    parser.add_argument(
        "--verify-existing",
        action="store_true",
    )
    parser.add_argument(
        "--qc-report",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--config-report",
        type=Path,
        default=None,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Preprocess CARDIA-ECG Alberta "
            "or MIMIC-IV-ECG waveforms."
        ),
        formatter_class=(
            argparse.ArgumentDefaultsHelpFormatter
        ),
    )

    subparsers = parser.add_subparsers(
        dest="dataset",
        required=True,
    )

    alberta_parser = subparsers.add_parser(
        "alberta",
        formatter_class=(
            argparse.ArgumentDefaultsHelpFormatter
        ),
    )
    add_common_arguments(
        alberta_parser
    )
    alberta_parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
    )
    alberta_parser.add_argument(
        "--recursive",
        action="store_true",
    )
    alberta_parser.add_argument(
        "--scale-factor",
        type=float,
        default=ALBERTA_SCALE_FACTOR,
    )
    alberta_parser.set_defaults(
        output_dtype_default="float16",
        output_suffix_default=(
            ALBERTA_OUTPUT_SUFFIX
        ),
    )

    mimic_parser = subparsers.add_parser(
        "mimic",
        formatter_class=(
            argparse.ArgumentDefaultsHelpFormatter
        ),
    )
    add_common_arguments(
        mimic_parser
    )
    mimic_parser.add_argument(
        "--records-root",
        type=Path,
        required=True,
    )
    mimic_parser.add_argument(
        "--flatten-output",
        action="store_true",
    )
    mimic_parser.set_defaults(
        output_dtype_default="float32",
        output_suffix_default=".npy",
    )

    args = parser.parse_args()

    args.output_dtype = (
        args.output_dtype
        or args.output_dtype_default
    )
    args.output_suffix = (
        args.output_suffix
        or args.output_suffix_default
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

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    config = PreprocessingConfig(
        dataset=args.dataset,
        output_dir=str(
            args.output_dir
        ),
        input_size=args.input_size,
        sampling_frequency=(
            args.sampling_frequency
        ),
        low_cutoff_hz=(
            args.low_cutoff_hz
        ),
        high_cutoff_hz=(
            args.high_cutoff_hz
        ),
        numtaps=args.numtaps,
        epsilon=args.epsilon,
        output_dtype=(
            args.output_dtype
        ),
        output_suffix=(
            args.output_suffix
        ),
        overwrite=args.overwrite,
        verify_existing=(
            args.verify_existing
        ),
        alberta_scale_factor=getattr(
            args,
            "scale_factor",
            ALBERTA_SCALE_FACTOR,
        ),
        flatten_mimic_output=getattr(
            args,
            "flatten_output",
            False,
        ),
    )

    validate_config(
        config
    )

    qc_report_path = (
        args.qc_report
        or args.output_dir
        / f"{args.dataset}_preprocessing_qc.csv"
    )

    config_report_path = (
        args.config_report
        or args.output_dir
        / f"{args.dataset}_preprocessing_config.json"
    )

    write_configuration_report(
        config,
        config_report_path,
    )

    if args.dataset == "alberta":
        if not args.input_dir.is_dir():
            raise FileNotFoundError(
                args.input_dir
            )

        tasks: Sequence[Any] = sorted(
            str(path)
            for path in iter_alberta_inputs(
                args.input_dir,
                args.recursive,
            )
        )

        worker = process_alberta_record

    else:
        if not args.records_root.is_dir():
            raise FileNotFoundError(
                args.records_root
            )

        headers = sorted(
            iter_mimic_headers(
                args.records_root
            )
        )

        tasks = [
            (
                str(header_path),
                str(args.records_root),
            )
            for header_path in headers
        ]

        worker = process_mimic_record

    if not tasks:
        raise FileNotFoundError(
            f"No {args.dataset} ECG records were found."
        )

    workers = resolve_worker_count(
        args.workers
    )

    LOGGER.info(
        "Found %s records; using %s worker process(es).",
        f"{len(tasks):,}",
        workers,
    )

    counts = process_tasks(
        tasks=tasks,
        worker=worker,
        config=config,
        workers=workers,
        qc_report_path=(
            qc_report_path
        ),
    )

    LOGGER.info(
        "Processing summary:"
    )

    for status, count in sorted(
        counts.items()
    ):
        LOGGER.info(
            "  %s: %s",
            status,
            f"{count:,}",
        )

    LOGGER.info(
        "QC report: %s",
        qc_report_path,
    )
    LOGGER.info(
        "Configuration report: %s",
        config_report_path,
    )

    if counts.get("failed", 0):
        raise SystemExit(
            f"{counts['failed']:,} record(s) failed. "
            f"Review {qc_report_path}."
        )


if __name__ == "__main__":
    main()
