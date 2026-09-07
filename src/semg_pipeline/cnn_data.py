from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .batch_qc import load_config as load_preprocessing_config
from .features import iter_window_bounds
from .io import load_recording
from .preprocessing import preprocess


@dataclass(frozen=True)
class WindowRecord:
    window_id: str
    segment_id: str
    file_id: str
    relative_path: str
    participant_id: str
    hand: str
    shape: str
    size_mm: int
    grip: str
    cycle_index: int
    start_sample: int
    end_sample: int


def load_shape_window_index(
    segments_path: Path,
    sampling_rate_hz: float,
    window_length_s: float,
    window_step_s: float,
    include_grip: str,
    labels: tuple[str, ...],
    include_status: set[str],
    include_sizes_mm: set[int] | None = None,
) -> list[WindowRecord]:
    window_samples = int(round(window_length_s * sampling_rate_hz))
    step_samples = int(round(window_step_s * sampling_rate_hz))
    records: list[WindowRecord] = []
    with segments_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["grip"] != include_grip or row["shape"] not in labels:
                continue
            if include_sizes_mm is not None and int(row["size_mm"]) not in include_sizes_mm:
                continue
            if row["segmentation_status"] not in include_status:
                continue
            for window_number, (start, end) in enumerate(
                iter_window_bounds(
                    int(row["stable_start_sample"]),
                    int(row["stable_end_sample"]),
                    window_samples,
                    step_samples,
                ),
                start=1,
            ):
                records.append(
                    WindowRecord(
                        window_id=f'{row["segment_id"]}_w{window_number:02d}_shape_cnn',
                        segment_id=row["segment_id"],
                        file_id=row["file_id"],
                        relative_path=row["relative_path"],
                        participant_id=row["participant_id"],
                        hand=row["hand"],
                        shape=row["shape"],
                        size_mm=int(row["size_mm"]),
                        grip=row["grip"],
                        cycle_index=int(row["cycle_index"]),
                        start_sample=start,
                        end_sample=end,
                    )
                )
    if not records:
        raise ValueError("No CNN windows matched the task filters")
    return records


def participant_loso(records: list[WindowRecord]) -> list[tuple[str, np.ndarray, np.ndarray]]:
    participants = np.asarray([record.participant_id for record in records], dtype=object)
    splits: list[tuple[str, np.ndarray, np.ndarray]] = []
    for participant in sorted(set(participants)):
        test = np.flatnonzero(participants == participant)
        train = np.flatnonzero(participants != participant)
        if set(participants[train]) & set(participants[test]):
            raise AssertionError("Participant leakage in outer LOSO split")
        splits.append((str(participant), train, test))
    return splits


def participant_group_folds(
    records: list[WindowRecord], test_groups: list[list[str]]
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    participants = np.asarray([record.participant_id for record in records], dtype=object)
    available = set(str(value) for value in participants)
    flattened = [participant for group in test_groups for participant in group]
    if len(flattened) != len(set(flattened)):
        raise ValueError("A participant appears in more than one grouped test fold")
    if set(flattened) != available:
        raise ValueError(
            f"Grouped folds must cover every participant exactly once; missing={sorted(available-set(flattened))}, "
            f"unknown={sorted(set(flattened)-available)}"
        )
    splits = []
    for group in test_groups:
        test = np.flatnonzero(np.isin(participants, group))
        train = np.flatnonzero(~np.isin(participants, group))
        if set(participants[train]) & set(participants[test]):
            raise AssertionError("Participant leakage in grouped outer split")
        splits.append(("+".join(group), train, test))
    return splits


def choose_validation_participants(
    records: list[WindowRecord], train_indices: np.ndarray, count: int, seed: int
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    participants = np.asarray([record.participant_id for record in records], dtype=object)
    candidates = np.asarray(sorted(set(participants[train_indices])), dtype=object)
    if count <= 0 or count >= len(candidates):
        raise ValueError("Validation participant count must leave at least one training participant")
    rng = np.random.default_rng(seed)
    selected = tuple(sorted(str(value) for value in rng.choice(candidates, size=count, replace=False)))
    validation_mask = np.isin(participants[train_indices], selected)
    validation = train_indices[validation_mask]
    fit = train_indices[~validation_mask]
    if set(participants[fit]) & set(participants[validation]):
        raise AssertionError("Participant leakage in validation split")
    return fit, validation, selected


def participant_inner_folds(
    records: list[WindowRecord],
    train_indices: np.ndarray,
    fold_count: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray, tuple[str, ...]]]:
    """Build participant-disjoint inner folds that cover each training participant once."""
    participants = np.asarray([record.participant_id for record in records], dtype=object)
    candidates = np.asarray(sorted(set(participants[train_indices])), dtype=object)
    if fold_count < 2 or fold_count > len(candidates):
        raise ValueError("Inner fold count must be between 2 and the number of training participants")
    rng = np.random.default_rng(seed)
    shuffled = candidates.copy()
    rng.shuffle(shuffled)
    validation_groups = np.array_split(shuffled, fold_count)
    folds: list[tuple[np.ndarray, np.ndarray, tuple[str, ...]]] = []
    covered: list[str] = []
    for group in validation_groups:
        selected = tuple(sorted(str(value) for value in group))
        validation_mask = np.isin(participants[train_indices], selected)
        validation = train_indices[validation_mask]
        fit = train_indices[~validation_mask]
        fit_participants = set(str(value) for value in participants[fit])
        validation_participants = set(str(value) for value in participants[validation])
        if fit_participants & validation_participants:
            raise AssertionError("Participant leakage in inner validation fold")
        folds.append((fit, validation, selected))
        covered.extend(selected)
    if sorted(covered) != sorted(str(value) for value in candidates):
        raise AssertionError("Inner folds must validate every outer-training participant exactly once")
    return folds


def materialize_windows(
    project_root: Path,
    records: list[WindowRecord],
    indices: Iterable[int],
    preprocessing_config_path: Path,
    expected_channels: tuple[str, ...],
    apply_notch: bool,
    unnamed_logical_channels: tuple[int, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    _, preprocessing_config = load_preprocessing_config(preprocessing_config_path)
    selected = [int(index) for index in indices]
    if not selected:
        raise ValueError("Cannot materialize an empty window selection")
    grouped: dict[str, list[tuple[int, WindowRecord]]] = defaultdict(list)
    for output_position, record_index in enumerate(selected):
        grouped[records[record_index].file_id].append((output_position, records[record_index]))
    length = records[selected[0]].end_sample - records[selected[0]].start_sample
    x = np.empty((len(selected), len(expected_channels), length), dtype=np.float32)
    for file_rows in grouped.values():
        first = file_rows[0][1]
        samples, metadata = load_recording(project_root / first.relative_path)
        unnamed_mapping_matches = (
            unnamed_logical_channels is not None
            and metadata.channel_names == tuple("" for _ in expected_channels)
            and metadata.logical_channels == unnamed_logical_channels
        )
        if metadata.channel_names != expected_channels and not unnamed_mapping_matches:
            raise ValueError(f"Channel mismatch in {first.relative_path}: {metadata.channel_names}")
        processed = preprocess(samples, preprocessing_config, apply_notch=apply_notch)
        for output_position, record in file_rows:
            window = processed[record.start_sample : record.end_sample]
            if window.shape != (length, len(expected_channels)):
                raise ValueError(f"Invalid window {record.window_id}: {window.shape}")
            x[output_position] = window.T.astype(np.float32, copy=False)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite CNN input detected")
    return x, np.asarray(selected, dtype=np.int64)


def fit_channel_normalization(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if x.ndim != 3:
        raise ValueError(f"Expected [window, channel, time], got {x.shape}")
    mean = x.mean(axis=(0, 2), dtype=np.float64).astype(np.float32)
    std = x.std(axis=(0, 2), dtype=np.float64).astype(np.float32)
    if np.any(std <= 0) or not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("Invalid channel normalization statistics")
    return mean, std


def apply_channel_normalization(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean[None, :, None]) / std[None, :, None]).astype(np.float32, copy=False)


def apply_window_joint_rms_normalization(x: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    if x.ndim != 3:
        raise ValueError(f"Expected [window, channel, time], got {x.shape}")
    rms = np.sqrt(np.mean(np.square(x), axis=(1, 2), keepdims=True, dtype=np.float64))
    if np.any(rms <= epsilon) or not np.isfinite(rms).all():
        raise ValueError("Invalid joint RMS encountered during window normalization")
    return (x / rms.astype(np.float32)).astype(np.float32, copy=False)


def apply_window_channel_rms_normalization(x: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    """Scale every channel in every window to unit RMS."""
    if x.ndim != 3:
        raise ValueError(f"Expected [window, channel, time], got {x.shape}")
    rms = np.sqrt(np.mean(np.square(x), axis=2, keepdims=True, dtype=np.float64))
    if np.any(rms <= epsilon) or not np.isfinite(rms).all():
        raise ValueError("Invalid channel RMS encountered during window normalization")
    return (x / rms.astype(np.float32)).astype(np.float32, copy=False)


def apply_window_channel_robust_normalization(
    x: np.ndarray, epsilon: float = 1e-6
) -> np.ndarray:
    """Median-center and IQR-scale every channel in every window."""
    if x.ndim != 3:
        raise ValueError(f"Expected [window, channel, time], got {x.shape}")
    median = np.median(x, axis=2, keepdims=True)
    q25 = np.quantile(x, 0.25, axis=2, keepdims=True)
    q75 = np.quantile(x, 0.75, axis=2, keepdims=True)
    scale = q75 - q25
    if np.any(scale <= epsilon) or not np.isfinite(median).all() or not np.isfinite(scale).all():
        raise ValueError("Invalid channel IQR encountered during window normalization")
    return ((x - median) / scale).astype(np.float32, copy=False)
