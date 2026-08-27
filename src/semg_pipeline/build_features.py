from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .batch_qc import load_config as load_preprocessing_config
from .features import extract_window_features, iter_window_bounds
from .io import load_recording
from .preprocessing import preprocess


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_segments(path: Path) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            grouped[row["file_id"]].append(row)
    return grouped


def run_feature_build(
    project_root: Path,
    segments_path: Path,
    preprocessing_config_path: Path,
    feature_config_path: Path,
    output_dir: Path,
    window_name: str,
    limit_files: int | None,
) -> None:
    _, preprocessing_config = load_preprocessing_config(preprocessing_config_path)
    feature_config = _load_json(feature_config_path)
    candidates = [feature_config["main_window"], *feature_config["sensitivity_windows"]]
    window_config = next((item for item in candidates if item["name"] == window_name), None)
    if window_config is None:
        raise ValueError(f"Unknown window configuration {window_name!r}")
    channel_names = tuple(feature_config["channels"])
    frequency_bands = tuple(tuple(float(value) for value in band) for band in feature_config["frequency_bands_hz"])
    grouped_segments = _load_segments(segments_path)
    file_groups = list(grouped_segments.items())
    if limit_files is not None:
        file_groups = file_groups[:limit_files]

    fs = preprocessing_config.sampling_rate_hz
    window_samples = int(round(float(window_config["length_s"]) * fs))
    step_samples = int(round(float(window_config["step_s"]) * fs))
    rows: list[dict[str, Any]] = []
    feature_names: set[str] = set()
    for file_number, (file_id, segments) in enumerate(file_groups, start=1):
        samples, _ = load_recording(project_root / segments[0]["relative_path"])
        processed = preprocess(samples, preprocessing_config, apply_notch=True)
        for segment in sorted(segments, key=lambda row: int(row["cycle_index"])):
            start_sample = int(segment["stable_start_sample"])
            end_sample = int(segment["stable_end_sample"])
            for window_index, (window_start, window_end) in enumerate(
                iter_window_bounds(start_sample, end_sample, window_samples, step_samples), start=1
            ):
                features = extract_window_features(
                    processed[window_start:window_end],
                    sampling_rate_hz=fs,
                    channel_names=channel_names,
                    frequency_bands_hz=frequency_bands,
                    event_threshold_fraction=float(feature_config["event_threshold_fraction_of_window_sd"]),
                )
                feature_names.update(features)
                metadata = {
                    "window_id": f'{segment["segment_id"]}_w{window_index:02d}_{window_name}',
                    "window_config": window_name,
                    "segment_id": segment["segment_id"],
                    "file_id": file_id,
                    "relative_path": segment["relative_path"],
                    "participant_id": segment["participant_id"],
                    "hand": segment["hand"],
                    "gender": segment["gender"],
                    "shape": segment["shape"],
                    "size_mm": int(segment["size_mm"]),
                    "grip": segment["grip"],
                    "condition_key": segment["condition_key"],
                    "cycle_index": int(segment["cycle_index"]),
                    "segmentation_status": segment["segmentation_status"],
                    "segmentation_flags": segment["segmentation_flags"],
                    "window_start_sample": window_start,
                    "window_end_sample": window_end,
                    "window_start_s": window_start / fs,
                    "window_end_s": window_end / fs,
                }
                rows.append({**metadata, **features})
        if file_number % 100 == 0:
            print(f"processed {file_number}/{len(file_groups)} files; windows={len(rows)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"features_{window_name}.csv"
    metadata_fields = [
        "window_id", "window_config", "segment_id", "file_id", "relative_path", "participant_id",
        "hand", "gender", "shape", "size_mm", "grip", "condition_key", "cycle_index",
        "segmentation_status", "segmentation_flags", "window_start_sample", "window_end_sample",
        "window_start_s", "window_end_s",
    ]
    ordered_features = sorted(feature_names)
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*metadata_fields, *ordered_features])
        writer.writeheader()
        writer.writerows(rows)

    windows_per_segment = Counter(row["segment_id"] for row in rows)
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "segments": str(segments_path),
        "segments_sha256": hashlib.sha256(segments_path.read_bytes()).hexdigest(),
        "preprocessing_config": str(preprocessing_config_path),
        "preprocessing_config_sha256": hashlib.sha256(preprocessing_config_path.read_bytes()).hexdigest(),
        "feature_config": str(feature_config_path),
        "feature_config_sha256": hashlib.sha256(feature_config_path.read_bytes()).hexdigest(),
        "window_config": window_config,
        "processed_files": len(file_groups),
        "processed_segments": len(windows_per_segment),
        "generated_windows": len(rows),
        "feature_count": len(ordered_features),
        "window_segmentation_status_counts": dict(Counter(row["segmentation_status"] for row in rows)),
        "windows_per_segment": {
            "minimum": min(windows_per_segment.values()) if windows_per_segment else None,
            "median": float(np.median(list(windows_per_segment.values()))) if windows_per_segment else None,
            "maximum": max(windows_per_segment.values()) if windows_per_segment else None,
        },
        "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
        "feature_names": ordered_features,
    }
    summary_path = output_dir / f"features_{window_name}_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "feature_names"}, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build window-level sEMG feature tables.")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--segments", type=Path, default=Path("artifacts/segmentation/segments.csv"))
    parser.add_argument("--preprocessing-config", type=Path, default=Path("configs/preprocessing.json"))
    parser.add_argument("--feature-config", type=Path, default=Path("configs/features.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/features"))
    parser.add_argument("--window-name", default="500ms_50pct_overlap")
    parser.add_argument("--limit-files", type=int)
    args = parser.parse_args()
    run_feature_build(
        args.project_root,
        args.segments,
        args.preprocessing_config,
        args.feature_config,
        args.output_dir,
        args.window_name,
        args.limit_files,
    )


if __name__ == "__main__":
    main()
