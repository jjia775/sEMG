from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .batch_qc import load_config as load_preprocessing_config
from .io import load_recording
from .preprocessing import preprocess
from .segmentation import SegmentationConfig, segment_recording


def load_segmentation_config(path: Path, sampling_rate_hz: float) -> tuple[dict[str, Any], SegmentationConfig]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    protocol = raw["protocol"]
    envelope = raw["envelope"]
    boundary = raw["boundary_detection"]
    stable = raw["stable_region"]
    quality = raw["quality_thresholds"]
    return raw, SegmentationConfig(
        sampling_rate_hz=sampling_rate_hz,
        cycle_count=int(protocol["cycle_count"]),
        cycle_duration_s=float(protocol["cycle_duration_s"]),
        nominal_rest_duration_s=float(protocol["nominal_rest_duration_s"]),
        nominal_hold_duration_s=float(protocol["nominal_hold_duration_s"]),
        rms_window_s=float(envelope["rms_window_s"]),
        smoothing_window_s=float(envelope["smoothing_window_s"]),
        onset_search_before_s=float(boundary["onset_search_before_s"]),
        onset_search_after_s=float(boundary["onset_search_after_s"]),
        offset_search_before_s=float(boundary["offset_search_before_s"]),
        offset_search_after_s=float(boundary["offset_search_after_s"]),
        activation_threshold_fraction=float(boundary["activation_threshold_fraction"]),
        minimum_sustain_s=float(boundary["minimum_sustain_s"]),
        minimum_channel_hold_rest_ratio=float(boundary["minimum_channel_hold_rest_ratio"]),
        margin_after_onset_s=float(stable["margin_after_onset_s"]),
        margin_before_offset_s=float(stable["margin_before_offset_s"]),
        minimum_median_hold_rest_ratio=float(quality["minimum_median_hold_rest_ratio"]),
        minimum_active_channels=int(quality["minimum_active_channels"]),
        maximum_boundary_deviation_s=float(quality["maximum_boundary_deviation_s"]),
        minimum_stable_duration_s=float(quality["minimum_stable_duration_s"]),
        maximum_stable_duration_s=float(quality["maximum_stable_duration_s"]),
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_segmentation(
    project_root: Path,
    manifest_path: Path,
    preprocessing_config_path: Path,
    segmentation_config_path: Path,
    output_dir: Path,
    limit: int | None,
) -> None:
    _, preprocessing_config = load_preprocessing_config(preprocessing_config_path)
    _, segmentation_config = load_segmentation_config(
        segmentation_config_path, preprocessing_config.sampling_rate_hz
    )
    with manifest_path.open(encoding="utf-8-sig", newline="") as handle:
        manifest_rows = [row for row in csv.DictReader(handle) if row["include_main"].lower() == "true"]
    if limit is not None:
        manifest_rows = manifest_rows[:limit]

    segment_rows: list[dict[str, Any]] = []
    file_rows: list[dict[str, Any]] = []
    for file_number, manifest_row in enumerate(manifest_rows, start=1):
        path = project_root / manifest_row["relative_path"]
        file_segments: list[dict[str, Any]] = []
        file_error = ""
        try:
            samples, _ = load_recording(path)
            processed = preprocess(samples, preprocessing_config, apply_notch=True)
            detected = segment_recording(processed, segmentation_config)
            for segment in detected:
                flattened = dict(segment)
                ratios = flattened.pop("channel_hold_rest_ratios")
                for channel, ratio in zip(("EDC", "FCR", "FDS", "FCU"), ratios, strict=True):
                    flattened[f"hold_rest_envelope_ratio_{channel}"] = ratio
                flattened.update(
                    {
                        "segment_id": f'{manifest_row["file_id"]}_c{int(segment["cycle_index"]):02d}',
                        "file_id": manifest_row["file_id"],
                        "relative_path": manifest_row["relative_path"],
                        "participant_id": manifest_row["participant_corrected"],
                        "hand": manifest_row["hand_corrected"],
                        "gender": manifest_row["gender"],
                        "shape": manifest_row["shape_corrected"],
                        "size_mm": manifest_row["size_mm"],
                        "grip": manifest_row["grip"],
                        "condition_key": manifest_row["condition_key"],
                    }
                )
                file_segments.append(flattened)
                segment_rows.append(flattened)
        except Exception as exc:
            file_error = f"{type(exc).__name__}:{exc}"

        statuses = Counter(row["segmentation_status"] for row in file_segments)
        file_flags = sorted(
            {
                flag
                for row in file_segments
                for flag in str(row["segmentation_flags"]).split(";")
                if flag
            }
        )
        if file_error:
            file_status = "exclude"
            file_flags.append(file_error)
        elif len(file_segments) != segmentation_config.cycle_count:
            file_status = "exclude"
            file_flags.append(f"unexpected_segment_count:{len(file_segments)}")
        elif statuses.get("warning", 0):
            file_status = "warning"
        else:
            file_status = "pass"
        file_rows.append(
            {
                "file_id": manifest_row["file_id"],
                "relative_path": manifest_row["relative_path"],
                "participant_id": manifest_row["participant_corrected"],
                "hand": manifest_row["hand_corrected"],
                "condition_key": manifest_row["condition_key"],
                "segment_count": len(file_segments),
                "pass_segment_count": statuses.get("pass", 0),
                "warning_segment_count": statuses.get("warning", 0),
                "segmentation_status": file_status,
                "segmentation_flags": ";".join(file_flags),
            }
        )
        if file_number % 100 == 0:
            print(f"processed {file_number}/{len(manifest_rows)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    segment_path = output_dir / "segments.csv"
    file_path = output_dir / "file_segmentation_qc.csv"
    _write_csv(segment_path, segment_rows)
    _write_csv(file_path, file_rows)

    valid_durations = np.array(
        [float(row["stable_duration_s"]) for row in segment_rows if float(row["stable_duration_s"]) > 0]
    )
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest_path),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "preprocessing_config": str(preprocessing_config_path),
        "preprocessing_config_sha256": hashlib.sha256(preprocessing_config_path.read_bytes()).hexdigest(),
        "segmentation_config": str(segmentation_config_path),
        "segmentation_config_sha256": hashlib.sha256(segmentation_config_path.read_bytes()).hexdigest(),
        "processed_files": len(file_rows),
        "generated_segments": len(segment_rows),
        "file_status_counts": dict(Counter(row["segmentation_status"] for row in file_rows)),
        "segment_status_counts": dict(Counter(row["segmentation_status"] for row in segment_rows)),
        "onset_source_counts": dict(Counter(row["onset_source"] for row in segment_rows)),
        "offset_source_counts": dict(Counter(row["offset_source"] for row in segment_rows)),
        "segment_flag_counts": dict(
            Counter(
                flag
                for row in segment_rows
                for flag in str(row["segmentation_flags"]).split(";")
                if flag
            )
        ),
        "stable_duration_s": {
            "median": float(np.median(valid_durations)) if len(valid_durations) else None,
            "p01": float(np.percentile(valid_durations, 1)) if len(valid_durations) else None,
            "p99": float(np.percentile(valid_durations, 99)) if len(valid_durations) else None,
            "minimum": float(np.min(valid_durations)) if len(valid_durations) else None,
            "maximum": float(np.max(valid_durations)) if len(valid_durations) else None,
        },
        "segments_sha256": hashlib.sha256(segment_path.read_bytes()).hexdigest(),
        "file_qc_sha256": hashlib.sha256(file_path.read_bytes()).hexdigest(),
    }
    (output_dir / "segmentation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect protocol-anchored sEMG hold segments.")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/data_audit/manifest_frozen.csv"))
    parser.add_argument("--preprocessing-config", type=Path, default=Path("configs/preprocessing.json"))
    parser.add_argument("--segmentation-config", type=Path, default=Path("configs/segmentation.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/segmentation"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    run_segmentation(
        args.project_root,
        args.manifest,
        args.preprocessing_config,
        args.segmentation_config,
        args.output_dir,
        args.limit,
    )


if __name__ == "__main__":
    main()
