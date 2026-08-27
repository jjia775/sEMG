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

from .io import load_recording, validate_recording_metadata
from .preprocessing import PreprocessingConfig
from .quality_control import compute_quality_metrics


def flatten_metric(row: dict[str, Any], name: str, values: list[float], channels: tuple[str, ...]) -> None:
    for channel, value in zip(channels, values, strict=True):
        row[f"{name}_{channel}"] = value


def load_config(path: Path) -> tuple[dict[str, Any], PreprocessingConfig]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    config = PreprocessingConfig(
        sampling_rate_hz=float(raw["sampling_rate_hz"]),
        bandpass_low_hz=float(raw["bandpass"]["low_hz"]),
        bandpass_high_hz=float(raw["bandpass"]["high_hz"]),
        bandpass_order=int(raw["bandpass"]["order"]),
        notch_harmonics_hz=tuple(float(value) for value in raw["notch"]["harmonics"]),
        notch_bandwidth_hz=float(raw["notch"]["bandwidth_hz"]),
    )
    return raw, config


def run_qc(
    project_root: Path,
    manifest_path: Path,
    config_path: Path,
    output_dir: Path,
    limit: int | None,
) -> None:
    raw_config, config = load_config(config_path)
    channels = tuple(raw_config["expected_channels"])
    thresholds = raw_config["quality_thresholds"]
    with manifest_path.open(encoding="utf-8-sig", newline="") as handle:
        manifest_rows = [row for row in csv.DictReader(handle) if row["include_main"].lower() == "true"]
    if limit is not None:
        manifest_rows = manifest_rows[:limit]

    qc_rows: list[dict[str, Any]] = []
    for index, manifest_row in enumerate(manifest_rows, start=1):
        path = project_root / manifest_row["relative_path"]
        output: dict[str, Any] = {
            "file_id": manifest_row["file_id"],
            "relative_path": manifest_row["relative_path"],
            "participant_id": manifest_row["participant_corrected"],
            "hand": manifest_row["hand_corrected"],
            "condition_key": manifest_row["condition_key"],
            "qc_status": "pass",
            "qc_flags": "",
        }
        try:
            samples, metadata = load_recording(path)
            metadata_issues = validate_recording_metadata(
                metadata,
                expected_channels=channels,
                expected_sampling_rate=config.sampling_rate_hz,
                expected_unit=raw_config["expected_unit"],
            )
            metrics = compute_quality_metrics(
                samples,
                config,
                device_min=metadata.device_min,
                device_max=metadata.device_max,
                near_limit_fraction=float(thresholds["near_limit_fraction"]),
            )
            for name, value in metrics.items():
                if isinstance(value, list):
                    flatten_metric(output, name, value, channels)
                else:
                    output[name] = value
            flags = list(metadata_issues)
            max_clipping = max(output[f"near_device_limit_fraction_{channel}"] for channel in channels)
            max_line_noise = max(output[f"filtered_harmonic_ratio_{channel}"] for channel in channels)
            median_activity_ratio = float(
                np.median([output[f"nominal_hold_rest_rms_ratio_{channel}"] for channel in channels])
            )
            if max_clipping > float(thresholds["max_clipped_fraction"]):
                flags.append(f"near_device_limit:{max_clipping:.6f}")
            if max_line_noise > float(thresholds["max_filtered_line_noise_ratio"]):
                flags.append(f"residual_line_noise:{max_line_noise:.6f}")
            if np.isfinite(median_activity_ratio) and median_activity_ratio < float(
                thresholds["min_median_hold_rest_rms_ratio"]
            ):
                flags.append(f"weak_nominal_hold_rest_separation:{median_activity_ratio:.6f}")
            if flags:
                output["qc_status"] = "warning"
                output["qc_flags"] = ";".join(flags)
        except Exception as exc:  # keep the batch auditable even if one file fails
            output["qc_status"] = "exclude"
            output["qc_flags"] = f"{type(exc).__name__}:{exc}"
        qc_rows.append(output)
        if index % 100 == 0:
            print(f"processed {index}/{len(manifest_rows)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = output_dir / "file_qc.csv"
    fieldnames = sorted({key for row in qc_rows for key in row})
    with output_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(qc_rows)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest_path),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "config": str(config_path),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "processed_files": len(qc_rows),
        "status_counts": dict(Counter(row["qc_status"] for row in qc_rows)),
        "output_sha256": hashlib.sha256(output_csv.read_bytes()).hexdigest(),
    }
    (output_dir / "qc_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run file-level signal QC on the frozen main-analysis manifest.")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/data_audit/manifest_frozen.csv"))
    parser.add_argument("--config", type=Path, default=Path("configs/preprocessing.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/signal_qc"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    run_qc(args.project_root, args.manifest, args.config, args.output_dir, args.limit)


if __name__ == "__main__":
    main()
