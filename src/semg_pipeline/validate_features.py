from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


METADATA_FIELDS = {
    "window_id", "window_config", "segment_id", "file_id", "relative_path", "participant_id",
    "hand", "gender", "shape", "size_mm", "grip", "condition_key", "cycle_index",
    "segmentation_status", "segmentation_flags", "window_start_sample", "window_end_sample",
    "window_start_s", "window_end_s",
}


def validate(feature_path: Path, segments_path: Path, output_path: Path) -> None:
    segment_bounds: dict[str, tuple[int, int]] = {}
    with segments_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            segment_bounds[row["segment_id"]] = (
                int(row["stable_start_sample"]), int(row["stable_end_sample"])
            )

    row_count = 0
    window_ids: set[str] = set()
    files: set[str] = set()
    segments: set[str] = set()
    participants: set[str] = set()
    status_counts: Counter[str] = Counter()
    issues: Counter[str] = Counter()
    feature_fields: list[str] = []
    with feature_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        feature_fields = [field for field in reader.fieldnames or [] if field not in METADATA_FIELDS]
        for row in reader:
            row_count += 1
            window_id = row["window_id"]
            if window_id in window_ids:
                issues["duplicate_window_id"] += 1
            window_ids.add(window_id)
            files.add(row["file_id"])
            segments.add(row["segment_id"])
            participants.add(row["participant_id"])
            status_counts[row["segmentation_status"]] += 1

            start = int(row["window_start_sample"])
            end = int(row["window_end_sample"])
            if end - start != 600:
                issues["unexpected_window_length"] += 1
            bounds = segment_bounds.get(row["segment_id"])
            if bounds is None:
                issues["missing_segment_reference"] += 1
            elif start < bounds[0] or end > bounds[1]:
                issues["window_outside_segment"] += 1
            for field in feature_fields:
                try:
                    value = float(row[field])
                except ValueError:
                    issues["non_numeric_feature"] += 1
                    continue
                if not math.isfinite(value):
                    issues["non_finite_feature"] += 1

    expected_participants = {f"P{index:02d}" for index in range(1, 16)}
    if participants != expected_participants:
        issues["participant_coverage_mismatch"] += 1
    result = {
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_file": str(feature_path),
        "feature_file_sha256": hashlib.sha256(feature_path.read_bytes()).hexdigest(),
        "segments_file": str(segments_path),
        "segments_file_sha256": hashlib.sha256(segments_path.read_bytes()).hexdigest(),
        "row_count": row_count,
        "unique_window_ids": len(window_ids),
        "file_count": len(files),
        "segment_count": len(segments),
        "participant_count": len(participants),
        "participants": sorted(participants),
        "feature_count": len(feature_fields),
        "status_counts": dict(status_counts),
        "issue_counts": dict(issues),
        "validation_status": "pass" if not issues else "fail",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a generated sEMG feature table.")
    parser.add_argument("--features", type=Path, default=Path("artifacts/features/features_500ms_50pct_overlap.csv"))
    parser.add_argument("--segments", type=Path, default=Path("artifacts/segmentation/segments.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/features/validation_500ms_50pct_overlap.json"))
    args = parser.parse_args()
    validate(args.features, args.segments, args.output)


if __name__ == "__main__":
    main()
