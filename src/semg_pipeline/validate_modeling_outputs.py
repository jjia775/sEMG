from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def validate(output_dir: Path) -> dict[str, object]:
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    models = set(summary["models"])
    outer = _read_csv(output_dir / "outer_folds.csv")
    inner = _read_csv(output_dir / "inner_cv_results.csv")
    cycles = _read_csv(output_dir / "cycle_predictions.csv")
    files = _read_csv(output_dir / "file_predictions.csv")
    participant_metrics = _read_csv(output_dir / "participant_metrics.csv")
    issues: Counter[str] = Counter()

    test_participants = [row["test_participant"] for row in outer]
    if len(outer) != summary["outer_fold_count"] or len(set(test_participants)) != len(outer):
        issues["outer_fold_coverage"] += 1
    for row in outer:
        if row["test_participant"] in set(row["train_participants"].split(",")):
            issues["outer_participant_leakage"] += 1
    for row in inner:
        train = set(row["train_participants"].split(","))
        validation = set(row["validation_participants"].split(","))
        if train & validation:
            issues["inner_participant_overlap"] += 1
        if row["test_participant"] in train | validation:
            issues["outer_test_in_inner_cv"] += 1

    def validate_prediction_rows(rows: list[dict[str, str]], level: str) -> tuple[int, int]:
        keys: set[tuple[str, str]] = set()
        groups: set[str] = set()
        for row in rows:
            key = (row["model"], row["group_id"])
            if key in keys:
                issues[f"duplicate_{level}_prediction"] += 1
            keys.add(key)
            groups.add(row["group_id"])
            score = float(row["positive_score"])
            if not math.isfinite(score) or score < 0.0 or score > 1.0:
                issues[f"invalid_{level}_score"] += 1
            if int(row["y_pred"]) != int(score >= 0.5):
                issues[f"inconsistent_{level}_decision"] += 1
        expected_rows = len(groups) * len(models)
        if len(rows) != expected_rows:
            issues[f"incomplete_{level}_model_coverage"] += 1
        return len(rows), len(groups)

    cycle_row_count, cycle_count = validate_prediction_rows(cycles, "cycle")
    file_row_count, file_count = validate_prediction_rows(files, "file")
    if file_count != summary["file_count"]:
        issues["file_count_mismatch"] += 1

    window_keys: set[tuple[str, str]] = set()
    window_ids: set[str] = set()
    window_rows = 0
    with gzip.open(output_dir / "window_predictions.csv.gz", "rt", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            window_rows += 1
            key = (row["model"], row["window_id"])
            if key in window_keys:
                issues["duplicate_window_prediction"] += 1
            window_keys.add(key)
            window_ids.add(row["window_id"])
            score = float(row["positive_score"])
            if not math.isfinite(score) or score < 0.0 or score > 1.0:
                issues["invalid_window_score"] += 1
    if len(window_ids) != summary["window_count"]:
        issues["window_count_mismatch"] += 1
    if window_rows != len(window_ids) * len(models):
        issues["incomplete_window_model_coverage"] += 1

    expected_participant_rows = len(test_participants) * len(models) * 3
    if len(participant_metrics) != expected_participant_rows:
        issues["participant_metric_coverage"] += 1

    result: dict[str, object] = {
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "validation_status": "pass" if not issues else "fail",
        "issue_counts": dict(issues),
        "outer_fold_count": len(outer),
        "unique_test_participants": len(set(test_participants)),
        "inner_cv_row_count": len(inner),
        "model_count": len(models),
        "window_prediction_rows": window_rows,
        "unique_windows": len(window_ids),
        "cycle_prediction_rows": cycle_row_count,
        "unique_cycles": cycle_count,
        "file_prediction_rows": file_row_count,
        "unique_files": file_count,
        "participant_metric_rows": len(participant_metrics),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate nested-CV modeling outputs and leakage guards.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/modeling/grip_baselines"))
    args = parser.parse_args()
    result = validate(args.output_dir)
    output = args.output_dir / "validation.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
