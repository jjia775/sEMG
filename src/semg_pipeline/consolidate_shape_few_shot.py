from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .run_shape_cnn import _metrics


def main() -> None:
    sources = [
        Path("artifacts/modeling/shape_cnn_few_shot_prototype_dev3"),
        Path("artifacts/modeling/shape_cnn_few_shot_prototype_confirm_p04_p06"),
        Path("artifacts/modeling/shape_cnn_few_shot_prototype_remaining_p07_p15"),
    ]
    output = Path("artifacts/modeling/shape_cnn_few_shot_calibration_loso")
    output.mkdir(parents=True, exist_ok=True)
    fold_rows = []
    prediction_rows = []
    for source in sources:
        with (source / "fold_metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
            fold_rows.extend(csv.DictReader(handle))
        with (source / "file_predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
            prediction_rows.extend(csv.DictReader(handle))
    if len({row["participant"] for row in fold_rows}) != 15:
        raise ValueError("Expected 15 unique participants")
    with (output / "fold_metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fold_rows[0]))
        writer.writeheader()
        writer.writerows(sorted(fold_rows, key=lambda row: (int(row["shots_per_shape"]), row["participant"])))
    with (output / "file_predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(prediction_rows[0]))
        writer.writeheader()
        writer.writerows(sorted(prediction_rows, key=lambda row: (int(row["shots_per_shape"]), row["mode"], row["participant"], row["group_id"])))

    summary = {"evaluation": "strict_loso_few_shot_calibration", "outer_folds": 15, "shots": {}}
    for shots in (1, 2, 3):
        shot_folds = [row for row in fold_rows if int(row["shots_per_shape"]) == shots]
        shot_summary = {
            "calibration_files_per_participant": shots * 3,
            "mean_evaluation_files_per_participant": float(np.mean([float(row["evaluation_files"]) for row in shot_folds])),
            "participant_mean": {},
            "pooled": {},
        }
        for mode, prefix in (("zero_shot", "zero"), ("calibrated", "calibrated"), ("prototype", "prototype")):
            shot_summary["participant_mean"][mode] = {
                "accuracy": float(np.mean([float(row[f"{prefix}_accuracy"]) for row in shot_folds])),
                "macro_f1": float(np.mean([float(row[f"{prefix}_macro_f1"]) for row in shot_folds])),
                "balanced_accuracy": float(np.mean([float(row[f"{prefix}_balanced_accuracy"]) for row in shot_folds])),
            }
            selected = [
                row for row in prediction_rows
                if int(row["shots_per_shape"]) == shots and row["mode"] == mode
            ]
            truth = np.asarray([int(row["y_true"]) for row in selected])
            predicted = np.asarray([int(row["y_pred"]) for row in selected])
            shot_summary["pooled"][mode] = _metrics(truth, predicted, 3)
        summary["shots"][str(shots)] = shot_summary
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
