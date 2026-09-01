from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score

from .cnn_data import WindowRecord, choose_validation_participants, participant_group_folds
from .run_shape_classic_baselines import LABELS, aggregate, build, load_data, metrics, probabilities


def main() -> None:
    parser = argparse.ArgumentParser(description="Classic shape baselines on fixed 12-train/3-test participant folds")
    parser.add_argument("--split-config", type=Path, default=Path("configs/shape_grouped_12_train_3_test.json"))
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/modeling/shape_classic_grouped_12_3"))
    args = parser.parse_args()
    split_config = json.loads(args.split_config.read_text(encoding="utf-8"))
    seed = int(split_config["random_seed"])
    test_groups = [fold["test_participants"] for fold in split_config["folds"]]
    x, y, participants, files, segments, metadata = load_data(
        Path("artifacts/features/features_500ms_50pct_overlap.csv")
    )
    records = [
        WindowRecord(
            str(index), segments[index], files[index], "", participants[index], metadata[index]["hand"],
            metadata[index]["shape"], int(metadata[index]["size_mm"]), "SPH", int(metadata[index]["cycle_index"]), 0, 1,
        )
        for index in range(len(y))
    ]
    splits = participant_group_folds(records, test_groups)
    grids = {
        "lda": [0],
        "logistic_regression": [0.1, 1.0, 10.0],
        "linear_svm": [0.1, 1.0],
        "extra_trees": [1, 2, 5],
        "hist_gradient_boosting": [15, 31, 63],
    }
    file_participant = {str(file_id): str(participant) for file_id, participant in zip(files, participants, strict=True)}
    args.output_root.mkdir(parents=True, exist_ok=True)
    fold_rows = []
    prediction_rows = []
    for fold_number, (test_group, outer_train, test) in enumerate(splits, 1):
        fit, validation, validation_participants = choose_validation_participants(
            records, outer_train, 3, seed + fold_number
        )
        for name, candidates in grids.items():
            scored = []
            for candidate in candidates:
                model = build(name, candidate, seed + fold_number)
                model.fit(x[fit], y[fit])
                validation_truth, validation_predicted, _ = aggregate(
                    files[validation], y[validation], probabilities(model, x[validation])
                )
                scored.append((metrics(validation_truth, validation_predicted)["macro_f1"], candidate))
            _, best = max(scored, key=lambda value: (value[0], -float(value[1]) if value[1] else 0))
            model = build(name, best, seed + fold_number)
            model.fit(x[outer_train], y[outer_train])
            probability = probabilities(model, x[test])
            truth, predicted, rows = aggregate(files[test], y[test], probability)
            result = metrics(truth, predicted)
            result["accuracy"] = float(accuracy_score(truth, predicted))
            fold_rows.append(
                {
                    "fold": fold_number,
                    "test_group": test_group,
                    "model": name,
                    "selected_parameter": best,
                    "accuracy": result["accuracy"],
                    "macro_f1": result["macro_f1"],
                    "balanced_accuracy": result["balanced_accuracy"],
                    "recall": json.dumps(result["recall"]),
                    "confusion": json.dumps(result["confusion"]),
                    "validation_participants": ",".join(validation_participants),
                }
            )
            for file_id, target, prediction, values in rows:
                prediction_rows.append(
                    {
                        "fold": fold_number,
                        "test_group": test_group,
                        "participant": file_participant[file_id],
                        "model": name,
                        "file_id": file_id,
                        "y_true": target,
                        "y_pred": prediction,
                        "probabilities": json.dumps(values.tolist(), separators=(",", ":")),
                    }
                )
            print(
                f"fold {fold_number}/5 {test_group} {name}: accuracy={result['accuracy']:.4f} "
                f"macro={result['macro_f1']:.4f} bacc={result['balanced_accuracy']:.4f}"
            )
    for filename, rows in (("fold_metrics.csv", fold_rows), ("file_predictions.csv", prediction_rows)):
        with (args.output_root / filename).open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = {"protocol": split_config["protocol"], "folds": len(splits), "file_count": len(set(files)), "models": {}}
    for name in grids:
        selected_folds = [row for row in fold_rows if row["model"] == name]
        selected_predictions = [row for row in prediction_rows if row["model"] == name]
        truth = np.asarray([int(row["y_true"]) for row in selected_predictions])
        predicted = np.asarray([int(row["y_pred"]) for row in selected_predictions])
        pooled = metrics(truth, predicted)
        pooled["accuracy"] = float(accuracy_score(truth, predicted))
        summary["models"][name] = {
            "fold_mean_accuracy": float(np.mean([row["accuracy"] for row in selected_folds])),
            "fold_mean_macro_f1": float(np.mean([row["macro_f1"] for row in selected_folds])),
            "fold_mean_balanced_accuracy": float(np.mean([row["balanced_accuracy"] for row in selected_folds])),
            "pooled": pooled,
        }
    (args.output_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
