from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score

from .cnn_data import WindowRecord, choose_validation_participants, participant_group_folds
from .run_shape_classic_baselines import aggregate, build, load_data, probabilities


def _metrics(truth: np.ndarray, predicted: np.ndarray) -> dict[str, object]:
    distance = np.abs(predicted - truth)
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, labels=[0, 1, 2], average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "mean_absolute_group_error": float(distance.mean()),
        "opposite_group_error": float(np.mean(distance == 2)),
        "recall": recall_score(truth, predicted, labels=[0, 1, 2], average=None, zero_division=0).tolist(),
        "confusion": confusion_matrix(truth, predicted, labels=[0, 1, 2]).tolist(),
    }


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Classic small/medium/large size classification on fixed folds")
    parser.add_argument("--features", type=Path, default=Path("artifacts/features/features_500ms_50pct_overlap.csv"))
    parser.add_argument("--split-config", type=Path, default=Path("configs/shape_grouped_12_train_3_test.json"))
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/modeling/size_three_level_classic_grouped_12_3"))
    parser.add_argument("--fold-limit", type=int)
    args = parser.parse_args()

    split_config = json.loads(args.split_config.read_text(encoding="utf-8"))
    seed = int(split_config["random_seed"])
    test_groups = [fold["test_participants"] for fold in split_config["folds"]]
    x, _, participants, files, segments, metadata = load_data(args.features)
    fine_size = np.asarray([(int(row["size_mm"]) - 30) // 10 for row in metadata], dtype=np.int64)
    labels = fine_size // 2
    records = [
        WindowRecord(
            str(index), str(segments[index]), str(files[index]), "", str(participants[index]),
            str(metadata[index]["hand"]), str(metadata[index]["shape"]), int(metadata[index]["size_mm"]),
            "SPH", int(metadata[index]["cycle_index"]), 0, 1,
        )
        for index in range(len(labels))
    ]
    grids = {
        "lda": [0],
        "logistic_regression": [0.1, 1.0, 10.0],
        "linear_svm": [0.1, 1.0],
        "extra_trees": [1, 2, 5],
        "hist_gradient_boosting": [15, 31, 63],
    }
    splits = participant_group_folds(records, test_groups)
    if args.fold_limit is not None:
        splits = splits[:args.fold_limit]
    args.output_root.mkdir(parents=True, exist_ok=True)
    fold_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []

    for fold_number, (test_group, outer_train, test_idx) in enumerate(splits, 1):
        fit_idx, validation_idx, validation_participants = choose_validation_participants(
            records, outer_train, 3, seed + fold_number
        )
        for model_name, candidates in grids.items():
            scores: list[tuple[float, float, int, object]] = []
            for position, candidate in enumerate(candidates):
                model = build(model_name, candidate, seed + fold_number)
                model.fit(x[fit_idx], labels[fit_idx])
                truth, predicted, _ = aggregate(
                    files[validation_idx], labels[validation_idx], probabilities(model, x[validation_idx])
                )
                result = _metrics(truth, predicted)
                scores.append((-float(result["macro_f1"]), -float(result["accuracy"]), position, candidate))
            selected_parameter = min(scores)[3]
            model = build(model_name, selected_parameter, seed + fold_number)
            model.fit(x[outer_train], labels[outer_train])
            truth, predicted, rows = aggregate(
                files[test_idx], labels[test_idx], probabilities(model, x[test_idx])
            )
            result = _metrics(truth, predicted)
            fold_rows.append({
                "fold": fold_number, "test_group": test_group, "model": model_name,
                "selected_parameter": selected_parameter,
                "validation_participants": ",".join(validation_participants),
                **{key: value for key, value in result.items() if key not in {"recall", "confusion"}},
            })
            file_to_record = {records[index].file_id: records[index] for index in test_idx}
            for file_id, target, estimate, probability in rows:
                record = file_to_record[file_id]
                prediction_rows.append({
                    "fold": fold_number, "test_group": test_group, "model": model_name,
                    "participant": record.participant_id, "shape": record.shape, "file_id": file_id,
                    "size_true_mm": record.size_mm, "y_true": target, "y_pred": estimate,
                    "label_true": ("small", "medium", "large")[target],
                    "label_predicted": ("small", "medium", "large")[estimate],
                    "probabilities": json.dumps(probability.tolist(), separators=(",", ":")),
                })
            print(
                f"fold {fold_number}/{len(splits)} {test_group} {model_name}: "
                f"acc={result['accuracy']:.4f} macro={result['macro_f1']:.4f}", flush=True,
            )
        _write_rows(args.output_root / "fold_metrics.csv", fold_rows)
        _write_rows(args.output_root / "file_predictions.csv", prediction_rows)

    summary: dict[str, object] = {
        "protocol": split_config["protocol"], "folds": len(splits), "file_count": len(set(files)),
        "label_mapping": {"small": [30, 40], "medium": [50, 60], "large": [70, 80]},
        "models": {},
    }
    for model_name in grids:
        selected = [row for row in prediction_rows if row["model"] == model_name]
        result = _metrics(
            np.asarray([int(row["y_true"]) for row in selected]),
            np.asarray([int(row["y_pred"]) for row in selected]),
        )
        summary["models"][model_name] = result
    (args.output_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
