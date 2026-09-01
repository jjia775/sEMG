from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score


def load(path: Path, model: str | None = None) -> dict[str, dict[str, object]]:
    output = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if model is not None and (row.get("model") or row.get("variant")) != model:
                continue
            key = row.get("file_id") or row.get("group_id")
            output[key] = {
                "truth": int(row["y_true"]),
                "probability": np.asarray(json.loads(row["probabilities"]), dtype=float),
                "participant": row["participant"],
                "fold": int(row["fold"]),
            }
    return output


def score(
    sources: list[dict[str, dict[str, object]]], weights: list[float] | None = None
) -> tuple[dict[str, object], list[dict[str, object]]]:
    reference_keys = set(sources[0])
    if len(reference_keys) != 534 or any(set(source) != reference_keys for source in sources[1:]):
        raise ValueError("Every grouped baseline must predict the same 534 files")
    normalised_weights = np.ones(len(sources), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    normalised_weights /= normalised_weights.sum()
    truth = []
    predicted = []
    participants = []
    rows = []
    for key in sorted(reference_keys):
        labels = {int(source[key]["truth"]) for source in sources}
        folds = {int(source[key]["fold"]) for source in sources}
        participant_values = {str(source[key]["participant"]) for source in sources}
        if len(labels) != 1 or len(folds) != 1 or len(participant_values) != 1:
            raise ValueError(f"Inconsistent file metadata for {key}")
        probability = sum(
            weight * source[key]["probability"]
            for weight, source in zip(normalised_weights, sources, strict=True)
        )
        target = labels.pop()
        prediction = int(probability.argmax())
        participant = participant_values.pop()
        truth.append(target)
        predicted.append(prediction)
        participants.append(participant)
        rows.append(
            {
                "fold": folds.pop(),
                "participant": participant,
                "file_id": key,
                "y_true": target,
                "y_pred": prediction,
                "probabilities": json.dumps(probability.tolist(), separators=(",", ":")),
            }
        )
    y_true = np.asarray(truth)
    y_pred = np.asarray(predicted)
    participant_array = np.asarray(participants)
    participant_metrics = []
    for participant in sorted(set(participants)):
        selected = participant_array == participant
        participant_metrics.append(
            (
                accuracy_score(y_true[selected], y_pred[selected]),
                f1_score(y_true[selected], y_pred[selected], average="macro", zero_division=0),
                balanced_accuracy_score(y_true[selected], y_pred[selected]),
            )
        )
    metrics = {
        "file_count": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "participant_mean_accuracy": float(np.mean([value[0] for value in participant_metrics])),
        "participant_mean_macro_f1": float(np.mean([value[1] for value in participant_metrics])),
        "participant_mean_balanced_accuracy": float(np.mean([value[2] for value in participant_metrics])),
        "class_recall": recall_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0).tolist(),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }
    return metrics, rows


def main() -> None:
    root = Path("artifacts/modeling")
    ordinary = load(root / "shape_cnn_grouped_12_3/ordinary/file_predictions.csv")
    size_specific = load(root / "shape_cnn_grouped_12_3/size_specific_heads/file_predictions.csv")
    mixup = load(root / "shape_cnn_grouped_12_3/size_specific_mixup/file_predictions.csv")
    classic_path = root / "shape_classic_grouped_12_3/file_predictions.csv"
    classics = {
        name: load(classic_path, name)
        for name in ("lda", "logistic_regression", "linear_svm", "extra_trees", "hist_gradient_boosting")
    }
    minirocket_path = root / "shape_minirocket_grouped_12_3/file_predictions.csv"
    minirocket_shared = load(minirocket_path, "shared")
    minirocket_size = load(minirocket_path, "size_specific")
    minirocket_seed_2 = load(
        root / "shape_minirocket_grouped_12_3_seed_20260831/file_predictions.csv", "size_specific"
    )
    minirocket_seed_3 = load(
        root / "shape_minirocket_grouped_12_3_seed_20260832/file_predictions.csv", "size_specific"
    )
    eegnet = load(root / "shape_cnn_grouped_12_3_alternatives/eegnet_mixup/file_predictions.csv")
    configurations = {
        "size_specific_mixup_extra_trees_equal": ([size_specific, mixup, classics["extra_trees"]], None),
        "size_specific_mixup_histgb_equal": ([size_specific, mixup, classics["hist_gradient_boosting"]], None),
        "ordinary_size_specific_mixup_histgb_equal": ([ordinary, size_specific, mixup, classics["hist_gradient_boosting"]], None),
        "cnn_pair_all_classics_equal": ([size_specific, mixup, *classics.values()], None),
        "minirocket_size_mixup_extra_trees_equal": ([minirocket_size, mixup, classics["extra_trees"]], None),
        "minirocket_size_old_best_equal_members": (
            [minirocket_size, size_specific, mixup, classics["extra_trees"]], None
        ),
        "minirocket_shared_old_best_equal_members": (
            [minirocket_shared, size_specific, mixup, classics["extra_trees"]], None
        ),
        "both_minirocket_old_best_equal_members": (
            [minirocket_shared, minirocket_size, size_specific, mixup, classics["extra_trees"]], None
        ),
        "minirocket_size_old_best_equal_systems": (
            [minirocket_size, size_specific, mixup, classics["extra_trees"]], [0.5, 1 / 6, 1 / 6, 1 / 6]
        ),
        "minirocket_three_seed_equal": (
            [minirocket_size, minirocket_seed_2, minirocket_seed_3], None
        ),
        "minirocket_three_seed_mixup_extra_trees_equal_members": (
            [minirocket_size, minirocket_seed_2, minirocket_seed_3, mixup, classics["extra_trees"]], None
        ),
        "minirocket_three_seed_system_mixup_extra_trees_equal_systems": (
            [minirocket_size, minirocket_seed_2, minirocket_seed_3, mixup, classics["extra_trees"]],
            [1 / 9, 1 / 9, 1 / 9, 1 / 3, 1 / 3],
        ),
        "minirocket_three_seed_system_eegnet_mixup_extra_trees_equal_systems": (
            [minirocket_size, minirocket_seed_2, minirocket_seed_3, eegnet, mixup, classics["extra_trees"]],
            [1 / 12, 1 / 12, 1 / 12, 1 / 4, 1 / 4, 1 / 4],
        ),
    }
    output = root / "shape_grouped_12_3_ensembles"
    output.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, (sources, weights) in configurations.items():
        metrics, rows = score(sources, weights)
        summary[name] = metrics
        with (output / f"{name}_predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
