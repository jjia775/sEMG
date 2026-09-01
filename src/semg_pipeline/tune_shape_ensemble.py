from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from .evaluate_shape_ensembles import load


def metrics(sources, weights: np.ndarray, participants: set[str]) -> dict[str, float]:
    keys = set.intersection(*(set(source) for source in sources))
    truth: list[int] = []
    predicted: list[int] = []
    participant_ids: list[str] = []
    for key in sorted(keys):
        participant = sources[0][key][2]
        if participant not in participants:
            continue
        truth.append(sources[0][key][0])
        probability = sum(weight * source[key][1] for weight, source in zip(weights, sources, strict=True))
        predicted.append(int(probability.argmax()))
        participant_ids.append(participant)
    y_true = np.asarray(truth)
    y_pred = np.asarray(predicted)
    participant_array = np.asarray(participant_ids)
    participant_macro = []
    participant_balanced = []
    for participant in sorted(participants):
        selected = participant_array == participant
        participant_macro.append(f1_score(y_true[selected], y_pred[selected], average="macro", zero_division=0))
        participant_balanced.append(balanced_accuracy_score(y_true[selected], y_pred[selected]))
    return {
        "file_count": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "participant_mean_macro_f1": float(np.mean(participant_macro)),
        "participant_mean_balanced_accuracy": float(np.mean(participant_balanced)),
    }


def main() -> None:
    cnn = load(Path("artifacts/modeling/shape_cnn_size_specific_heads_loso/file_predictions.csv"))
    mixup = load(Path("artifacts/modeling/shape_cnn_mixup_loso/file_predictions.csv"))
    trees = load(Path("artifacts/modeling/shape_classic_baselines/file_predictions.csv"), "extra_trees")
    sources = [cnn, mixup, trees]
    development = {f"P{i:02d}" for i in range(1, 7)}
    confirmation = {f"P{i:02d}" for i in range(7, 16)}
    all_participants = development | confirmation

    candidates = []
    for cnn_units in range(11):
        for mixup_units in range(11 - cnn_units):
            tree_units = 10 - cnn_units - mixup_units
            weights = np.asarray([cnn_units, mixup_units, tree_units], dtype=float) / 10.0
            score = metrics(sources, weights, development)
            candidates.append((score["participant_mean_macro_f1"], score["participant_mean_balanced_accuracy"], weights, score))
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    _, _, best_weights, development_metrics = candidates[0]
    result = {
        "weight_order": ["size_specific_cnn", "size_specific_mixup_cnn", "extra_trees"],
        "selected_weights": best_weights.tolist(),
        "selection_rule": "Maximize participant-mean Macro-F1 on P01-P06; break ties with participant-mean balanced accuracy.",
        "development_p01_p06": development_metrics,
        "held_out_confirmation_p07_p15": metrics(sources, best_weights, confirmation),
        "descriptive_all_p01_p15": metrics(sources, best_weights, all_participants),
        "equal_weight_confirmation_p07_p15": metrics(sources, np.ones(3) / 3.0, confirmation),
    }
    output = Path("artifacts/modeling/shape_ensemble_weight_tuning")
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / "development_grid.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        rows = [
            {
                "cnn_weight": item[2][0],
                "mixup_weight": item[2][1],
                "extra_trees_weight": item[2][2],
                **item[3],
            }
            for item in candidates
        ]
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
