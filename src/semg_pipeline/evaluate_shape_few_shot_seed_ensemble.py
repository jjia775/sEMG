from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


def load_predictions(path: Path, *, shots: int | None = None, mode: str | None = None) -> dict[str, tuple[int, np.ndarray, str]]:
    output = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if shots is not None and int(row["shots_per_shape"]) != shots:
                continue
            if mode is not None and row["mode"] != mode:
                continue
            key = row.get("file_id") or row.get("group_id")
            output[key] = (int(row["y_true"]), np.asarray(json.loads(row["probabilities"]), dtype=float), row["participant"])
    return output


def score(sources: list[dict[str, tuple[int, np.ndarray, str]]], weights: list[float]) -> dict[str, float | int]:
    keys = set.intersection(*(set(source) for source in sources))
    truth = []
    predicted = []
    participants = []
    normalized_weights = np.asarray(weights, dtype=float) / np.sum(weights)
    for key in sorted(keys):
        truth.append(sources[0][key][0])
        probability = sum(weight * source[key][1] for weight, source in zip(normalized_weights, sources, strict=True))
        predicted.append(int(probability.argmax()))
        participants.append(sources[0][key][2])
    y_true = np.asarray(truth)
    y_pred = np.asarray(predicted)
    participant_array = np.asarray(participants)
    participant_accuracy = []
    participant_macro = []
    participant_balanced = []
    for participant in sorted(set(participants)):
        selected = participant_array == participant
        participant_accuracy.append(accuracy_score(y_true[selected], y_pred[selected]))
        participant_macro.append(f1_score(y_true[selected], y_pred[selected], average="macro", zero_division=0))
        participant_balanced.append(balanced_accuracy_score(y_true[selected], y_pred[selected]))
    return {
        "file_count": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "participant_mean_accuracy": float(np.mean(participant_accuracy)),
        "participant_mean_macro_f1": float(np.mean(participant_macro)),
        "participant_mean_balanced_accuracy": float(np.mean(participant_balanced)),
    }


def main() -> None:
    zero_shot = load_predictions(
        Path("artifacts/modeling/shape_ensembles/cnn500_mixup_extra_trees_equal_predictions.csv")
    )
    prototype_seed_1 = load_predictions(
        Path("artifacts/modeling/shape_cnn_few_shot_seed_20260829_full/file_predictions.csv"), shots=3, mode="prototype"
    )
    prototype_seed_2 = load_predictions(
        Path("artifacts/modeling/shape_cnn_few_shot_seed_20260830/file_predictions.csv"), shots=3, mode="prototype"
    )
    prototype_seed_3 = load_predictions(
        Path("artifacts/modeling/shape_cnn_few_shot_seed_20260831/file_predictions.csv"), shots=3, mode="prototype"
    )
    prototypes = [prototype_seed_1, prototype_seed_2, prototype_seed_3]
    common_files = set.intersection(*(set(source) for source in prototypes))
    if len(common_files) != 399:
        raise ValueError(f"Expected 399 identical non-calibration files, found {len(common_files)}")
    result = {
        "evaluation_files": "Same 399 non-calibration files for every configuration",
        "zero_shot_three_model_ensemble": score([zero_shot, prototype_seed_1], [1.0, 0.0]),
        "prototype_seed_20260829": score([prototype_seed_1], [1.0]),
        "prototype_seed_20260830": score([prototype_seed_2], [1.0]),
        "prototype_seed_20260831": score([prototype_seed_3], [1.0]),
        "prototype_three_seed_equal": score(prototypes, [1.0, 1.0, 1.0]),
        "zero_plus_three_prototypes_equal_members": score([zero_shot, *prototypes], [1.0, 1.0, 1.0, 1.0]),
        "zero_plus_prototype_ensemble_equal_systems": score([zero_shot, *prototypes], [0.5, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0]),
    }
    output = Path("artifacts/modeling/shape_cnn_few_shot_seed_ensemble")
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
