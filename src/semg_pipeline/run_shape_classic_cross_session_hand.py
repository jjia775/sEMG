from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score

from .run_shape_classic_baselines import (
    LABELS,
    aggregate,
    build,
    load_data,
    metrics,
    probabilities,
)


GRIDS: dict[str, list[float | int]] = {
    "lda": [0],
    "logistic_regression": [0.1, 1.0, 10.0],
    "linear_svm": [0.1, 1.0],
    "extra_trees": [1, 2, 5],
    "hist_gradient_boosting": [15, 31, 63],
}
SIZE_TO_INDEX = {size: index for index, size in enumerate((30, 40, 50, 60, 70, 80))}


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hand-specific classic shape models trained on sessions and tested on a held-out session."
    )
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--train-participant", action="append", required=True)
    parser.add_argument("--test-participant", required=True)
    parser.add_argument("--seed", type=int, default=20260907)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    train_sessions = tuple(sorted(set(args.train_participant)))
    if len(train_sessions) < 2:
        raise ValueError("Bidirectional cross-session selection requires at least two training sessions")
    if args.test_participant in train_sessions:
        raise ValueError("Test session must not appear in training sessions")

    x, y, participants, files, _, metadata = load_data(args.features)
    hands = np.asarray([row["hand"] for row in metadata], dtype=object)
    sizes = np.asarray([SIZE_TO_INDEX[int(row["size_mm"])] for row in metadata], dtype=np.int64)
    x = np.concatenate([x, np.eye(6, dtype=np.float32)[sizes]], axis=1)

    args.output_root.mkdir(parents=True, exist_ok=True)
    model_root = args.output_root / "models"
    model_root.mkdir(parents=True, exist_ok=True)
    metric_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []

    for hand in ("L", "R"):
        train_idx = np.flatnonzero(np.isin(participants, train_sessions) & (hands == hand))
        test_idx = np.flatnonzero((participants == args.test_participant) & (hands == hand))
        if set(files[train_idx]) & set(files[test_idx]):
            raise AssertionError("File leakage between training and test sessions")
        for model_position, (name, candidates) in enumerate(GRIDS.items()):
            candidate_scores: list[tuple[float, float | int]] = []
            for candidate in candidates:
                directional_scores: list[float] = []
                for validation_session in train_sessions:
                    fit = np.flatnonzero(
                        np.isin(participants, tuple(p for p in train_sessions if p != validation_session))
                        & (hands == hand)
                    )
                    validation = np.flatnonzero(
                        (participants == validation_session) & (hands == hand)
                    )
                    model = build(name, candidate, args.seed + model_position)
                    model.fit(x[fit], y[fit])
                    truth, predicted, _ = aggregate(
                        files[validation], y[validation], probabilities(model, x[validation])
                    )
                    directional_scores.append(float(metrics(truth, predicted)["macro_f1"]))
                candidate_scores.append((float(np.mean(directional_scores)), candidate))
            best_score, best_parameter = max(
                candidate_scores,
                key=lambda value: (value[0], -float(value[1]) if value[1] else 0.0),
            )
            model = build(name, best_parameter, args.seed + model_position)
            model.fit(x[train_idx], y[train_idx])
            probability = probabilities(model, x[test_idx])
            truth, predicted, rows = aggregate(files[test_idx], y[test_idx], probability)
            result = metrics(truth, predicted)
            accuracy = float(accuracy_score(truth, predicted))
            metric_rows.append({
                "hand": hand,
                "model": name,
                "selected_parameter": best_parameter,
                "bidirectional_validation_macro_f1": best_score,
                "accuracy": accuracy,
                "macro_f1": result["macro_f1"],
                "balanced_accuracy": result["balanced_accuracy"],
                "recall": json.dumps(result["recall"], separators=(",", ":")),
                "confusion": json.dumps(result["confusion"], separators=(",", ":")),
            })
            prediction_rows.extend({
                "hand": hand,
                "model": name,
                "participant_id": args.test_participant,
                "file_id": file_id,
                "y_true": target,
                "y_pred": prediction,
                "probabilities": json.dumps(values.tolist(), separators=(",", ":")),
            } for file_id, target, prediction, values in rows)
            joblib.dump(model, model_root / f"{hand}_{name}.joblib")
            print(
                f"{hand} {name}: parameter={best_parameter} validation={best_score:.4f} "
                f"accuracy={accuracy:.4f} macro={float(result['macro_f1']):.4f}",
                flush=True,
            )

    _write_rows(args.output_root / "hand_metrics.csv", metric_rows)
    _write_rows(args.output_root / "file_predictions.csv", prediction_rows)
    summary: dict[str, object] = {
        "protocol": "hand_specific_train_P16_P17_test_P00_bidirectional_session_selection",
        "train_sessions": list(train_sessions),
        "test_session": args.test_participant,
        "test_used_for_selection": False,
        "size_one_hot_input": True,
        "seed": args.seed,
        "models": {},
    }
    for name in GRIDS:
        selected = [row for row in prediction_rows if row["model"] == name]
        truth = np.asarray([int(row["y_true"]) for row in selected])
        predicted = np.asarray([int(row["y_pred"]) for row in selected])
        result = metrics(truth, predicted)
        result["accuracy"] = float(accuracy_score(truth, predicted))
        summary["models"][name] = result
    (args.output_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
