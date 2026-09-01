from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate selective shape classification from strict LOSO predictions")
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("artifacts/modeling/shape_cnn_size_specific_heads_loso/file_predictions.csv"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("artifacts/modeling/shape_cnn_confidence_rejection"),
    )
    parser.add_argument("--coverages", nargs="+", type=float, default=[1.0, 0.9, 0.8, 0.7, 0.6, 0.5])
    args = parser.parse_args()

    truth: list[int] = []
    predicted: list[int] = []
    confidence: list[float] = []
    with args.predictions.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            probability = json.loads(row["probabilities"])
            truth.append(int(row["y_true"]))
            predicted.append(int(row["y_pred"]))
            confidence.append(float(max(probability)))

    y_true = np.asarray(truth)
    y_pred = np.asarray(predicted)
    scores = np.asarray(confidence)
    order = np.argsort(-scores, kind="stable")
    rows = []
    for requested_coverage in args.coverages:
        retain_count = max(1, min(len(order), int(round(requested_coverage * len(order)))))
        retained = order[:retain_count]
        threshold = float(scores[retained].min())
        rows.append(
            {
                "requested_coverage": requested_coverage,
                "actual_coverage": retain_count / len(order),
                "retained_files": retain_count,
                "rejected_files": len(order) - retain_count,
                "confidence_threshold": threshold,
                "accuracy": float(accuracy_score(y_true[retained], y_pred[retained])),
                "macro_f1": float(f1_score(y_true[retained], y_pred[retained], labels=[0, 1, 2], average="macro", zero_division=0)),
                "balanced_accuracy": float(balanced_accuracy_score(y_true[retained], y_pred[retained])),
            }
        )

    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.output_root / "coverage_metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "source_predictions": str(args.predictions),
        "file_count": len(order),
        "selection_note": "Descriptive OOF risk-coverage curve; threshold is ranked on all strict-LOSO OOF confidences.",
        "coverage_metrics": rows,
    }
    (args.output_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
