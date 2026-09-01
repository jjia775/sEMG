from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score


def main() -> None:
    parser = argparse.ArgumentParser(description="Consolidate disjoint shape CNN LOSO fold outputs")
    parser.add_argument("--sources", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--variant", default="size_specific_heads")
    args = parser.parse_args()
    sources = args.sources or [
        Path("artifacts/modeling/shape_cnn_variants_dev3/size_specific_heads"),
        Path("artifacts/modeling/shape_cnn_variants_confirm_p04_p06/size_specific_heads"),
        Path("artifacts/modeling/shape_cnn_size_specific_remaining_p07_p15/size_specific_heads"),
    ]
    output = args.output or Path("artifacts/modeling/shape_cnn_size_specific_heads_loso")
    output.mkdir(parents=True, exist_ok=True)
    folds = []; predictions = []
    for source in sources:
        with (source / "fold_metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
            folds.extend(csv.DictReader(handle))
        with (source / "file_predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
            predictions.extend(csv.DictReader(handle))
    if len({row["participant"] for row in folds}) != 15:
        raise ValueError("Expected exactly 15 unique LOSO participants")
    with (output / "fold_metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer=csv.DictWriter(handle, fieldnames=list(folds[0])); writer.writeheader(); writer.writerows(sorted(folds,key=lambda r:r["participant"]))
    with (output / "file_predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer=csv.DictWriter(handle, fieldnames=list(predictions[0])); writer.writeheader(); writer.writerows(sorted(predictions,key=lambda r:(r["participant"],r["group_id"])))
    truth=np.asarray([int(row["y_true"]) for row in predictions]); predicted=np.asarray([int(row["y_pred"]) for row in predictions])
    macro=np.asarray([float(row["macro_f1"]) for row in folds]); balanced=np.asarray([float(row["balanced_accuracy"]) for row in folds])
    summary={
        "variant":args.variant, "outer_folds":15, "file_count":len(predictions),
        "participant_mean_macro_f1":float(macro.mean()),
        "participant_mean_balanced_accuracy":float(balanced.mean()),
        "pooled_accuracy":float(accuracy_score(truth,predicted)),
        "pooled_macro_f1":float(f1_score(truth,predicted,average="macro",zero_division=0)),
        "pooled_balanced_accuracy":float(balanced_accuracy_score(truth,predicted)),
        "class_recall":recall_score(truth,predicted,labels=[0,1,2],average=None,zero_division=0).tolist(),
        "confusion_matrix":confusion_matrix(truth,predicted,labels=[0,1,2]).tolist(),
    }
    (output / "summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
