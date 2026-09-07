from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .run_size_three_level_cnn_grouped import _metrics, _write_rows


def _read(path: Path, model: str | None = None) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if model is not None:
        rows = [row for row in rows if row.get("model") == model]
    output = {row["file_id"]: row for row in rows}
    if len(output) != len(rows):
        raise ValueError(f"Duplicate file prediction in {path}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Equal probability ensemble for three-level size models")
    parser.add_argument("--classic", type=Path, default=Path("artifacts/modeling/size_three_level_classic_grouped_12_3/file_predictions.csv"))
    parser.add_argument("--classic-model", default="logistic_regression")
    parser.add_argument("--cnn", type=Path, default=Path("artifacts/modeling/size_three_level_cnn_grouped_12_3/hybrid/file_predictions.csv"))
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/modeling/size_three_level_ensemble_12_3"))
    args = parser.parse_args()

    classic = _read(args.classic, args.classic_model)
    cnn = _read(args.cnn)
    if set(classic) != set(cnn):
        raise ValueError("Ensemble members do not cover the same file IDs")
    rows: list[dict[str, object]] = []
    for file_id in sorted(classic):
        left = classic[file_id]
        right = cnn[file_id]
        if left["y_true"] != right["y_true"] or left["fold"] != right["fold"]:
            raise ValueError(f"Label or fold mismatch for {file_id}")
        probability = (
            np.asarray(json.loads(left["probabilities"]), dtype=np.float64)
            + np.asarray(json.loads(right["probabilities"]), dtype=np.float64)
        ) / 2.0
        estimate = int(probability.argmax())
        rows.append({
            "fold": left["fold"], "test_group": left["test_group"],
            "participant": left["participant"], "shape": left["shape"], "file_id": file_id,
            "size_true_mm": left["size_true_mm"], "y_true": left["y_true"], "y_pred": estimate,
            "label_true": left["label_true"],
            "label_predicted": ("small", "medium", "large")[estimate],
            "probabilities": json.dumps(probability.tolist(), separators=(",", ":")),
        })
    truth = np.asarray([int(row["y_true"]) for row in rows])
    predicted = np.asarray([int(row["y_pred"]) for row in rows])
    summary = {
        "protocol": "participant_grouped_5fold_12_train_3_test",
        "members": [args.classic_model, "three_level_hybrid_cnn"],
        "weighting": "equal_probability",
        "file_count": len(rows),
        "pooled": _metrics(truth, predicted),
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    _write_rows(args.output_root / "file_predictions.csv", rows)
    (args.output_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
