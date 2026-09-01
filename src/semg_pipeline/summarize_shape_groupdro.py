from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


SEEDS = (20260830, 20260831, 20260832)
BASELINE = {
    "accuracy": 0.4307116104868914,
    "macro_f1": 0.4218214417549966,
    "balanced_accuracy": 0.42979727442017945,
}


def _root(seed: int) -> Path:
    base = Path("artifacts/modeling")
    if seed == SEEDS[0]:
        return base / "shape_cnn_multigroup_groupdro_12_3"
    return base / f"shape_cnn_multigroup_groupdro_12_3_seed_{seed}"


def main() -> None:
    seed_rows: list[dict[str, object]] = []
    prediction_keys: list[list[tuple[str, str, str]]] = []
    recalls: list[list[float]] = []
    for seed in SEEDS:
        root = _root(seed)
        summary = json.loads((root / "multigroup_groupdro/summary.json").read_text(encoding="utf-8"))
        pooled = summary["pooled"]
        seed_rows.append({
            "seed": seed,
            "accuracy": pooled["accuracy"],
            "macro_f1": pooled["macro_f1"],
            "balanced_accuracy": pooled["balanced_accuracy"],
            "cuboid_recall": pooled["class_recall"][0],
            "cylinder_recall": pooled["class_recall"][1],
            "sphere_recall": pooled["class_recall"][2],
            "selected_epochs": ",".join(str(value) for value in summary["selected_epochs"]),
        })
        recalls.append([float(value) for value in pooled["class_recall"]])
        with (root / "multigroup_groupdro/file_predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 534 or len({row["file_id"] for row in rows}) != 534:
            raise ValueError(f"Seed {seed} does not cover 534 unique files")
        prediction_keys.append([(row["file_id"], row["fold"], row["y_true"]) for row in rows])
    if any(keys != prediction_keys[0] for keys in prediction_keys[1:]):
        raise ValueError("GroupDRO seeds do not use an identical ordered prediction universe")

    metric_names = ("accuracy", "macro_f1", "balanced_accuracy")
    mean = {name: float(np.mean([float(row[name]) for row in seed_rows])) for name in metric_names}
    std = {name: float(np.std([float(row[name]) for row in seed_rows], ddof=0)) for name in metric_names}
    delta = {name: mean[name] - BASELINE[name] for name in metric_names}
    recall_array = np.asarray(recalls, dtype=np.float64)
    summary = {
        "protocol": "participant_grouped_5fold_12_train_3_test",
        "file_count": 534,
        "participant_count": 15,
        "fold_count": 5,
        "seeds": list(SEEDS),
        "baseline_size_specific_mixup_cnn": BASELINE,
        "seed_results": seed_rows,
        "three_seed_mean": mean,
        "three_seed_population_std": std,
        "delta_from_baseline": delta,
        "three_seed_class_recall_mean": {
            name: float(value) for name, value in zip(("cuboid", "cylinder", "sphere"), recall_array.mean(axis=0))
        },
        "three_seed_class_recall_population_std": {
            name: float(value) for name, value in zip(("cuboid", "cylinder", "sphere"), recall_array.std(axis=0, ddof=0))
        },
        "acceptance_rule": "mean Accuracy +0.5 pp or mean Macro-F1 +1.0 pp versus the original MixUp CNN",
        "accepted": bool(delta["accuracy"] >= 0.005 or delta["macro_f1"] >= 0.01),
        "prediction_universe_validated": True,
    }
    output = Path("artifacts/modeling/shape_cnn_multigroup_groupdro_summary")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "seed_metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(seed_rows[0]))
        writer.writeheader()
        writer.writerows(seed_rows)
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
