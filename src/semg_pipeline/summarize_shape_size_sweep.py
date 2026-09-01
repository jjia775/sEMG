from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


def _bootstrap(values: np.ndarray, seed: int, resamples: int = 10000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(resamples, len(values)))].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> None:
    project_root = Path(".")
    sweep_root = project_root / "artifacts/modeling/shape_cnn_fixed_size_sweep"
    paths = {
        30: sweep_root / "30mm",
        40: sweep_root / "40mm",
        50: project_root / "artifacts/modeling/shape_cnn_fixed_50mm_loso",
        60: sweep_root / "60mm",
        70: sweep_root / "70mm",
        80: sweep_root / "80mm",
    }
    rows: list[dict[str, object]] = []
    for size, directory in paths.items():
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        with (directory / "outer_folds.csv").open(encoding="utf-8-sig", newline="") as handle:
            folds = list(csv.DictReader(handle))
        macro = np.asarray([float(row["test_file_macro_f1"]) for row in folds])
        balanced = np.asarray([float(row["test_file_balanced_accuracy"]) for row in folds])
        macro_ci = _bootstrap(macro, 20260829 + size)
        balanced_ci = _bootstrap(balanced, 20260929 + size)
        pooled = summary["pooled_file_metrics"]
        rows.append(
            {
                "size_mm": size,
                "window_count": summary["window_count"],
                "file_count": summary["file_count"],
                "participant_mean_macro_f1": float(macro.mean()),
                "participant_macro_f1_ci_low": macro_ci[0],
                "participant_macro_f1_ci_high": macro_ci[1],
                "participant_mean_balanced_accuracy": float(balanced.mean()),
                "participant_balanced_accuracy_ci_low": balanced_ci[0],
                "participant_balanced_accuracy_ci_high": balanced_ci[1],
                "pooled_macro_f1": pooled["macro_f1"],
                "pooled_balanced_accuracy": pooled["balanced_accuracy"],
                "pooled_accuracy": pooled["accuracy"],
                "cuboid_recall": pooled["class_recall"][0],
                "cylinder_recall": pooled["class_recall"][1],
                "sphere_recall": pooled["class_recall"][2],
            }
        )
    output_csv = sweep_root / "size_comparison.csv"
    with output_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (sweep_root / "size_comparison.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
