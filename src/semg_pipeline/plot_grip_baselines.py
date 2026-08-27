from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


MODEL_LABELS = {
    "majority": "Majority",
    "lda": "LDA",
    "logistic_regression": "Logistic Regression",
    "linear_svm": "Linear SVM",
    "rbf_svm": "RBF-SVM",
    "extra_trees": "Extra Trees",
    "hist_gradient_boosting": "Hist Gradient Boosting",
}
COLORS = {
    "majority": "#777777",
    "lda": "#2b6cb0",
    "logistic_regression": "#2f855a",
    "linear_svm": "#c05621",
    "rbf_svm": "#805ad5",
    "extra_trees": "#319795",
    "hist_gradient_boosting": "#d53f8c",
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def plot_participant_metrics(rows: list[dict[str, str]], output: Path) -> None:
    rows = [row for row in rows if row["level"] == "file"]
    participants = sorted({row["participant_id"] for row in rows})
    figure, axis = plt.subplots(figsize=(13, 5), constrained_layout=True)
    axis.axhline(0.5, color="#777777", linestyle="--", linewidth=1.2, label="Chance / majority")
    models = list(dict.fromkeys(row["model"] for row in rows if row["model"] != "majority"))
    for model in models:
        lookup = {row["participant_id"]: float(row["balanced_accuracy"]) for row in rows if row["model"] == model}
        axis.plot(
            participants,
            [lookup[participant] for participant in participants],
            marker="o",
            linewidth=1.6,
            color=COLORS[model],
            label=MODEL_LABELS[model],
        )
    axis.set_ylim(0.4, 1.0)
    axis.set_ylabel("File-level balanced accuracy")
    axis.set_xlabel("Held-out participant")
    axis.set_title("Participant-independent grip classification")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False, ncol=min(4, len(models) + 1))
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_level_comparison(summary: dict, output: Path) -> None:
    models = list(summary["models"])
    levels = ("window", "cycle", "file")
    x = np.arange(len(models))
    width = 0.24
    figure, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for offset, level in enumerate(levels):
        values = [
            summary["overall_participant_mean_metrics"][model][level]["balanced_accuracy"]["mean"]
            for model in models
        ]
        axis.bar(x + (offset - 1) * width, values, width, label=level.capitalize())
    axis.axhline(0.5, color="#555555", linestyle="--", linewidth=1.0)
    axis.set_xticks(x, [MODEL_LABELS[model] for model in models], rotation=12)
    axis.set_ylim(0.3, 0.75)
    axis.set_ylabel("Mean participant balanced accuracy")
    axis.set_title("Prediction aggregation level comparison")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.2)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_confusion_matrices(summary: dict, output: Path) -> None:
    models = list(summary["models"])
    figure, axes = plt.subplots(1, len(models), figsize=(13, 3.6), constrained_layout=True)
    maximum = max(
        np.asarray(summary["overall_participant_mean_metrics"][model]["file"]["pooled_confusion_matrix"]).max()
        for model in models
    )
    for axis, model in zip(axes, models, strict=True):
        matrix = np.asarray(
            summary["overall_participant_mean_metrics"][model]["file"]["pooled_confusion_matrix"]
        )
        axis.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum)
        for row in range(2):
            for column in range(2):
                axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
        axis.set_xticks((0, 1), ("CYL", "SPH"))
        axis.set_yticks((0, 1), ("CYL", "SPH"))
        axis.set_xlabel("Predicted")
        axis.set_ylabel("True")
        axis.set_title(MODEL_LABELS[model])
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot nested-LOSO grip baseline results.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/modeling/grip_baselines"))
    args = parser.parse_args()
    summary = json.loads((args.output_dir / "summary.json").read_text(encoding="utf-8"))
    participant_rows = _read_csv(args.output_dir / "participant_metrics.csv")
    figure_dir = args.output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    plot_participant_metrics(participant_rows, figure_dir / "participant_file_balanced_accuracy.png")
    plot_level_comparison(summary, figure_dir / "aggregation_level_comparison.png")
    plot_confusion_matrices(summary, figure_dir / "file_confusion_matrices.png")
    index = {
        "participant_file_balanced_accuracy.png": "File-level balanced accuracy for each held-out participant.",
        "aggregation_level_comparison.png": "Mean participant balanced accuracy at window, cycle and file levels.",
        "file_confusion_matrices.png": "Pooled file-level CYL/SPH confusion matrices.",
    }
    (figure_dir / "figure_index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(figure_dir)


if __name__ == "__main__":
    main()
