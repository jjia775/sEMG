from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


MODEL_ORDER = [
    "majority",
    "lda",
    "logistic_regression",
    "linear_svm",
    "rbf_svm",
    "extra_trees",
    "hist_gradient_boosting",
]
LEARNED_MODEL_ORDER = MODEL_ORDER[1:]
MODEL_LABELS = {
    "majority": "Majority baseline",
    "lda": "LDA",
    "logistic_regression": "Logistic Regression",
    "linear_svm": "Linear SVM",
    "rbf_svm": "RBF-SVM",
    "extra_trees": "Extra Trees",
    "hist_gradient_boosting": "Hist Gradient Boosting",
}
BASELINE_COLOR = "#3568a8"
ADVANCED_COLOR = "#d97728"
MAJORITY_COLOR = "#777777"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _combined_metrics(baseline_summary: dict, advanced_summary: dict) -> dict:
    combined = {}
    for summary in (baseline_summary, advanced_summary):
        combined.update(summary["overall_participant_mean_metrics"])
    return combined


def plot_overall_comparison(metrics: dict, output: Path) -> None:
    figure, axis = plt.subplots(figsize=(11.5, 6.3), constrained_layout=True)
    y = np.arange(len(MODEL_ORDER))
    means = np.asarray(
        [metrics[model]["file"]["balanced_accuracy"]["mean"] for model in MODEL_ORDER]
    )
    lows = np.asarray(
        [metrics[model]["file"]["balanced_accuracy"]["ci_low"] for model in MODEL_ORDER]
    )
    highs = np.asarray(
        [metrics[model]["file"]["balanced_accuracy"]["ci_high"] for model in MODEL_ORDER]
    )
    colors = [
        MAJORITY_COLOR if model == "majority" else BASELINE_COLOR if model in MODEL_ORDER[1:4] else ADVANCED_COLOR
        for model in MODEL_ORDER
    ]

    axis.axvline(0.5, color=MAJORITY_COLOR, linestyle="--", linewidth=1.4, zorder=1)
    axis.axhline(3.5, color="#c9c9c9", linewidth=1.0, zorder=0)
    for index, model in enumerate(MODEL_ORDER):
        axis.errorbar(
            means[index],
            y[index],
            xerr=np.asarray([[means[index] - lows[index]], [highs[index] - means[index]]]),
            fmt="o",
            markersize=9,
            capsize=4,
            linewidth=2.2,
            color=colors[index],
            zorder=3,
        )
        axis.text(highs[index] + 0.008, y[index], f"{means[index]:.3f}", va="center", fontsize=10.5)

    axis.text(0.455, 1.95, "LINEAR BASELINES", color=BASELINE_COLOR, fontsize=9.5, weight="bold")
    axis.text(0.455, 5.05, "NONLINEAR MODELS", color=ADVANCED_COLOR, fontsize=9.5, weight="bold")
    axis.set_yticks(y, [MODEL_LABELS[model] for model in MODEL_ORDER])
    axis.invert_yaxis()
    axis.set_xlim(0.45, 0.775)
    axis.set_xlabel("File-level balanced accuracy (higher is better)")
    axis.set_title(
        "Which model generalizes best to a new participant?\n"
        "Mean across 15 held-out participants; whiskers show 95% bootstrap intervals",
        loc="left",
        fontsize=15,
        pad=14,
    )
    axis.grid(axis="x", alpha=0.2)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)


def _file_level_lookup(rows: list[dict[str, str]]) -> dict[tuple[str, str], float]:
    return {
        (row["model"], row["participant_id"]): float(row["balanced_accuracy"])
        for row in rows
        if row["level"] == "file" and row["model"] in LEARNED_MODEL_ORDER
    }


def plot_participant_heatmap(
    participant_rows: list[dict[str, str]], metrics: dict, output: Path
) -> None:
    lookup = _file_level_lookup(participant_rows)
    participants = sorted({participant for _, participant in lookup})
    values = np.asarray(
        [[lookup[(model, participant)] for participant in participants] for model in LEARNED_MODEL_ORDER]
    )
    means = np.asarray(
        [metrics[model]["file"]["balanced_accuracy"]["mean"] for model in LEARNED_MODEL_ORDER]
    )
    display_values = np.column_stack([values, means])

    colors = ["#9b3a44", "#f1d7b5", "#f8f7f2", "#b9d8d2", "#2f7875"]
    positions = [0.0, 0.30, 0.50, 0.72, 1.0]
    cmap = mcolors.LinearSegmentedColormap.from_list("participant_accuracy", list(zip(positions, colors)))
    norm = mcolors.TwoSlopeNorm(vmin=0.44, vcenter=0.50, vmax=0.92)

    figure, axis = plt.subplots(figsize=(15.5, 6.0), constrained_layout=True)
    image = axis.imshow(display_values, cmap=cmap, norm=norm, aspect="auto")

    for row_index in range(display_values.shape[0]):
        for column_index in range(display_values.shape[1]):
            value = display_values[row_index, column_index]
            text_color = "white" if value < 0.48 or value > 0.82 else "#222222"
            axis.text(
                column_index,
                row_index,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=9.3,
                weight="bold" if column_index == len(participants) else "normal",
            )

    best_by_participant = np.max(values, axis=0)
    for column_index, best_value in enumerate(best_by_participant):
        for row_index in np.flatnonzero(np.isclose(values[:, column_index], best_value)):
            axis.add_patch(
                Rectangle(
                    (column_index - 0.46, row_index - 0.43),
                    0.92,
                    0.86,
                    fill=False,
                    edgecolor="#111111",
                    linewidth=2.0,
                )
            )

    axis.axvline(len(participants) - 0.5, color="#333333", linewidth=2.0)
    axis.set_xticks(
        np.arange(len(participants) + 1),
        participants + ["Mean"],
    )
    axis.set_yticks(
        np.arange(len(LEARNED_MODEL_ORDER)),
        [MODEL_LABELS[model] for model in LEARNED_MODEL_ORDER],
    )
    axis.set_xlabel("Held-out participant")
    axis.set_ylabel("Model")
    axis.set_title(
        "Where do models succeed—and where do they fail?\n"
        "File-level balanced accuracy; outlined cell marks the best model for each participant",
        loc="left",
        fontsize=15,
        pad=14,
    )
    axis.tick_params(length=0)
    axis.spines[:].set_visible(False)
    colorbar = figure.colorbar(image, ax=axis, fraction=0.025, pad=0.02)
    colorbar.set_label("Balanced accuracy")
    colorbar.set_ticks([0.5, 0.6, 0.7, 0.8, 0.9])
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create intuitive baseline-versus-advanced grip comparisons.")
    parser.add_argument(
        "--baseline-dir", type=Path, default=Path("artifacts/modeling/grip_baselines")
    )
    parser.add_argument(
        "--advanced-dir", type=Path, default=Path("artifacts/modeling/grip_advanced")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/modeling/grip_comparison")
    )
    args = parser.parse_args()

    baseline_summary = _load_json(args.baseline_dir / "summary.json")
    advanced_summary = _load_json(args.advanced_dir / "summary.json")
    metrics = _combined_metrics(baseline_summary, advanced_summary)
    participant_rows = _read_csv(args.baseline_dir / "participant_metrics.csv")
    participant_rows.extend(_read_csv(args.advanced_dir / "participant_metrics.csv"))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_overall_comparison(metrics, args.output_dir / "model_performance_comparison.png")
    plot_participant_heatmap(participant_rows, metrics, args.output_dir / "participant_model_heatmap.png")
    (args.output_dir / "figure_index.json").write_text(
        json.dumps(
            {
                "model_performance_comparison.png": (
                    "Seven-model file-level balanced accuracy comparison with participant-bootstrap intervals."
                ),
                "participant_model_heatmap.png": (
                    "Six learned models compared across every held-out participant, with per-participant winners."
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(args.output_dir)


if __name__ == "__main__":
    main()
