from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.metrics import roc_curve

from .run_shape_cnn import _metrics


CLASS_NAMES = ("cuboid", "cylinder", "sphere")
CLASS_COLORS = ("#3b82b8", "#e59f3a", "#4d9b75")


def _read_predictions(path: Path) -> dict[str, dict[str, object]]:
    output: dict[str, dict[str, object]] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            file_id = row["file_id"]
            if file_id in output:
                raise ValueError(f"Duplicate file prediction: {file_id}")
            output[file_id] = {
                "fold": int(row["fold"]),
                "participant": row["participant"],
                "truth": int(row["y_true"]),
                "probability": np.asarray(json.loads(row["probabilities"]), dtype=np.float64),
            }
    return output


def _aligned_predictions(paths: list[Path]) -> tuple[list[str], np.ndarray, np.ndarray, list[np.ndarray]]:
    sources = [_read_predictions(path) for path in paths]
    file_ids = list(sources[0])
    if len(file_ids) != 534 or len(set(file_ids)) != 534:
        raise ValueError("Expected 534 unique files")
    reference = [(file_id, sources[0][file_id]["fold"], sources[0][file_id]["truth"]) for file_id in file_ids]
    for source in sources[1:]:
        current = [(file_id, source[file_id]["fold"], source[file_id]["truth"]) for file_id in file_ids]
        if set(source) != set(file_ids) or current != reference:
            raise ValueError("Prediction files do not share the same file/fold/truth universe")
    truth = np.asarray([int(sources[0][file_id]["truth"]) for file_id in file_ids], dtype=np.int64)
    participants = np.asarray([str(sources[0][file_id]["participant"]) for file_id in file_ids], dtype=object)
    probabilities = [np.stack([source[file_id]["probability"] for file_id in file_ids]) for source in sources]
    return file_ids, truth, participants, probabilities


def _confusion(truth: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    matrix = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    np.add.at(matrix, (truth, predicted), 1)
    return matrix


def _draw_confusion(axis, matrix: np.ndarray, normalized: bool, title: str) -> None:
    if normalized:
        displayed = matrix / matrix.sum(axis=1, keepdims=True)
        image = axis.imshow(displayed, cmap="viridis", vmin=0, vmax=1)
        labels = [[f"{100 * value:.1f}%\n(n={matrix[i, j]})" for j, value in enumerate(row)] for i, row in enumerate(displayed)]
    else:
        displayed = matrix
        image = axis.imshow(displayed, cmap="viridis")
        labels = [[str(value) for value in row] for row in matrix]
    midpoint = (float(displayed.min()) + float(displayed.max())) / 2
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column, row, labels[row][column], ha="center", va="center",
                color="white" if displayed[row, column] < midpoint else "#111111", fontsize=10,
            )
    axis.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=20, ha="right")
    axis.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    axis.set_xlabel("Predicted shape")
    axis.set_ylabel("True shape")
    axis.set_title(title, loc="left", fontsize=13)
    plt.colorbar(image, ax=axis, fraction=0.046, pad=0.04)


def _diagnostic_rows(truth: np.ndarray, probability: np.ndarray) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    probability_rows: list[dict[str, object]] = []
    normality_rows: list[dict[str, object]] = []
    epsilon = 1e-6
    for true_index, true_name in enumerate(CLASS_NAMES):
        selected = truth == true_index
        for predicted_index, predicted_name in enumerate(CLASS_NAMES):
            values = probability[selected, predicted_index]
            probability_rows.append({
                "true_class": true_name,
                "output_probability": predicted_name,
                "count": len(values),
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
                "median": float(np.median(values)),
                "q25": float(np.quantile(values, 0.25)),
                "q75": float(np.quantile(values, 0.75)),
            })
        true_probability = probability[selected, true_index]
        logit = np.log(np.clip(true_probability, epsilon, 1 - epsilon) / np.clip(1 - true_probability, epsilon, 1 - epsilon))
        raw_shapiro = stats.shapiro(true_probability)
        logit_shapiro = stats.shapiro(logit)
        raw_normal = stats.normaltest(true_probability)
        logit_normal = stats.normaltest(logit)
        normality_rows.append({
            "true_class": true_name,
            "count": len(true_probability),
            "true_probability_mean": float(true_probability.mean()),
            "true_probability_std": float(true_probability.std(ddof=1)),
            "true_probability_median": float(np.median(true_probability)),
            "true_probability_skew": float(stats.skew(true_probability, bias=False)),
            "true_probability_excess_kurtosis": float(stats.kurtosis(true_probability, bias=False)),
            "raw_shapiro_w": float(raw_shapiro.statistic),
            "raw_shapiro_p": float(raw_shapiro.pvalue),
            "raw_dagostino_k2": float(raw_normal.statistic),
            "raw_dagostino_p": float(raw_normal.pvalue),
            "logit_mean": float(logit.mean()),
            "logit_std": float(logit.std(ddof=1)),
            "logit_skew": float(stats.skew(logit, bias=False)),
            "logit_excess_kurtosis": float(stats.kurtosis(logit, bias=False)),
            "logit_shapiro_w": float(logit_shapiro.statistic),
            "logit_shapiro_p": float(logit_shapiro.pvalue),
            "logit_dagostino_k2": float(logit_normal.statistic),
            "logit_dagostino_p": float(logit_normal.pvalue),
            "raw_normal_at_alpha_0_05": bool(raw_shapiro.pvalue >= 0.05 and raw_normal.pvalue >= 0.05),
            "logit_normal_at_alpha_0_05": bool(logit_shapiro.pvalue >= 0.05 and logit_normal.pvalue >= 0.05),
        })
    return probability_rows, normality_rows


def _separation_rows(truth: np.ndarray, probability: np.ndarray) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for class_index, class_name in enumerate(CLASS_NAMES):
        positive = probability[truth == class_index, class_index]
        negative = probability[truth != class_index, class_index]
        test = stats.mannwhitneyu(positive, negative, alternative="greater")
        rows.append({
            "output_class": class_name,
            "positive_count": len(positive),
            "negative_count": len(negative),
            "positive_mean_probability": float(positive.mean()),
            "negative_mean_probability": float(negative.mean()),
            "mann_whitney_u": float(test.statistic),
            "one_sided_p": float(test.pvalue),
            "roc_auc_from_u": float(test.statistic / (len(positive) * len(negative))),
        })
    return rows


def _plot_dashboard(
    truth: np.ndarray,
    probability: np.ndarray,
    output: Path,
    model_label: str,
) -> dict[str, object]:
    predicted = probability.argmax(axis=1)
    matrix = _confusion(truth, predicted)
    result = _metrics(truth, predicted, len(CLASS_NAMES))
    figure, axes = plt.subplots(2, 2, figsize=(14.5, 11.0), constrained_layout=True)
    _draw_confusion(axes[0, 0], matrix, False, "Confusion matrix (file counts)")
    _draw_confusion(axes[0, 1], matrix, True, "Row-normalized confusion matrix")

    rng = np.random.default_rng(20260901)
    expected_index = probability @ np.arange(len(CLASS_NAMES), dtype=np.float64)
    for class_index, (class_name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        selected = truth == class_index
        jitter = rng.normal(0, 0.055, selected.sum())
        axes[1, 0].scatter(
            class_index + jitter, expected_index[selected], s=22, alpha=0.34,
            color=color, edgecolors="none", label=f"{class_name} files",
        )
        axes[1, 0].scatter(
            class_index, expected_index[selected].mean(), marker="D", s=115,
            color=color, edgecolor="#111111", linewidth=1.2, zorder=5,
        )
        axes[1, 0].scatter(
            class_index, np.median(expected_index[selected]), marker="X", s=140,
            color="#f4d03f", edgecolor="#111111", linewidth=1.0, zorder=6,
        )
    axes[1, 0].plot([-0.25, 2.25], [-0.25, 2.25], "--", color="#2578b8", linewidth=1.6, label="Display diagonal")
    axes[1, 0].set_xlim(-0.35, 2.35)
    axes[1, 0].set_ylim(-0.15, 2.15)
    axes[1, 0].set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    axes[1, 0].set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    axes[1, 0].set_xlabel("True shape (display order only)")
    axes[1, 0].set_ylabel("Expected predicted class index")
    axes[1, 0].set_title("Predict vs. true spread\nNominal labels: diagonal is descriptive, not a linear regression target", loc="left", fontsize=13)
    axes[1, 0].grid(alpha=0.2)
    axes[1, 0].legend(fontsize=8, loc="upper left")

    true_probability = probability[np.arange(len(truth)), truth]
    grouped = [true_probability[truth == index] for index in range(len(CLASS_NAMES))]
    violins = axes[1, 1].violinplot(grouped, positions=np.arange(len(CLASS_NAMES)), showmeans=False, showmedians=False, widths=0.75)
    for body, color in zip(violins["bodies"], CLASS_COLORS):
        body.set_facecolor(color)
        body.set_edgecolor("#333333")
        body.set_alpha(0.45)
    for class_index, (values, color) in enumerate(zip(grouped, CLASS_COLORS)):
        jitter = rng.normal(0, 0.045, len(values))
        axes[1, 1].scatter(class_index + jitter, values, s=15, alpha=0.22, color=color, edgecolors="none")
        axes[1, 1].scatter(class_index, values.mean(), marker="D", s=110, color=color, edgecolor="#111111", zorder=5)
        axes[1, 1].scatter(class_index, np.median(values), marker="X", s=135, color="#f4d03f", edgecolor="#111111", zorder=6)
    axes[1, 1].set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    axes[1, 1].set_ylim(-0.03, 1.03)
    axes[1, 1].set_xlabel("True shape")
    axes[1, 1].set_ylabel("Probability assigned to the true class")
    axes[1, 1].set_title("True-class confidence spread\nDiamond = mean; yellow X = median", loc="left", fontsize=13)
    axes[1, 1].grid(axis="y", alpha=0.2)

    figure.suptitle(
        f"Shape classification diagnostics — {model_label}\n"
        f"Accuracy {result['accuracy']:.3f} | Macro-F1 {result['macro_f1']:.3f} | Balanced accuracy {result['balanced_accuracy']:.3f}",
        fontsize=16,
    )
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return result


def _plot_normality(
    truth: np.ndarray,
    probability: np.ndarray,
    normality_rows: list[dict[str, object]],
    output: Path,
    model_label: str,
) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(15.5, 8.8), constrained_layout=True)
    epsilon = 1e-6
    for class_index, (class_name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        selected = truth == class_index
        values = probability[selected, class_index]
        mean, std = values.mean(), values.std(ddof=1)
        axes[0, class_index].hist(values, bins=18, density=True, color=color, alpha=0.55, edgecolor="white")
        x = np.linspace(0, 1, 300)
        axes[0, class_index].plot(x, stats.norm.pdf(x, mean, std), color="#222222", linewidth=1.8, label="Matched normal PDF")
        axes[0, class_index].axvline(mean, color="#8e3b46", linewidth=1.5, label=f"Mean={mean:.3f}")
        axes[0, class_index].axvline(np.median(values), color="#d59a19", linestyle="--", linewidth=1.5, label=f"Median={np.median(values):.3f}")
        axes[0, class_index].set_xlim(0, 1)
        axes[0, class_index].set_xlabel(f"P({class_name}) for true {class_name}")
        axes[0, class_index].set_ylabel("Density")
        axes[0, class_index].set_title(f"{class_name}: bounded probability", loc="left", fontsize=12.5)
        axes[0, class_index].legend(fontsize=8)

        logit = np.log(np.clip(values, epsilon, 1 - epsilon) / np.clip(1 - values, epsilon, 1 - epsilon))
        stats.probplot(logit, dist="norm", plot=axes[1, class_index])
        qq_lines = axes[1, class_index].get_lines()
        if qq_lines:
            qq_lines[0].set_markerfacecolor(color)
            qq_lines[0].set_markeredgecolor(color)
            qq_lines[0].set_alpha(0.55)
        row = normality_rows[class_index]
        axes[1, class_index].set_title("", loc="center")
        axes[1, class_index].set_title(
            f"Logit Q–Q: {class_name}\nShapiro p={float(row['logit_shapiro_p']):.2g}; "
            f"K² p={float(row['logit_dagostino_p']):.2g}",
            loc="left", fontsize=11.5,
        )
        axes[1, class_index].grid(alpha=0.2)
    figure.suptitle(
        f"Class-score normality diagnostics — {model_label}\n"
        "Top: raw true-class probability (bounded); bottom: Q–Q after logit transform",
        fontsize=16,
    )
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)


def _plot_recommended_dashboard(
    truth: np.ndarray,
    participants: np.ndarray,
    probability: np.ndarray,
    output: Path,
    model_label: str,
) -> None:
    predicted = probability.argmax(axis=1)
    matrix = _confusion(truth, predicted)
    result = _metrics(truth, predicted, len(CLASS_NAMES))
    figure = plt.figure(figsize=(18.5, 11.5), constrained_layout=True)
    grid = figure.add_gridspec(2, 2, height_ratios=(1.0, 0.92), width_ratios=(0.88, 1.35))
    confusion_axis = figure.add_subplot(grid[0, 0])
    _draw_confusion(confusion_axis, matrix, True, "A  Row-normalized confusion matrix")

    probability_grid = grid[0, 1].subgridspec(1, 3, wspace=0.08)
    rng = np.random.default_rng(20260901)
    for output_index, (output_name, output_color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        axis = figure.add_subplot(probability_grid[0, output_index])
        grouped = [probability[truth == true_index, output_index] for true_index in range(len(CLASS_NAMES))]
        violins = axis.violinplot(
            grouped, positions=np.arange(len(CLASS_NAMES)), widths=0.78,
            showmeans=False, showmedians=False, showextrema=False,
        )
        for body, true_color in zip(violins["bodies"], CLASS_COLORS):
            body.set_facecolor(true_color)
            body.set_edgecolor("#333333")
            body.set_alpha(0.38)
        for true_index, (values, true_color) in enumerate(zip(grouped, CLASS_COLORS)):
            jitter = rng.normal(0, 0.045, len(values))
            axis.scatter(
                true_index + jitter, values, s=12, alpha=0.18,
                color=true_color, edgecolors="none", rasterized=True,
            )
            axis.scatter(
                true_index, values.mean(), marker="D", s=70,
                color=output_color, edgecolor="#111111", linewidth=0.9, zorder=5,
            )
            axis.scatter(
                true_index, np.median(values), marker="X", s=90,
                color="#f4d03f", edgecolor="#111111", linewidth=0.8, zorder=6,
            )
        axis.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=25, ha="right")
        axis.set_ylim(-0.02, 1.02)
        axis.set_xlabel("True shape")
        axis.set_title(f"P({output_name})", fontsize=12.5)
        axis.grid(axis="y", alpha=0.2)
        if output_index == 0:
            axis.set_ylabel("Predicted probability")
            axis.text(
                0.0, 1.13, "B  Output probability distributions by true class",
                transform=axis.transAxes, fontsize=13.5, weight="bold", ha="left",
            )
        else:
            axis.tick_params(labelleft=False)
            axis.spines["left"].set_visible(False)

    roc_axis = figure.add_subplot(grid[1, 0])
    for class_index, (class_name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        binary_truth = (truth == class_index).astype(np.int64)
        false_positive, true_positive, _ = roc_curve(binary_truth, probability[:, class_index])
        positive = probability[truth == class_index, class_index]
        negative = probability[truth != class_index, class_index]
        test = stats.mannwhitneyu(positive, negative, alternative="greater")
        auc = float(test.statistic / (len(positive) * len(negative)))
        roc_axis.plot(
            false_positive, true_positive, color=color, linewidth=2.3,
            label=f"{class_name} (AUC={auc:.3f})",
        )
    roc_axis.plot([0, 1], [0, 1], "--", color="#777777", linewidth=1.4, label="Chance")
    roc_axis.set_xlim(0, 1)
    roc_axis.set_ylim(0, 1.02)
    roc_axis.set_aspect("equal", adjustable="box")
    roc_axis.set_xlabel("False positive rate")
    roc_axis.set_ylabel("True positive rate")
    roc_axis.set_title("C  One-vs-rest ROC curves", loc="left", fontsize=13.5, weight="bold")
    roc_axis.grid(alpha=0.2)
    roc_axis.legend(loc="lower right", fontsize=9)

    participant_axis = figure.add_subplot(grid[1, 1])
    participant_names = sorted(set(str(value) for value in participants))
    recall = np.full((len(CLASS_NAMES), len(participant_names) + 1), np.nan, dtype=np.float64)
    for class_index in range(len(CLASS_NAMES)):
        for participant_index, participant in enumerate(participant_names):
            selected = (truth == class_index) & (participants == participant)
            if selected.any():
                recall[class_index, participant_index] = float((predicted[selected] == class_index).mean())
        recall[class_index, -1] = float((predicted[truth == class_index] == class_index).mean())
    image = participant_axis.imshow(recall, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    for row in range(recall.shape[0]):
        for column in range(recall.shape[1]):
            value = recall[row, column]
            if np.isfinite(value):
                participant_axis.text(
                    column, row, f"{value:.2f}", ha="center", va="center",
                    fontsize=7.6, color="white" if value < 0.22 or value > 0.78 else "#111111",
                )
    participant_axis.axvline(len(participant_names) - 0.5, color="#222222", linewidth=2.0)
    participant_axis.set_xticks(
        range(len(participant_names) + 1), participant_names + ["Overall"], rotation=45, ha="right"
    )
    participant_axis.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    participant_axis.set_xlabel("Held-out participant")
    participant_axis.set_ylabel("True shape")
    participant_axis.set_title(
        "D  Participant × class recall", loc="left", fontsize=13.5, weight="bold"
    )
    participant_axis.tick_params(length=0)
    colorbar = figure.colorbar(image, ax=participant_axis, fraction=0.025, pad=0.02)
    colorbar.set_label("Recall")

    figure.suptitle(
        f"Recommended shape-classification diagnostics — {model_label}\n"
        f"534 held-out files | Accuracy {result['accuracy']:.3f} | Macro-F1 {result['macro_f1']:.3f} | "
        f"Balanced accuracy {result['balanced_accuracy']:.3f}",
        fontsize=16.5,
    )
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot GroupDRO shape confusion, spread, and normality diagnostics")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/analysis/shape_groupdro_diagnostics"))
    args = parser.parse_args()
    root = Path("artifacts/modeling")
    paths = [
        root / "shape_cnn_multigroup_groupdro_12_3/multigroup_groupdro/file_predictions.csv",
        root / "shape_cnn_multigroup_groupdro_12_3_seed_20260831/multigroup_groupdro/file_predictions.csv",
        root / "shape_cnn_multigroup_groupdro_12_3_seed_20260832/multigroup_groupdro/file_predictions.csv",
    ]
    _, truth, participants, seed_probabilities = _aligned_predictions(paths)
    variants = {
        "seed_20260830": (seed_probabilities[0], "Participant GroupDRO, fixed seed 20260830 (single CNN)"),
        "three_seed_probability_mean": (
            np.mean(np.stack(seed_probabilities), axis=0),
            "Participant GroupDRO, 3-seed probability mean (diagnostic ensemble)",
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, object] = {
        "task": "SPH shape classification on fixed participant-grouped 12-train/3-test folds",
        "class_order_is_nominal": True,
        "linearity_test_applicable": False,
        "linearity_note": "Cuboid, cylinder, and sphere have no natural numeric order. Expected class index is shown only to reproduce a predict-vs-true spread visualization.",
        "variants": {},
    }
    for variant, (probability, label) in variants.items():
        probability_rows, normality_rows = _diagnostic_rows(truth, probability)
        separation_rows = _separation_rows(truth, probability)
        metrics = _plot_dashboard(
            truth, probability, args.output_dir / f"{variant}_confusion_and_spread.png", label
        )
        _plot_normality(
            truth, probability, normality_rows,
            args.output_dir / f"{variant}_normality_diagnostics.png", label,
        )
        _plot_recommended_dashboard(
            truth, participants, probability,
            args.output_dir / f"{variant}_recommended_diagnostics.png", label,
        )
        _write_rows(args.output_dir / f"{variant}_class_probability_summary.csv", probability_rows)
        _write_rows(args.output_dir / f"{variant}_normality_tests.csv", normality_rows)
        _write_rows(args.output_dir / f"{variant}_class_separation_tests.csv", separation_rows)
        summaries["variants"][variant] = {
            "label": label,
            "metrics": metrics,
            "normality": normality_rows,
            "class_separation": separation_rows,
            "all_raw_probability_distributions_normal_at_alpha_0_05": all(
                bool(row["raw_normal_at_alpha_0_05"]) for row in normality_rows
            ),
            "all_logit_distributions_normal_at_alpha_0_05": all(
                bool(row["logit_normal_at_alpha_0_05"]) for row in normality_rows
            ),
        }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
