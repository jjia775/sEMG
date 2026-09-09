from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score


SHAPES = ("cuboid", "cylinder", "sphere")
SEEDS = (20260907, 20260908, 20260909)


def _cnn_rows(root: Path, label: str, pattern: str, direction: str) -> tuple[list[dict], list[pd.DataFrame]]:
    rows: list[dict] = []
    predictions: list[pd.DataFrame] = []
    for seed in SEEDS:
        directory = root / pattern.format(seed=seed)
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        pooled = summary["pooled"]
        rows.append(
            {
                "direction": direction,
                "method": label,
                "seed": seed,
                "accuracy": float(pooled["accuracy"]),
                "macro_f1": float(pooled["macro_f1"]),
                **{
                    f"{shape}_recall": float(value)
                    for shape, value in zip(SHAPES, pooled["class_recall"], strict=True)
                },
            }
        )
        frame = pd.read_csv(directory / "file_predictions.csv")
        frame["seed"] = seed
        predictions.append(frame)
    return rows, predictions


def _aggregate(rows: pd.DataFrame) -> pd.DataFrame:
    metrics = ["accuracy", "macro_f1", *[f"{shape}_recall" for shape in SHAPES]]
    output: list[dict[str, object]] = []
    for (direction, method), group in rows.groupby(["direction", "method"], sort=False):
        item: dict[str, object] = {
            "direction": direction,
            "method": method,
            "runs": len(group),
        }
        for metric in metrics:
            item[f"{metric}_mean"] = group[metric].mean()
            item[f"{metric}_sd"] = group[metric].std(ddof=1) if len(group) > 1 else 0.0
        output.append(item)
    return pd.DataFrame(output)


def _parse_probability(value: str) -> np.ndarray:
    return np.asarray(ast.literal_eval(value), dtype=float)


def _fixed_fusion(
    cnn_predictions: list[pd.DataFrame],
    classical: pd.DataFrame,
    direction: str,
    classical_feature_group: str,
    classical_model: str,
) -> tuple[list[dict], list[dict]]:
    selected = classical.loc[
        classical["feature_group"].eq(classical_feature_group)
        & classical["model"].eq(classical_model)
    ].copy()
    rows: list[dict] = []
    prediction_rows: list[dict] = []
    for cnn in cnn_predictions:
        merged = cnn.merge(
            selected[["hand", "file_id", "y_true", "probabilities"]],
            left_on=["hand", "group_id"],
            right_on=["hand", "file_id"],
            suffixes=("_cnn", "_classic"),
            validate="one_to_one",
        )
        if len(merged) != 36:
            raise ValueError(f"Expected 36 matched test files, found {len(merged)} for {direction}")
        cnn_probability = np.stack(merged["probabilities_cnn"].map(_parse_probability))
        classic_probability = np.stack(merged["probabilities_classic"].map(_parse_probability))
        fused_probability = 0.5 * cnn_probability + 0.5 * classic_probability
        predicted = fused_probability.argmax(axis=1)
        true = merged["y_true_cnn"].to_numpy(dtype=int)
        recalls = recall_score(true, predicted, labels=np.arange(3), average=None, zero_division=0)
        method = f"CNN + {classical_feature_group} {classical_model} (1:1)"
        rows.append(
            {
                "direction": direction,
                "method": method,
                "seed": int(merged["seed"].iloc[0]),
                "accuracy": accuracy_score(true, predicted),
                "macro_f1": f1_score(true, predicted, average="macro"),
                **{f"{shape}_recall": float(value) for shape, value in zip(SHAPES, recalls, strict=True)},
            }
        )
        for index, (_, item) in enumerate(merged.iterrows()):
            prediction_rows.append(
                {
                    "direction": direction,
                    "method": method,
                    "seed": int(item["seed"]),
                    "hand": item["hand"],
                    "file_id": item["group_id"],
                    "y_true": int(true[index]),
                    "y_pred": int(predicted[index]),
                    "probabilities": json.dumps(fused_probability[index].tolist(), separators=(",", ":")),
                }
            )
    return rows, prediction_rows


def _plot_comparison(summary: pd.DataFrame, output: Path) -> None:
    methods = [
        "Stable CNN",
        "Transition phase CNN",
        "Cycle-rest normalized CNN",
        "Cross-session SupCon CNN",
        "Transition dynamics logistic",
        "Coordination combined RBF-SVM",
        "CNN + transition_dynamics logistic (1:1)",
    ]
    directions = ["P16+P17→P00", "P00+P16→P17"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    for axis, direction in zip(axes, directions, strict=True):
        selected = summary.loc[summary["direction"].eq(direction)].set_index("method")
        available = [method for method in methods if method in selected.index]
        positions = np.arange(len(available))
        width = 0.36
        accuracy = selected.loc[available, "accuracy_mean"].to_numpy() * 100
        macro = selected.loc[available, "macro_f1_mean"].to_numpy() * 100
        accuracy_sd = selected.loc[available, "accuracy_sd"].to_numpy() * 100
        macro_sd = selected.loc[available, "macro_f1_sd"].to_numpy() * 100
        axis.bar(positions - width / 2, accuracy, width, yerr=accuracy_sd, capsize=3, label="Accuracy")
        axis.bar(positions + width / 2, macro, width, yerr=macro_sd, capsize=3, label="Macro-F1")
        axis.axhline(33.33, color="black", linestyle="--", linewidth=1, alpha=0.6)
        axis.set_title(direction)
        axis.set_xticks(positions, [method.replace(" ", "\n") for method in available], rotation=0, fontsize=8)
        axis.set_ylim(0, 75)
        axis.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("File-level score (%)")
    axes[1].legend(loc="upper right")
    fig.suptitle("Existing-data shape optimization: same-person cross-session evaluation")
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize existing-data shape optimization experiments")
    parser.add_argument("--modeling-root", type=Path, default=Path("artifacts/modeling"))
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    specifications = [
        ("Stable CNN", "shape_cross_session_robust_groupnorm_seed_{seed}", "P16+P17→P00"),
        ("Stable CNN", "shape_cross_session_train_P00_P16_test_P17_robust_groupnorm_seed_{seed}", "P00+P16→P17"),
        ("Onset phase CNN", "shape_cross_session_phase_onset_seed_{seed}", "P16+P17→P00"),
        ("Transition phase CNN", "shape_cross_session_phase_transition_seed_{seed}", "P16+P17→P00"),
        ("Transition phase CNN", "shape_cross_session_reverse_phase_transition_seed_{seed}", "P00+P16→P17"),
        ("Early-hold phase CNN", "shape_cross_session_phase_early_hold_seed_{seed}", "P16+P17→P00"),
        ("Late-hold phase CNN", "shape_cross_session_phase_late_hold_seed_{seed}", "P16+P17→P00"),
        ("Cycle-rest normalized CNN", "shape_cross_session_rest_reference_forward_seed_{seed}", "P16+P17→P00"),
        ("Cycle-rest normalized CNN", "shape_cross_session_rest_reference_reverse_seed_{seed}", "P00+P16→P17"),
        ("Cross-session SupCon CNN", "shape_cross_session_supcon_forward_seed_{seed}", "P16+P17→P00"),
        ("Cross-session SupCon CNN", "shape_cross_session_supcon_reverse_seed_{seed}", "P00+P16→P17"),
    ]
    individual_rows: list[dict] = []
    stable_predictions: dict[str, list[pd.DataFrame]] = {}
    for label, pattern, direction in specifications:
        rows, predictions = _cnn_rows(args.modeling_root, label, pattern, direction)
        individual_rows.extend(rows)
        if label == "Stable CNN":
            stable_predictions[direction] = predictions

    classical = pd.read_csv(args.modeling_root / "shape_cross_session_coordination_v2" / "file_predictions.csv")
    classical_metrics = pd.read_csv(args.modeling_root / "shape_cross_session_coordination_v2" / "metrics.csv")
    direction_lookup = {"P00": "P16+P17→P00", "P17": "P00+P16→P17"}
    for _, item in classical_metrics.iterrows():
        if (item["feature_group"], item["model"]) not in {
            ("transition_dynamics", "logistic"),
            ("coordination_combined", "rbf_svm"),
        }:
            continue
        label = (
            "Transition dynamics logistic"
            if item["feature_group"] == "transition_dynamics"
            else "Coordination combined RBF-SVM"
        )
        individual_rows.append(
            {
                "direction": direction_lookup[item["test_session"]],
                "method": label,
                "seed": "deterministic",
                "accuracy": item["accuracy"],
                "macro_f1": item["macro_f1"],
                "cuboid_recall": item["cuboid_recall"],
                "cylinder_recall": item["cylinder_recall"],
                "sphere_recall": item["sphere_recall"],
            }
        )

    fusion_predictions: list[dict] = []
    for direction, test_session in (("P16+P17→P00", "P00"), ("P00+P16→P17", "P17")):
        direction_classical = classical.loc[classical["test_session"].eq(test_session)]
        fusion_rows, prediction_rows = _fixed_fusion(
            stable_predictions[direction], direction_classical, direction, "transition_dynamics", "logistic"
        )
        individual_rows.extend(fusion_rows)
        fusion_predictions.extend(prediction_rows)

    args.output_root.mkdir(parents=True, exist_ok=True)
    individual = pd.DataFrame(individual_rows)
    summary = _aggregate(individual)
    individual.to_csv(args.output_root / "individual_runs.csv", index=False)
    summary.to_csv(args.output_root / "experiment_summary.csv", index=False)
    pd.DataFrame(fusion_predictions).to_csv(args.output_root / "fusion_predictions.csv", index=False)
    _plot_comparison(summary, args.output_root / "method_comparison.png")
    payload = {
        "evaluation": "same-person cross-session, hand-specific, file-level",
        "chance_accuracy": 1 / 3,
        "fusion_weight": {"stable_cnn": 0.5, "transition_logistic": 0.5},
        "test_session_used_for_inner_hyperparameter_selection": False,
        "warning": "Feature/model comparisons and fusion were examined on P00/P17; treat improvements as exploratory until a fresh held-out session is available.",
        "records": summary.to_dict(orient="records"),
    }
    (args.output_root / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
