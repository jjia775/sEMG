from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import GroupKFold

from .modeling import (
    FeatureDataset,
    aggregate_binary_scores,
    bootstrap_mean_interval,
    build_pipeline,
    classification_metrics,
    deterministic_group_subsample,
    json_parameters,
    load_task_dataset,
    outer_loso_splits,
    positive_scores,
)


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    if fieldnames is None:
        fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _inner_score_candidate(
    dataset: FeatureDataset,
    outer_train_index: np.ndarray,
    model_name: str,
    parameters: dict[str, Any],
    inner_splits: int,
    threshold: float,
    random_seed: int,
    max_windows_per_participant_class: int | None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    x = dataset.x[outer_train_index]
    y = dataset.y[outer_train_index]
    participants = dataset.metadata["participant_id"][outer_train_index]
    files = dataset.metadata["file_id"][outer_train_index]
    splitter = GroupKFold(n_splits=inner_splits)
    fold_rows: list[dict[str, Any]] = []
    for inner_fold, (train_local, validation_local) in enumerate(
        splitter.split(x, y, groups=participants), start=1
    ):
        train_groups = set(participants[train_local])
        validation_groups = set(participants[validation_local])
        if train_groups & validation_groups:
            raise AssertionError("Participant leakage detected in inner split")
        fit_local = train_local
        if max_windows_per_participant_class is not None:
            fit_local = deterministic_group_subsample(
                train_local, participants, y, max_windows_per_participant_class
            )
        pipeline = build_pipeline(model_name, parameters, random_seed)
        pipeline.fit(x[fit_local], y[fit_local])
        score = positive_scores(pipeline, x[validation_local])
        file_predictions = aggregate_binary_scores(
            files[validation_local], y[validation_local], score, threshold
        )
        metrics = classification_metrics(
            [row["y_true"] for row in file_predictions],
            [row["y_pred"] for row in file_predictions],
        )
        fold_rows.append(
            {
                "inner_fold": inner_fold,
                "train_participants": ",".join(sorted(str(value) for value in train_groups)),
                "validation_participants": ",".join(sorted(str(value) for value in validation_groups)),
                "balanced_accuracy": metrics["balanced_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "file_count": metrics["sample_count"],
                "fit_window_count": len(fit_local),
            }
        )
    summary = {
        "mean_balanced_accuracy": float(np.mean([row["balanced_accuracy"] for row in fold_rows])),
        "sd_balanced_accuracy": float(np.std([row["balanced_accuracy"] for row in fold_rows], ddof=1)),
        "mean_macro_f1": float(np.mean([row["macro_f1"] for row in fold_rows])),
    }
    return summary, fold_rows


def _aggregate_with_metadata(
    dataset: FeatureDataset,
    test_index: np.ndarray,
    score: np.ndarray,
    group_field: str,
    threshold: float,
) -> list[dict[str, Any]]:
    aggregated = aggregate_binary_scores(
        dataset.metadata[group_field][test_index], dataset.y[test_index], score, threshold
    )
    lookup: dict[str, int] = {}
    for local_position, global_index in enumerate(test_index):
        lookup.setdefault(str(dataset.metadata[group_field][global_index]), local_position)
    rows: list[dict[str, Any]] = []
    for row in aggregated:
        local = lookup[row["group_id"]]
        global_index = int(test_index[local])
        rows.append(
            {
                **row,
                "participant_id": str(dataset.metadata["participant_id"][global_index]),
                "hand": str(dataset.metadata["hand"][global_index]),
                "shape": str(dataset.metadata["shape"][global_index]),
                "size_mm": str(dataset.metadata["size_mm"][global_index]),
                "grip": str(dataset.metadata["grip"][global_index]),
                "condition_key": str(dataset.metadata["condition_key"][global_index]),
            }
        )
    return rows


def run_experiment(
    feature_path: Path,
    config_path: Path,
    output_dir: Path,
    outer_limit: int | None,
    selected_models: set[str] | None,
) -> None:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    task = config["task"]
    validation = config["validation"]
    threshold = float(config["aggregation"]["decision_threshold"])
    random_seed = int(config["random_seed"])
    dataset = load_task_dataset(
        feature_path,
        include_shapes=set(task["include_shapes"]),
        include_segmentation_status=set(task["include_segmentation_status"]),
        negative_label=task["negative_label"],
        positive_label=task["positive_label"],
    )
    splits = outer_loso_splits(dataset.metadata["participant_id"])
    if outer_limit is not None:
        splits = splits[:outer_limit]
    model_grid = {
        name: candidates
        for name, candidates in config["models"].items()
        if selected_models is None or name in selected_models
    }
    if not model_grid:
        raise ValueError("No models selected")
    subsample_config = config.get("training_subsample", {})

    output_dir.mkdir(parents=True, exist_ok=True)
    inner_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    cycle_rows: list[dict[str, Any]] = []
    file_rows: list[dict[str, Any]] = []
    participant_rows: list[dict[str, Any]] = []
    window_path = output_dir / "window_predictions.csv.gz"
    window_fields = [
        "outer_fold", "test_participant", "model", "window_id", "segment_id", "file_id",
        "y_true", "positive_score", "y_pred", "grip", "segmentation_status",
    ]
    with gzip.open(window_path, "wt", encoding="utf-8-sig", newline="") as compressed:
        window_writer = csv.DictWriter(compressed, fieldnames=window_fields)
        window_writer.writeheader()
        for outer_fold, (test_participant, train_index, test_index) in enumerate(splits, start=1):
            train_participants = sorted(set(str(value) for value in dataset.metadata["participant_id"][train_index]))
            fold_rows.append(
                {
                    "outer_fold": outer_fold,
                    "test_participant": test_participant,
                    "train_participants": ",".join(train_participants),
                    "train_window_count": len(train_index),
                    "test_window_count": len(test_index),
                    "train_file_count": len(set(dataset.metadata["file_id"][train_index])),
                    "test_file_count": len(set(dataset.metadata["file_id"][test_index])),
                }
            )
            for model_name, candidates in model_grid.items():
                model_subsample = subsample_config.get(model_name)
                max_windows_per_participant_class = (
                    int(model_subsample["max_windows_per_participant_class"])
                    if model_subsample
                    else None
                )
                candidate_results: list[tuple[dict[str, Any], dict[str, float]]] = []
                for candidate_number, parameters in enumerate(candidates, start=1):
                    summary, candidate_fold_rows = _inner_score_candidate(
                        dataset,
                        train_index,
                        model_name,
                        parameters,
                        int(validation["inner_splits"]),
                        threshold,
                        random_seed,
                        max_windows_per_participant_class,
                    )
                    candidate_results.append((parameters, summary))
                    for row in candidate_fold_rows:
                        inner_rows.append(
                            {
                                "outer_fold": outer_fold,
                                "test_participant": test_participant,
                                "model": model_name,
                                "candidate_number": candidate_number,
                                "parameters": json_parameters(parameters),
                                **row,
                            }
                        )
                best_parameters, best_inner = max(
                    candidate_results,
                    key=lambda item: (
                        item[1]["mean_balanced_accuracy"],
                        item[1]["mean_macro_f1"],
                        -len(json_parameters(item[0])),
                    ),
                )
                fit_index = train_index
                if max_windows_per_participant_class is not None:
                    fit_index = deterministic_group_subsample(
                        train_index,
                        dataset.metadata["participant_id"],
                        dataset.y,
                        max_windows_per_participant_class,
                    )
                pipeline = build_pipeline(model_name, best_parameters, random_seed)
                pipeline.fit(dataset.x[fit_index], dataset.y[fit_index])
                score = positive_scores(pipeline, dataset.x[test_index])
                predicted = (score >= threshold).astype(np.int8)
                for position, global_index in enumerate(test_index):
                    window_writer.writerow(
                        {
                            "outer_fold": outer_fold,
                            "test_participant": test_participant,
                            "model": model_name,
                            "window_id": dataset.metadata["window_id"][global_index],
                            "segment_id": dataset.metadata["segment_id"][global_index],
                            "file_id": dataset.metadata["file_id"][global_index],
                            "y_true": int(dataset.y[global_index]),
                            "positive_score": float(score[position]),
                            "y_pred": int(predicted[position]),
                            "grip": dataset.metadata["grip"][global_index],
                            "segmentation_status": dataset.metadata["segmentation_status"][global_index],
                        }
                    )
                cycle_predictions = _aggregate_with_metadata(
                    dataset, test_index, score, "segment_id", threshold
                )
                file_predictions = _aggregate_with_metadata(
                    dataset, test_index, score, "file_id", threshold
                )
                for level, predictions, destination in (
                    ("cycle", cycle_predictions, cycle_rows),
                    ("file", file_predictions, file_rows),
                ):
                    for row in predictions:
                        destination.append(
                            {
                                "outer_fold": outer_fold,
                                "test_participant": test_participant,
                                "model": model_name,
                                "level": level,
                                "negative_label": dataset.negative_label,
                                "positive_label": dataset.positive_label,
                                **row,
                            }
                        )
                for level, predictions in (
                    ("window", [
                        {"y_true": int(value), "y_pred": int(prediction)}
                        for value, prediction in zip(dataset.y[test_index], predicted, strict=True)
                    ]),
                    ("cycle", cycle_predictions),
                    ("file", file_predictions),
                ):
                    metrics = classification_metrics(
                        [row["y_true"] for row in predictions], [row["y_pred"] for row in predictions]
                    )
                    participant_rows.append(
                        {
                            "outer_fold": outer_fold,
                            "participant_id": test_participant,
                            "model": model_name,
                            "level": level,
                            "selected_parameters": json_parameters(best_parameters),
                            "inner_file_balanced_accuracy": best_inner["mean_balanced_accuracy"],
                            "accuracy": metrics["accuracy"],
                            "balanced_accuracy": metrics["balanced_accuracy"],
                            "macro_f1": metrics["macro_f1"],
                            "sample_count": metrics["sample_count"],
                            "confusion_matrix": json.dumps(metrics["confusion_matrix"], separators=(",", ":")),
                        }
                    )
                print(
                    f"outer {outer_fold}/{len(splits)} {test_participant} {model_name}: "
                    f"file_bacc={participant_rows[-1]['balanced_accuracy']:.4f} "
                    f"params={json_parameters(best_parameters)}"
                )

    _write_csv(output_dir / "outer_folds.csv", fold_rows)
    _write_csv(output_dir / "inner_cv_results.csv", inner_rows)
    _write_csv(output_dir / "cycle_predictions.csv", cycle_rows)
    _write_csv(output_dir / "file_predictions.csv", file_rows)
    _write_csv(output_dir / "participant_metrics.csv", participant_rows)

    overall: dict[str, Any] = {}
    bootstrap_config = config["bootstrap"]
    for model_name in model_grid:
        overall[model_name] = {}
        for level in ("window", "cycle", "file"):
            selected = [
                row for row in participant_rows if row["model"] == model_name and row["level"] == level
            ]
            if not selected:
                continue
            level_result: dict[str, Any] = {}
            for metric_name in ("accuracy", "balanced_accuracy", "macro_f1"):
                level_result[metric_name] = bootstrap_mean_interval(
                    [float(row[metric_name]) for row in selected],
                    random_seed=random_seed,
                    resamples=int(bootstrap_config["resamples"]),
                    confidence_level=float(bootstrap_config["confidence_level"]),
                )
            if level == "file":
                predictions = [row for row in file_rows if row["model"] == model_name]
                level_result["pooled_confusion_matrix"] = classification_metrics(
                    [int(row["y_true"]) for row in predictions],
                    [int(row["y_pred"]) for row in predictions],
                )["confusion_matrix"]
            overall[model_name][level] = level_result

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_file": str(feature_path),
        "feature_file_sha256": hashlib.sha256(feature_path.read_bytes()).hexdigest(),
        "config": str(config_path),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "task": task,
        "random_seed": random_seed,
        "outer_fold_count": len(splits),
        "models": list(model_grid),
        "training_subsample": subsample_config,
        "window_count": len(dataset.y),
        "file_count": len(set(dataset.metadata["file_id"])),
        "participant_count": len(set(dataset.metadata["participant_id"])),
        "window_class_counts": {
            dataset.negative_label: int(np.sum(dataset.y == 0)),
            dataset.positive_label: int(np.sum(dataset.y == 1)),
        },
        "overall_participant_mean_metrics": overall,
        "output_hashes": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                window_path,
                output_dir / "outer_folds.csv",
                output_dir / "inner_cv_results.csv",
                output_dir / "cycle_predictions.csv",
                output_dir / "file_predictions.csv",
                output_dir / "participant_metrics.csv",
            )
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in summary.items() if key != "overall_participant_mean_metrics"}, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run nested participant-independent grip baselines.")
    parser.add_argument("--features", type=Path, default=Path("artifacts/features/features_500ms_50pct_overlap.csv"))
    parser.add_argument("--config", type=Path, default=Path("configs/modeling_grip_baselines.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/modeling/grip_baselines"))
    parser.add_argument("--outer-limit", type=int)
    parser.add_argument("--models", nargs="+")
    args = parser.parse_args()
    run_experiment(
        args.features,
        args.config,
        args.output_dir,
        args.outer_limit,
        set(args.models) if args.models else None,
    )


if __name__ == "__main__":
    main()
