from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .batch_qc import load_config as load_preprocessing_config
from .cnn_data import fit_channel_normalization, load_shape_window_index, materialize_windows
from .cnn_models import ShapeVariantModel
from .run_shape_cnn import _aggregate_probabilities, _metrics
from .run_shape_within_participant_cv import SIZE_TO_INDEX, _loader, _predict, _seed


SHAPE_NAMES = ("cuboid", "cylinder", "sphere")


def _balanced_shape_test_folds(
    shape_labels: np.ndarray,
    size_labels: np.ndarray,
    seed: int,
    fold_count: int = 5,
) -> list[np.ndarray]:
    """Create file-level folds while spreading each shape and size across folds."""
    if len(shape_labels) != len(size_labels):
        raise ValueError("shape_labels and size_labels must have equal length")
    if len(shape_labels) < fold_count:
        raise ValueError("Each participant-hand group must contain at least fold_count files")
    unique_shapes = np.unique(shape_labels)
    if any(np.count_nonzero(shape_labels == value) < 2 for value in unique_shapes):
        raise ValueError("Each shape needs at least two files so it remains in every training split")

    rng = np.random.default_rng(seed)
    folds: list[list[int]] = [[] for _ in range(fold_count)]
    shape_counts = np.zeros((fold_count, int(shape_labels.max()) + 1), dtype=np.int64)
    size_counts = np.zeros((fold_count, int(size_labels.max()) + 1), dtype=np.int64)
    for shape_value in rng.permutation(unique_shapes):
        members = rng.permutation(np.where(shape_labels == shape_value)[0])
        for member in members:
            priorities = rng.random(fold_count)
            selected_fold = min(
                range(fold_count),
                key=lambda fold: (
                    shape_counts[fold, shape_value],
                    size_counts[fold, size_labels[member]],
                    len(folds[fold]),
                    priorities[fold],
                ),
            )
            folds[selected_fold].append(int(member))
            shape_counts[selected_fold, shape_value] += 1
            size_counts[selected_fold, size_labels[member]] += 1

    result = [np.asarray(sorted(fold), dtype=np.int64) for fold in folds]
    concatenated = np.concatenate(result)
    if len(concatenated) != len(shape_labels) or len(np.unique(concatenated)) != len(shape_labels):
        raise ValueError("Participant-hand folds must cover every file exactly once")
    all_positions = np.arange(len(shape_labels), dtype=np.int64)
    for test_positions in result:
        fit_positions = np.setdiff1d(all_positions, test_positions, assume_unique=True)
        if set(np.unique(shape_labels[fit_positions])) != set(unique_shapes):
            raise ValueError("Every training split must retain all shape classes")
    return result


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Participant-hand-specific file-level shape CNN evaluation")
    parser.add_argument(
        "--output-root", type=Path,
        default=Path("artifacts/modeling/shape_cnn_within_participant_hand_80_20"),
    )
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--segments", type=Path, default=Path("artifacts/segmentation/segments.csv"))
    parser.add_argument(
        "--preprocessing-config", type=Path, default=Path("configs/preprocessing.json")
    )
    parser.add_argument(
        "--unnamed-logical-channels", type=int, nargs=4,
        help=(
            "Allow unnamed HDF5 channels only when their logical channel numbers exactly match "
            "these four values in EDC/FCR/FDS/FCU order."
        ),
    )
    parser.add_argument("--seed", type=int, default=20260829)
    parser.add_argument("--group-limit", type=int)
    parser.add_argument(
        "--participant", action="append",
        help="Only run the selected participant ID; may be supplied more than once.",
    )
    parser.add_argument(
        "--hand", action="append", choices=("L", "R"),
        help="Only run the selected hand; may be supplied more than once.",
    )
    parser.add_argument("--fold-count", type=int, default=5)
    parser.add_argument(
        "--selected-fold", type=int,
        help="Run only this 1-based fold, retaining the fold-count partition.",
    )
    parser.add_argument(
        "--save-checkpoints", action="store_true",
        help="Save model weights and training normalization for each executed fold.",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--variant", choices=("ordinary", "size_embedding"), default="size_embedding")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires CUDA")

    _seed(args.seed)
    device = torch.device("cuda")
    _, preprocessing = load_preprocessing_config(args.preprocessing_config)
    records = load_shape_window_index(
        args.segments, preprocessing.sampling_rate_hz,
        0.5, 0.25, "SPH", SHAPE_NAMES, {"pass", "warning"}, None,
    )
    all_indices = np.arange(len(records), dtype=np.int64)
    print(f"materializing {len(records)} windows", flush=True)
    raw, _ = materialize_windows(
        args.project_root, records, all_indices, args.preprocessing_config,
        ("EDC", "FCR", "FDS", "FCU"), True,
        tuple(args.unnamed_logical_channels) if args.unnamed_logical_channels else None,
    )
    shape_y = np.asarray([SHAPE_NAMES.index(record.shape) for record in records], dtype=np.int64)
    size_y = np.asarray([SIZE_TO_INDEX[record.size_mm] for record in records], dtype=np.int64)

    file_windows: dict[str, list[int]] = defaultdict(list)
    file_metadata: dict[str, tuple[str, str, int, int]] = {}
    for index, record in enumerate(records):
        file_windows[record.file_id].append(index)
        file_metadata[record.file_id] = (
            record.participant_id, record.hand,
            SHAPE_NAMES.index(record.shape), SIZE_TO_INDEX[record.size_mm],
        )
    all_groups = sorted({(value[0], value[1]) for value in file_metadata.values()})
    group_positions = {group: position for position, group in enumerate(all_groups)}
    groups = all_groups
    if args.participant:
        selected_participants = set(args.participant)
        missing = selected_participants - {participant for participant, _ in all_groups}
        if missing:
            raise ValueError(f"Unknown participant IDs: {sorted(missing)}")
        groups = [group for group in groups if group[0] in selected_participants]
    if args.hand:
        selected_hands = set(args.hand)
        groups = [group for group in groups if group[1] in selected_hands]
    if args.group_limit is not None:
        groups = groups[: args.group_limit]
    if not groups:
        raise ValueError("No participant-hand groups matched the requested filters")
    if args.selected_fold is not None and not 1 <= args.selected_fold <= args.fold_count:
        raise ValueError("selected-fold must be between 1 and fold-count")

    args.output_root.mkdir(parents=True, exist_ok=True)
    checkpoint_root = args.output_root / "checkpoints"
    if args.save_checkpoints:
        checkpoint_root.mkdir(parents=True, exist_ok=True)
    fold_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    for participant, hand in groups:
        group_position = group_positions[(participant, hand)]
        group_files = sorted(
            file_id for file_id, value in file_metadata.items()
            if value[0] == participant and value[1] == hand
        )
        group_shapes = np.asarray([file_metadata[file_id][2] for file_id in group_files], dtype=np.int64)
        group_sizes = np.asarray([file_metadata[file_id][3] for file_id in group_files], dtype=np.int64)
        test_folds = _balanced_shape_test_folds(
            group_shapes, group_sizes, args.seed + group_position, args.fold_count
        )
        all_file_positions = np.arange(len(group_files), dtype=np.int64)
        for fold, test_positions in enumerate(test_folds, 1):
            if args.selected_fold is not None and fold != args.selected_fold:
                continue
            fit_positions = np.setdiff1d(all_file_positions, test_positions, assume_unique=True)
            _seed(args.seed + group_position * 100 + fold)
            fit_files = set(np.asarray(group_files)[fit_positions])
            test_files = set(np.asarray(group_files)[test_positions])

            def windows(file_ids: set[str]) -> np.ndarray:
                return np.asarray(
                    [index for file_id in sorted(file_ids) for index in file_windows[file_id]],
                    dtype=np.int64,
                )

            fit_idx = windows(fit_files)
            test_idx = windows(test_files)
            mean, std = fit_channel_normalization(raw[fit_idx])
            fit_loader = _loader(raw, fit_idx, mean, std, size_y, shape_y, True)
            test_loader = _loader(raw, test_idx, mean, std, size_y, shape_y, False)
            model = ShapeVariantModel(args.variant).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            criterion = nn.CrossEntropyLoss()
            scaler = torch.amp.GradScaler("cuda")
            for _ in range(args.epochs):
                model.train()
                for batch_raw, batch_size, batch_shape in fit_loader:
                    batch_raw = batch_raw.to(device)
                    batch_size = batch_size.to(device)
                    batch_shape = batch_shape.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.float16):
                        logits, _ = model(batch_raw, batch_size)
                        loss = criterion(logits, batch_shape)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    scaler.step(optimizer)
                    scaler.update()
            fit_eval_loader = _loader(raw, fit_idx, mean, std, size_y, shape_y, False)
            fit_probability = _predict(model, fit_eval_loader, device)
            fit_truth, fit_predicted, _ = _aggregate_probabilities(
                records, fit_idx, fit_probability, "file_id"
            )
            fit_result = _metrics(fit_truth, fit_predicted, 3)
            probability = _predict(model, test_loader, device)
            truth, predicted, rows = _aggregate_probabilities(records, test_idx, probability, "file_id")
            result = _metrics(truth, predicted, 3)
            if args.save_checkpoints:
                checkpoint_path = checkpoint_root / f"{participant}_{hand}_fold_{fold}.pt"
                torch.save({
                    "state_dict": model.state_dict(),
                    "participant": participant,
                    "hand": hand,
                    "fold": fold,
                    "partition_fold_count": args.fold_count,
                    "epochs": args.epochs,
                    "seed": args.seed,
                    "variant": args.variant,
                    "shape_names": SHAPE_NAMES,
                    "size_to_index": SIZE_TO_INDEX,
                    "channel_mean": mean,
                    "channel_std": std,
                    "fit_files": sorted(fit_files),
                    "test_files": sorted(test_files),
                }, checkpoint_path)
            fold_rows.append({
                "participant": participant, "hand": hand, "fold": fold,
                "fit_files": len(fit_files), "test_files": len(test_files),
                "epochs": args.epochs,
                "train_accuracy": fit_result["accuracy"],
                "train_macro_f1": fit_result["macro_f1"],
                "train_balanced_accuracy": fit_result["balanced_accuracy"],
                "accuracy": result["accuracy"],
                "macro_f1": result["macro_f1"],
                "balanced_accuracy": result["balanced_accuracy"],
                "accuracy_gap": fit_result["accuracy"] - result["accuracy"],
                "macro_f1_gap": fit_result["macro_f1"] - result["macro_f1"],
            })
            prediction_rows.extend({
                "participant": participant, "hand": hand, "fold": fold, **row,
            } for row in rows)
            _write_rows(args.output_root / "fold_metrics.csv", fold_rows)
            _write_rows(args.output_root / "file_predictions.csv", prediction_rows)
            print(
                f"{participant}-{hand} fold {fold}/{args.fold_count}: "
                f"acc={result['accuracy']:.4f} macro={result['macro_f1']:.4f}", flush=True,
            )
            del (
                model, optimizer, scaler, fit_loader, fit_eval_loader, test_loader,
                fit_probability, probability,
            )
            torch.cuda.empty_cache()

    if len({row["group_id"] for row in prediction_rows}) != len(prediction_rows):
        raise ValueError("Each file must appear exactly once in test predictions")

    def aggregate_by(fields: tuple[str, ...]) -> list[dict[str, object]]:
        keys = sorted({tuple(str(row[field]) for field in fields) for row in prediction_rows})
        output: list[dict[str, object]] = []
        for key in keys:
            selected = [
                row for row in prediction_rows
                if tuple(str(row[field]) for field in fields) == key
            ]
            truth = np.asarray([int(row["y_true"]) for row in selected])
            predicted = np.asarray([int(row["y_pred"]) for row in selected])
            output.append({
                **dict(zip(fields, key)), "file_count": len(selected),
                **_metrics(truth, predicted, 3),
            })
        return output

    group_rows = aggregate_by(("participant", "hand"))
    participant_rows = aggregate_by(("participant",))
    hand_rows = aggregate_by(("hand",))
    _write_rows(args.output_root / "participant_hand_metrics.csv", group_rows)
    _write_rows(args.output_root / "participant_metrics.csv", participant_rows)
    _write_rows(args.output_root / "hand_metrics.csv", hand_rows)
    all_truth = np.asarray([int(row["y_true"]) for row in prediction_rows])
    all_predicted = np.asarray([int(row["y_pred"]) for row in prediction_rows])
    pooled = _metrics(all_truth, all_predicted, 3)
    total_fit_files = sum(int(row["fit_files"]) for row in fold_rows)
    weighted_train = {
        metric: float(sum(float(row[f"train_{metric}"]) * int(row["fit_files"]) for row in fold_rows) / total_fit_files)
        for metric in ("accuracy", "macro_f1", "balanced_accuracy")
    }
    summary = {
        "evaluation": (
            "within_participant_hand_single_file_split"
            if args.selected_fold is not None
            else "within_participant_hand_file_level_5fold_cv"
        ),
        "variant": args.variant,
        "outer_development_fraction": 0.8,
        "outer_test_fraction": 0.2,
        "participant_count": len({participant for participant, _ in groups}),
        "participant_hand_group_count": len(groups),
        "file_count": len(prediction_rows),
        "fold_count": args.fold_count,
        "partition_fold_count": args.fold_count,
        "executed_fold_count": 1 if args.selected_fold is not None else args.fold_count,
        "selected_fold": args.selected_fold,
        "epochs": args.epochs,
        "participant_hand_mean_accuracy": float(np.mean([row["accuracy"] for row in group_rows])),
        "participant_hand_mean_macro_f1": float(np.mean([row["macro_f1"] for row in group_rows])),
        "participant_hand_mean_balanced_accuracy": float(
            np.mean([row["balanced_accuracy"] for row in group_rows])
        ),
        "weighted_training_file_metrics": weighted_train,
        "training_test_gap": {
            metric: weighted_train[metric] - float(pooled[metric])
            for metric in ("accuracy", "macro_f1", "balanced_accuracy")
        },
        "hand_results": hand_rows,
        "pooled": pooled,
        "seed": args.seed,
    }
    (args.output_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
