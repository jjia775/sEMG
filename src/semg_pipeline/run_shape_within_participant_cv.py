from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .batch_qc import load_config as load_preprocessing_config
from .cnn_data import fit_channel_normalization, load_shape_window_index, materialize_windows
from .cnn_models import ShapeVariantModel
from .run_shape_cnn import _aggregate_probabilities, _metrics


SIZE_TO_INDEX = {size: index for index, size in enumerate((30, 40, 50, 60, 70, 80))}


def _seed(value: int) -> None:
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


def _condition_balanced_test_folds(labels: np.ndarray, seed: int, fold_count: int = 5) -> list[np.ndarray]:
    """Assign each file once while separating members of the same shape-size condition."""
    rng = np.random.default_rng(seed)
    folds: list[list[int]] = [[] for _ in range(fold_count)]
    condition_order = rng.permutation(np.unique(labels))
    for condition in condition_order:
        members = rng.permutation(np.where(labels == condition)[0]).tolist()
        used_folds: set[int] = set()
        for member in members:
            candidates = [fold for fold in range(fold_count) if fold not in used_folds]
            if not candidates:
                candidates = list(range(fold_count))
            selected_fold = min(candidates, key=lambda fold: (len(folds[fold]), fold))
            folds[selected_fold].append(int(member))
            used_folds.add(selected_fold)
    return [np.asarray(sorted(fold), dtype=np.int64) for fold in folds]


def _loader(
    raw: np.ndarray,
    selected: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    size_y: np.ndarray,
    shape_y: np.ndarray,
    shuffle: bool,
) -> DataLoader:
    normalized = ((raw[selected] - mean[None, :, None]) / std[None, :, None]).astype(np.float32)
    dataset = TensorDataset(
        torch.from_numpy(normalized),
        torch.from_numpy(size_y[selected]),
        torch.from_numpy(shape_y[selected]),
    )
    return DataLoader(dataset, batch_size=128, shuffle=shuffle, pin_memory=True)


@torch.no_grad()
def _predict(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    output = []
    for raw, size, _ in loader:
        logits, _ = model(raw.to(device), size.to(device))
        output.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Within-participant file-level 5-fold shape CNN diagnostic")
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/modeling/shape_cnn_within_participant_80_20"))
    parser.add_argument("--seed", type=int, default=20260829)
    parser.add_argument("--participant-limit", type=int)
    parser.add_argument("--variant", choices=("size_embedding", "size_specific_heads"), default="size_embedding")
    args = parser.parse_args()

    _seed(args.seed)
    device = torch.device("cuda")
    _, preprocessing = load_preprocessing_config(Path("configs/preprocessing.json"))
    records = load_shape_window_index(
        Path("artifacts/segmentation/segments.csv"),
        preprocessing.sampling_rate_hz,
        0.5,
        0.25,
        "SPH",
        ("cuboid", "cylinder", "sphere"),
        {"pass", "warning"},
        None,
    )
    all_indices = np.arange(len(records), dtype=np.int64)
    print(f"materializing {len(records)} windows")
    raw, _ = materialize_windows(
        Path("."), records, all_indices, Path("configs/preprocessing.json"),
        ("EDC", "FCR", "FDS", "FCU"), True,
    )
    shape_names = ("cuboid", "cylinder", "sphere")
    shape_y = np.asarray([shape_names.index(record.shape) for record in records], dtype=np.int64)
    size_y = np.asarray([SIZE_TO_INDEX[record.size_mm] for record in records], dtype=np.int64)

    file_windows: dict[str, list[int]] = defaultdict(list)
    file_metadata = {}
    for index, record in enumerate(records):
        file_windows[record.file_id].append(index)
        file_metadata[record.file_id] = (
            record.participant_id,
            shape_names.index(record.shape),
            SIZE_TO_INDEX[record.size_mm],
        )
    participants = sorted({record.participant_id for record in records})
    if args.participant_limit is not None:
        participants = participants[: args.participant_limit]

    args.output_root.mkdir(parents=True, exist_ok=True)
    fold_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    for participant_position, participant in enumerate(participants):
        participant_files = sorted(file_id for file_id, value in file_metadata.items() if value[0] == participant)
        participant_labels = np.asarray(
            [file_metadata[file_id][1] * 6 + file_metadata[file_id][2] for file_id in participant_files]
        )
        test_folds = _condition_balanced_test_folds(participant_labels, args.seed + participant_position)
        all_file_positions = np.arange(len(participant_files), dtype=np.int64)
        for fold, test_positions in enumerate(test_folds, 1):
            development_positions = np.setdiff1d(all_file_positions, test_positions, assume_unique=True)
            fold_seed = args.seed + participant_position * 100 + fold
            _seed(fold_seed)
            development_files = np.asarray(participant_files)[development_positions]
            fit_files = set(development_files)
            test_files = set(np.asarray(participant_files)[test_positions])

            def windows(file_ids: set[str]) -> np.ndarray:
                return np.asarray([index for file_id in sorted(file_ids) for index in file_windows[file_id]], dtype=np.int64)

            fit_idx = windows(fit_files)
            test_idx = windows(test_files)
            mean, std = fit_channel_normalization(raw[fit_idx])
            fit_loader = _loader(raw, fit_idx, mean, std, size_y, shape_y, True)
            test_loader = _loader(raw, test_idx, mean, std, size_y, shape_y, False)

            model = ShapeVariantModel(args.variant).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            criterion = nn.CrossEntropyLoss()
            scaler = torch.amp.GradScaler("cuda")
            for epoch in range(1, 21):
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
            probability = _predict(model, test_loader, device)
            truth, predicted, rows = _aggregate_probabilities(records, test_idx, probability, "file_id")
            result = _metrics(truth, predicted, 3)
            fold_rows.append(
                {
                    "participant": participant,
                    "fold": fold,
                    "fit_files": len(fit_files),
                    "validation_files": 0,
                    "test_files": len(test_files),
                    "epochs": epoch,
                    "accuracy": result["accuracy"],
                    "macro_f1": result["macro_f1"],
                    "balanced_accuracy": result["balanced_accuracy"],
                }
            )
            prediction_rows.extend({"participant": participant, "fold": fold, **row} for row in rows)
            print(
                f"{participant} fold {fold}: accuracy={result['accuracy']:.4f} "
                f"macro_f1={result['macro_f1']:.4f} bacc={result['balanced_accuracy']:.4f}"
            )
            del model, fit_loader, test_loader
            torch.cuda.empty_cache()

    if len({row["group_id"] for row in prediction_rows}) != len(prediction_rows):
        raise ValueError("Each file must appear exactly once in outer test predictions")
    with (args.output_root / "fold_metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fold_rows[0]))
        writer.writeheader()
        writer.writerows(fold_rows)
    with (args.output_root / "file_predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(prediction_rows[0]))
        writer.writeheader()
        writer.writerows(prediction_rows)

    participant_rows = []
    for participant in participants:
        selected = [row for row in prediction_rows if row["participant"] == participant]
        truth = np.asarray([int(row["y_true"]) for row in selected])
        predicted = np.asarray([int(row["y_pred"]) for row in selected])
        result = _metrics(truth, predicted, 3)
        participant_rows.append(
            {
                "participant": participant,
                "file_count": len(selected),
                "accuracy": result["accuracy"],
                "macro_f1": result["macro_f1"],
                "balanced_accuracy": result["balanced_accuracy"],
            }
        )
    with (args.output_root / "participant_metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(participant_rows[0]))
        writer.writeheader()
        writer.writerows(participant_rows)

    all_truth = np.asarray([int(row["y_true"]) for row in prediction_rows])
    all_predicted = np.asarray([int(row["y_pred"]) for row in prediction_rows])
    pooled = _metrics(all_truth, all_predicted, 3)
    summary = {
        "evaluation": "within_participant_file_level_5fold_cv",
        "variant": args.variant,
        "outer_development_fraction": 0.8,
        "outer_test_fraction": 0.2,
        "participant_count": len(participants),
        "file_count": len(prediction_rows),
        "participant_mean_accuracy": float(np.mean([row["accuracy"] for row in participant_rows])),
        "participant_mean_macro_f1": float(np.mean([row["macro_f1"] for row in participant_rows])),
        "participant_mean_balanced_accuracy": float(np.mean([row["balanced_accuracy"] for row in participant_rows])),
        "pooled": pooled,
        "seed": args.seed,
    }
    (args.output_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
