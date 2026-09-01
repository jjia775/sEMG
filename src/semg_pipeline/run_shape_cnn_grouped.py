from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .batch_qc import load_config as load_preprocessing_config
from .cnn_data import (
    choose_validation_participants,
    fit_channel_normalization,
    load_shape_window_index,
    materialize_windows,
    participant_group_folds,
)
from .cnn_models import ShapeVariantModel
from .run_shape_cnn import _aggregate_probabilities, _metrics


VARIANTS = (
    "ordinary",
    "size_specific_heads",
    "size_specific_mixup",
    "tcn_mixup",
    "eegnet_mixup",
    "inceptiontime_mixup",
    "shared_size_residual_mixup",
)
SIZE_TO_INDEX = {size: index for index, size in enumerate((30, 40, 50, 60, 70, 80))}


def _seed(value: int) -> None:
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


def _loader(
    raw: np.ndarray,
    selected: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    sizes: np.ndarray,
    labels: np.ndarray,
    shuffle: bool,
) -> DataLoader:
    normalized = ((raw[selected] - mean[None, :, None]) / std[None, :, None]).astype(np.float32)
    return DataLoader(
        TensorDataset(torch.from_numpy(normalized), torch.from_numpy(sizes[selected]), torch.from_numpy(labels[selected])),
        batch_size=256,
        shuffle=shuffle,
        pin_memory=True,
    )


@torch.no_grad()
def _predict(model: ShapeVariantModel, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    output = []
    for raw, size, _ in loader:
        logits, _ = model(raw.to(device), size.to(device))
        output.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(output)


def _train_epoch(
    model: ShapeVariantModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    criterion: nn.Module,
    device: torch.device,
    mixup: bool,
) -> None:
    model.train()
    for raw, size, shape in loader:
        raw = raw.to(device)
        size = size.to(device)
        shape = shape.to(device)
        permutation = None
        mixing = None
        if mixup:
            permutation = torch.arange(len(raw), device=device)
            for size_value in torch.unique(size):
                members = torch.where(size == size_value)[0]
                permutation[members] = members[torch.randperm(len(members), device=device)]
            mixing = float(np.random.beta(0.2, 0.2))
            raw = mixing * raw + (1.0 - mixing) * raw[permutation]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits, _ = model(raw, size)
            if permutation is None:
                loss = criterion(logits, shape)
            else:
                loss = mixing * criterion(logits, shape) + (1.0 - mixing) * criterion(logits, shape[permutation])
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()


def main() -> None:
    parser = argparse.ArgumentParser(description="Shape CNN baselines on fixed 12-train/3-test participant folds")
    parser.add_argument("--split-config", type=Path, default=Path("configs/shape_grouped_12_train_3_test.json"))
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/modeling/shape_cnn_grouped_12_3"))
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--fold-limit", type=int)
    args = parser.parse_args()
    split_config = json.loads(args.split_config.read_text(encoding="utf-8"))
    seed = int(split_config["random_seed"])
    test_groups = [fold["test_participants"] for fold in split_config["folds"]]
    _seed(seed)
    device = torch.device("cuda")
    _, preprocessing = load_preprocessing_config(Path("configs/preprocessing.json"))
    records = load_shape_window_index(
        Path("artifacts/segmentation/segments.csv"), preprocessing.sampling_rate_hz,
        0.5, 0.25, "SPH", ("cuboid", "cylinder", "sphere"), {"pass", "warning"}, None,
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
    splits = participant_group_folds(records, test_groups)
    if args.fold_limit is not None:
        splits = splits[: args.fold_limit]
    criterion = nn.CrossEntropyLoss()
    args.output_root.mkdir(parents=True, exist_ok=True)

    for variant_position, variant in enumerate(args.variants):
        print(f"starting {variant}")
        output = args.output_root / variant
        output.mkdir(parents=True, exist_ok=True)
        fold_rows = []
        prediction_rows = []
        for fold_number, (test_group, outer_train, test_idx) in enumerate(splits, 1):
            fold_seed = seed + variant_position * 1000 + fold_number
            _seed(fold_seed)
            fit_idx, validation_idx, validation_participants = choose_validation_participants(
                records, outer_train, 3, seed + fold_number
            )
            selection_mean, selection_std = fit_channel_normalization(raw[fit_idx])
            fit_loader = _loader(raw, fit_idx, selection_mean, selection_std, size_y, shape_y, True)
            validation_loader = _loader(raw, validation_idx, selection_mean, selection_std, size_y, shape_y, False)
            selection_model = ShapeVariantModel(variant).to(device)
            optimizer = torch.optim.AdamW(selection_model.parameters(), lr=1e-3, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-5
            )
            scaler = torch.amp.GradScaler("cuda")
            best_score = -1.0
            best_epoch = 1
            stale = 0
            for epoch in range(1, 61):
                _train_epoch(
                    selection_model, fit_loader, optimizer, scaler, criterion, device,
                    mixup=variant.endswith("_mixup"),
                )
                validation_probability = _predict(selection_model, validation_loader, device)
                truth, predicted, _ = _aggregate_probabilities(
                    records, validation_idx, validation_probability, "file_id"
                )
                score = _metrics(truth, predicted, 3)["macro_f1"]
                scheduler.step(score)
                if score > best_score + 1e-8:
                    best_score = score
                    best_epoch = epoch
                    stale = 0
                else:
                    stale += 1
                if stale >= 10:
                    break

            _seed(fold_seed)
            full_mean, full_std = fit_channel_normalization(raw[outer_train])
            full_loader = _loader(raw, outer_train, full_mean, full_std, size_y, shape_y, True)
            test_loader = _loader(raw, test_idx, full_mean, full_std, size_y, shape_y, False)
            model = ShapeVariantModel(variant).to(device)
            final_optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            final_scaler = torch.amp.GradScaler("cuda")
            for _ in range(best_epoch):
                _train_epoch(
                    model, full_loader, final_optimizer, final_scaler, criterion, device,
                    mixup=variant.endswith("_mixup"),
                )
            probability = _predict(model, test_loader, device)
            truth, predicted, rows = _aggregate_probabilities(records, test_idx, probability, "file_id")
            result = _metrics(truth, predicted, 3)
            fold_rows.append(
                {
                    "fold": fold_number,
                    "test_group": test_group,
                    "validation_participants": ",".join(validation_participants),
                    "selected_epoch": best_epoch,
                    "best_validation_macro_f1": best_score,
                    "accuracy": result["accuracy"],
                    "macro_f1": result["macro_f1"],
                    "balanced_accuracy": result["balanced_accuracy"],
                }
            )
            prediction_rows.extend(
                {"fold": fold_number, "test_group": test_group, "participant": row["participant_id"], **row}
                for row in rows
            )
            torch.save(
                {"model_state": model.state_dict(), "variant": variant, "normalization_mean": full_mean, "normalization_std": full_std, "selected_epoch": best_epoch},
                output / f"fold_{fold_number:02d}.pt",
            )
            print(
                f"{variant} fold {fold_number}/{len(splits)} {test_group}: epoch={best_epoch} "
                f"accuracy={result['accuracy']:.4f} macro={result['macro_f1']:.4f} bacc={result['balanced_accuracy']:.4f}"
            )
            del selection_model, model, fit_loader, validation_loader, full_loader, test_loader
            torch.cuda.empty_cache()
        for filename, rows in (("fold_metrics.csv", fold_rows), ("file_predictions.csv", prediction_rows)):
            with (output / filename).open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        participant_rows = []
        for participant in sorted({row["participant"] for row in prediction_rows}):
            selected = [row for row in prediction_rows if row["participant"] == participant]
            result = _metrics(
                np.asarray([int(row["y_true"]) for row in selected]),
                np.asarray([int(row["y_pred"]) for row in selected]), 3,
            )
            participant_rows.append({"participant": participant, **result})
        with (output / "participant_metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(participant_rows[0]))
            writer.writeheader()
            writer.writerows(participant_rows)
        pooled = _metrics(
            np.asarray([int(row["y_true"]) for row in prediction_rows]),
            np.asarray([int(row["y_pred"]) for row in prediction_rows]), 3,
        )
        summary = {
            "protocol": split_config["protocol"],
            "variant": variant,
            "folds": len(splits),
            "file_count": len(prediction_rows),
            "fold_mean_accuracy": float(np.mean([row["accuracy"] for row in fold_rows])),
            "fold_mean_macro_f1": float(np.mean([row["macro_f1"] for row in fold_rows])),
            "fold_mean_balanced_accuracy": float(np.mean([row["balanced_accuracy"] for row in fold_rows])),
            "participant_mean_accuracy": float(np.mean([row["accuracy"] for row in participant_rows])),
            "participant_mean_macro_f1": float(np.mean([row["macro_f1"] for row in participant_rows])),
            "participant_mean_balanced_accuracy": float(np.mean([row["balanced_accuracy"] for row in participant_rows])),
            "pooled": pooled,
        }
        (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
