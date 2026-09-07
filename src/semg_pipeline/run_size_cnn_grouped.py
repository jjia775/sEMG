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
from .cnn_models import SmallCNNEncoder
from .size_regression import aggregate_predictions, regression_metrics


VARIANTS = ("huber", "huber_coral")


class SizeCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = SmallCNNEncoder(input_channels=4)
        width = self.encoder.output_dim
        self.regression_head = nn.Sequential(nn.Dropout(0.3), nn.Linear(width, 1))
        self.ordinal_head = nn.Sequential(nn.Dropout(0.3), nn.Linear(width, 5))

    def forward(self, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.encoder(raw)
        return self.regression_head(embedding).squeeze(1), self.ordinal_head(embedding)


def _seed(value: int) -> None:
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


def _loader(
    raw: np.ndarray, selected: np.ndarray, mean: np.ndarray, std: np.ndarray,
    targets: np.ndarray, shuffle: bool,
) -> DataLoader:
    normalized = ((raw[selected] - mean[None, :, None]) / std[None, :, None]).astype(np.float32)
    return DataLoader(
        TensorDataset(torch.from_numpy(normalized), torch.from_numpy(targets[selected].astype(np.float32))),
        batch_size=512, shuffle=shuffle, pin_memory=torch.cuda.is_available(),
    )


def _decode(regression_scaled: torch.Tensor, ordinal_logits: torch.Tensor, variant: str) -> torch.Tensor:
    regression_mm = regression_scaled * 25.0 + 55.0
    if variant == "huber":
        return regression_mm
    ordinal_mm = 30.0 + 10.0 * torch.sigmoid(ordinal_logits).sum(dim=1)
    return 0.5 * regression_mm + 0.5 * ordinal_mm


def _train_epoch(
    model: SizeCNN, loader: DataLoader, optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler, device: torch.device, variant: str,
) -> float:
    model.train()
    total = 0.0
    count = 0
    for raw, target_mm in loader:
        raw = raw.to(device, non_blocking=True)
        target_mm = target_mm.to(device, non_blocking=True)
        target_scaled = (target_mm - 55.0) / 25.0
        size_index = torch.round((target_mm - 30.0) / 10.0).long()
        ordinal_target = (size_index[:, None] > torch.arange(5, device=device)[None, :]).float()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            regression_scaled, ordinal_logits = model(raw)
            huber = nn.functional.smooth_l1_loss(regression_scaled, target_scaled, beta=0.4)
            if variant == "huber_coral":
                ordinal = nn.functional.binary_cross_entropy_with_logits(ordinal_logits, ordinal_target)
                loss = 0.5 * huber + 0.5 * ordinal
            else:
                loss = huber
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        total += float(loss.detach()) * len(raw)
        count += len(raw)
    return total / max(count, 1)


@torch.no_grad()
def _predict(model: SizeCNN, loader: DataLoader, device: torch.device, variant: str) -> np.ndarray:
    model.eval()
    output: list[np.ndarray] = []
    for raw, _ in loader:
        raw = raw.to(device, non_blocking=True)
        regression_scaled, ordinal_logits = model(raw)
        output.append(_decode(regression_scaled, ordinal_logits, variant).cpu().numpy())
    return np.clip(np.concatenate(output), 30.0, 80.0)


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="CNN size regression on fixed participant-grouped 5-fold splits")
    parser.add_argument("--split-config", type=Path, default=Path("configs/shape_grouped_12_train_3_test.json"))
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/modeling/size_cnn_grouped_12_3"))
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--max-epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--fold-limit", type=int)
    args = parser.parse_args()

    split_config = json.loads(args.split_config.read_text(encoding="utf-8"))
    seed = int(split_config["random_seed"])
    test_groups = [fold["test_participants"] for fold in split_config["folds"]]
    _seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)
    _, preprocessing = load_preprocessing_config(Path("configs/preprocessing.json"))
    records = load_shape_window_index(
        Path("artifacts/segmentation/segments.csv"), preprocessing.sampling_rate_hz,
        0.5, 0.25, "SPH", ("cuboid", "cylinder", "sphere"), {"pass", "warning"}, None,
    )
    all_indices = np.arange(len(records), dtype=np.int64)
    print(f"materializing {len(records)} windows", flush=True)
    raw, _ = materialize_windows(
        Path("."), records, all_indices, Path("configs/preprocessing.json"),
        ("EDC", "FCR", "FDS", "FCU"), True,
    )
    targets = np.asarray([record.size_mm for record in records], dtype=np.float32)
    file_ids = np.asarray([record.file_id for record in records], dtype=object)
    splits = participant_group_folds(records, test_groups)
    if args.fold_limit is not None:
        splits = splits[:args.fold_limit]

    args.output_root.mkdir(parents=True, exist_ok=True)
    for variant_position, variant in enumerate(args.variants):
        output = args.output_root / variant
        output.mkdir(parents=True, exist_ok=True)
        fold_rows: list[dict[str, object]] = []
        prediction_rows: list[dict[str, object]] = []
        print(f"starting {variant}", flush=True)
        for fold_number, (test_group, outer_train, test_idx) in enumerate(splits, 1):
            fold_seed = seed + variant_position * 1000 + fold_number
            _seed(fold_seed)
            fit_idx, validation_idx, validation_participants = choose_validation_participants(
                records, outer_train, 3, seed + fold_number
            )
            selection_mean, selection_std = fit_channel_normalization(raw[fit_idx])
            fit_loader = _loader(raw, fit_idx, selection_mean, selection_std, targets, True)
            validation_loader = _loader(raw, validation_idx, selection_mean, selection_std, targets, False)
            model = SizeCNN().to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-5)
            scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
            best_mae = float("inf")
            best_epoch = 1
            stale = 0
            for epoch in range(1, args.max_epochs + 1):
                _train_epoch(model, fit_loader, optimizer, scaler, device, variant)
                validation_prediction = _predict(model, validation_loader, device, variant)
                truth, estimate, _ = aggregate_predictions(file_ids[validation_idx], targets[validation_idx], validation_prediction)
                validation_mae = float(regression_metrics(truth, estimate)["mae_mm"])
                scheduler.step(validation_mae)
                if validation_mae < best_mae - 1e-6:
                    best_mae = validation_mae
                    best_epoch = epoch
                    stale = 0
                else:
                    stale += 1
                if stale >= args.patience:
                    break

            _seed(fold_seed)
            full_mean, full_std = fit_channel_normalization(raw[outer_train])
            full_loader = _loader(raw, outer_train, full_mean, full_std, targets, True)
            test_loader = _loader(raw, test_idx, full_mean, full_std, targets, False)
            final_model = SizeCNN().to(device)
            final_optimizer = torch.optim.AdamW(final_model.parameters(), lr=1e-3, weight_decay=1e-4)
            final_scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
            for _ in range(best_epoch):
                _train_epoch(final_model, full_loader, final_optimizer, final_scaler, device, variant)
            prediction = _predict(final_model, test_loader, device, variant)
            truth, estimate, rows = aggregate_predictions(file_ids[test_idx], targets[test_idx], prediction)
            result = regression_metrics(truth, estimate)
            fold_rows.append({
                "fold": fold_number, "test_group": test_group,
                "validation_participants": ",".join(validation_participants),
                "selected_epoch": best_epoch, "best_validation_mae_mm": best_mae,
                **{key: value for key, value in result.items() if key != "rounded_confusion"},
            })
            file_to_record = {records[index].file_id: records[index] for index in test_idx}
            prediction_rows.extend({
                "fold": fold_number, "test_group": test_group,
                "participant": file_to_record[str(row["group_id"])].participant_id,
                "shape": file_to_record[str(row["group_id"])].shape,
                "file_id": row.pop("group_id"), **row,
            } for row in rows)
            torch.save({
                "model_state": final_model.state_dict(), "variant": variant,
                "normalization_mean": full_mean, "normalization_std": full_std,
                "selected_epoch": best_epoch,
            }, output / f"fold_{fold_number:02d}.pt")
            print(
                f"{variant} fold {fold_number}/{len(splits)} {test_group}: epoch={best_epoch} "
                f"MAE={result['mae_mm']:.3f} RMSE={result['rmse_mm']:.3f} "
                f"within10={result['within_10mm']:.3f} rounded_acc={result['rounded_accuracy']:.3f}",
                flush=True,
            )
            del model, final_model, fit_loader, validation_loader, full_loader, test_loader
            if device.type == "cuda":
                torch.cuda.empty_cache()
            _write_rows(output / "fold_metrics.csv", fold_rows)
            _write_rows(output / "file_predictions.csv", prediction_rows)

        truth = np.asarray([float(row["size_true_mm"]) for row in prediction_rows])
        estimate = np.asarray([float(row["size_predicted_mm"]) for row in prediction_rows])
        summary = {
            "protocol": split_config["protocol"], "variant": variant, "folds": len(splits),
            "window_count": len(records), "file_count": len(prediction_rows),
            "fold_mean_mae_mm": float(np.mean([float(row["mae_mm"]) for row in fold_rows])),
            "pooled": regression_metrics(truth, estimate),
        }
        (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
