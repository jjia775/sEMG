from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn
from torch.optim.swa_utils import AveragedModel, SWALR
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
        TensorDataset(
            torch.from_numpy(normalized), torch.from_numpy(sizes[selected]), torch.from_numpy(labels[selected])
        ),
        batch_size=256,
        shuffle=shuffle,
        pin_memory=True,
    )


def _train_epoch(
    model: ShapeVariantModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    loss_total = 0.0
    correct_total = 0.0
    sample_total = 0
    for raw_batch, size, shape in loader:
        raw_batch = raw_batch.to(device)
        size = size.to(device)
        shape = shape.to(device)
        permutation = torch.arange(len(raw_batch), device=device)
        for size_value in torch.unique(size):
            members = torch.where(size == size_value)[0]
            permutation[members] = members[torch.randperm(len(members), device=device)]
        mixing = float(np.random.beta(0.2, 0.2))
        mixed = mixing * raw_batch + (1.0 - mixing) * raw_batch[permutation]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits, _ = model(mixed, size)
            loss = (
                mixing * functional.cross_entropy(logits, shape)
                + (1.0 - mixing) * functional.cross_entropy(logits, shape[permutation])
            )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        predicted = logits.detach().argmax(dim=1)
        correct_total += float(
            mixing * (predicted == shape).sum().item()
            + (1.0 - mixing) * (predicted == shape[permutation]).sum().item()
        )
        loss_total += float(loss.detach().item()) * len(raw_batch)
        sample_total += len(raw_batch)
    return loss_total / sample_total, correct_total / sample_total


@torch.no_grad()
def _predict(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    output: list[np.ndarray] = []
    for raw_batch, size, _ in loader:
        logits, _ = model(raw_batch.to(device), size.to(device))
        output.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(output)


@torch.no_grad()
def _refresh_batch_norm(model: nn.Module, loader: DataLoader, device: torch.device) -> None:
    batch_norms = [module for module in model.modules() if isinstance(module, nn.modules.batchnorm._BatchNorm)]
    momenta = {module: module.momentum for module in batch_norms}
    for module in batch_norms:
        module.reset_running_stats()
        module.momentum = None
    model.train()
    for raw_batch, size, _ in loader:
        model(raw_batch.to(device), size.to(device))
    for module, momentum in momenta.items():
        module.momentum = momentum


def _file_metrics(records, indices: np.ndarray, probability: np.ndarray) -> dict[str, object]:
    truth, predicted, _ = _aggregate_probabilities(records, indices, probability, "file_id")
    return _metrics(truth, predicted, 3)


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = list(rows[0])
    for row in rows[1:]:
        fieldnames.extend(key for key in row if key not in fieldnames)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _participant_means(rows: list[dict[str, object]]) -> dict[str, float]:
    values = {"accuracy": [], "macro_f1": [], "balanced_accuracy": []}
    for participant in sorted({str(row["participant"]) for row in rows}):
        selected = [row for row in rows if str(row["participant"]) == participant]
        result = _metrics(
            np.asarray([int(row["y_true"]) for row in selected]),
            np.asarray([int(row["y_pred"]) for row in selected]), 3,
        )
        for key in values:
            values[key].append(float(result[key]))
    return {f"participant_mean_{key}": float(np.mean(value)) for key, value in values.items()}


def _prediction_rows(records, indices: np.ndarray, probability: np.ndarray, fold: int, test_group: str):
    _, _, rows = _aggregate_probabilities(records, indices, probability, "file_id")
    return [{
        "fold": fold,
        "test_group": test_group,
        "participant": row["participant_id"],
        "file_id": row["group_id"],
        "y_true": row["y_true"],
        "y_pred": row["y_pred"],
        "probabilities": row["probabilities"],
    } for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description="Training-sufficiency and SWA diagnostic for the shape MixUp CNN")
    parser.add_argument("--split-config", type=Path, default=Path("configs/shape_grouped_12_train_3_test.json"))
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/modeling/shape_cnn_training_diagnostic_grouped_12_3"))
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--minimum-selection-epoch", type=int, default=10)
    parser.add_argument("--swa-start", type=int, default=80)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--fold-limit", type=int)
    args = parser.parse_args()
    if not 1 <= args.minimum_selection_epoch <= args.epochs:
        raise ValueError("minimum-selection-epoch must be between 1 and epochs")
    if not 1 <= args.swa_start <= args.epochs:
        raise ValueError("swa-start must be between 1 and epochs")

    split_config = json.loads(args.split_config.read_text(encoding="utf-8"))
    split_seed = int(split_config["random_seed"])
    training_seed = split_seed if args.seed is None else args.seed
    test_groups = [fold["test_participants"] for fold in split_config["folds"]]
    device = torch.device("cuda")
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
    shape_y = np.asarray([("cuboid", "cylinder", "sphere").index(record.shape) for record in records], dtype=np.int64)
    size_y = np.asarray([SIZE_TO_INDEX[record.size_mm] for record in records], dtype=np.int64)
    splits = participant_group_folds(records, test_groups)
    if args.fold_limit is not None:
        splits = splits[: args.fold_limit]
    args.output_root.mkdir(parents=True, exist_ok=True)
    history_root = args.output_root / "history"
    history_root.mkdir(parents=True, exist_ok=True)

    fold_rows: list[dict[str, object]] = []
    prediction_rows: dict[str, list[dict[str, object]]] = {"long_cosine": [], "long_swa": []}
    diagnostic_epochs = sorted({10, 30, 60, 90, args.epochs} & set(range(1, args.epochs + 1)))

    for fold, (test_group, outer_train, test_idx) in enumerate(splits, 1):
        fold_seed = training_seed + 2000 + fold
        fit_idx, validation_idx, validation_participants = choose_validation_participants(
            records, outer_train, 3, split_seed + fold
        )
        selection_mean, selection_std = fit_channel_normalization(raw[fit_idx])
        fit_loader = _loader(raw, fit_idx, selection_mean, selection_std, size_y, shape_y, True)
        fit_eval_loader = _loader(raw, fit_idx, selection_mean, selection_std, size_y, shape_y, False)
        validation_loader = _loader(raw, validation_idx, selection_mean, selection_std, size_y, shape_y, False)
        _seed(fold_seed)
        selection_model = ShapeVariantModel("size_specific_mixup").to(device)
        selection_optimizer = torch.optim.AdamW(selection_model.parameters(), lr=1e-3, weight_decay=1e-4)
        selection_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            selection_optimizer, T_max=args.epochs, eta_min=1e-5
        )
        selection_scaler = torch.amp.GradScaler("cuda")
        selection_swa = AveragedModel(selection_model)
        history: list[dict[str, object]] = []
        best_score, best_epoch = -1.0, args.minimum_selection_epoch

        for epoch in range(1, args.epochs + 1):
            train_loss, train_accuracy = _train_epoch(
                selection_model, fit_loader, selection_optimizer, selection_scaler, device
            )
            selection_scheduler.step()
            if epoch >= args.swa_start:
                selection_swa.update_parameters(selection_model)
            validation_probability = _predict(selection_model, validation_loader, device)
            validation_result = _file_metrics(records, validation_idx, validation_probability)
            score = float(validation_result["macro_f1"])
            if epoch >= args.minimum_selection_epoch and score > best_score + 1e-8:
                best_score, best_epoch = score, epoch
            row: dict[str, object] = {
                "epoch": epoch,
                "learning_rate": selection_optimizer.param_groups[0]["lr"],
                "training_mixup_loss": train_loss,
                "training_mixup_accuracy": train_accuracy,
                "validation_accuracy": validation_result["accuracy"],
                "validation_macro_f1": validation_result["macro_f1"],
                "validation_balanced_accuracy": validation_result["balanced_accuracy"],
            }
            if epoch in diagnostic_epochs:
                training_probability = _predict(selection_model, fit_eval_loader, device)
                training_result = _file_metrics(records, fit_idx, training_probability)
                row.update({
                    "training_file_accuracy": training_result["accuracy"],
                    "training_file_macro_f1": training_result["macro_f1"],
                    "training_file_balanced_accuracy": training_result["balanced_accuracy"],
                })
            history.append(row)

        _refresh_batch_norm(selection_swa, fit_eval_loader, device)
        swa_validation_probability = _predict(selection_swa, validation_loader, device)
        swa_validation = _file_metrics(records, validation_idx, swa_validation_probability)
        _write_rows(history_root / f"fold_{fold:02d}.csv", history)
        print(
            f"fold {fold}: best_epoch={best_epoch} best_validation_macro={best_score:.4f} "
            f"swa_validation_macro={swa_validation['macro_f1']:.4f}", flush=True,
        )
        del selection_model, selection_optimizer, selection_scheduler, selection_scaler, selection_swa
        del fit_loader, fit_eval_loader, validation_loader
        torch.cuda.empty_cache()

        full_mean, full_std = fit_channel_normalization(raw[outer_train])
        full_loader = _loader(raw, outer_train, full_mean, full_std, size_y, shape_y, True)
        full_eval_loader = _loader(raw, outer_train, full_mean, full_std, size_y, shape_y, False)
        test_loader = _loader(raw, test_idx, full_mean, full_std, size_y, shape_y, False)

        _seed(fold_seed)
        cosine_model = ShapeVariantModel("size_specific_mixup").to(device)
        cosine_optimizer = torch.optim.AdamW(cosine_model.parameters(), lr=1e-3, weight_decay=1e-4)
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            cosine_optimizer, T_max=args.epochs, eta_min=1e-5
        )
        cosine_scaler = torch.amp.GradScaler("cuda")
        for _ in range(best_epoch):
            _train_epoch(cosine_model, full_loader, cosine_optimizer, cosine_scaler, device)
            cosine_scheduler.step()
        cosine_probability = _predict(cosine_model, test_loader, device)
        cosine_result = _file_metrics(records, test_idx, cosine_probability)
        prediction_rows["long_cosine"].extend(
            _prediction_rows(records, test_idx, cosine_probability, fold, test_group)
        )
        fold_rows.append({
            "fold": fold, "test_group": test_group, "variant": "long_cosine",
            "validation_participants": ",".join(validation_participants),
            "selected_epoch": best_epoch, "best_validation_macro_f1": best_score,
            "swa_validation_macro_f1": swa_validation["macro_f1"], **cosine_result,
        })
        torch.save({
            "model_state": cosine_model.state_dict(), "selected_epoch": best_epoch,
            "normalization_mean": full_mean, "normalization_std": full_std,
        }, args.output_root / f"fold_{fold:02d}_long_cosine.pt")
        del cosine_model, cosine_optimizer, cosine_scheduler, cosine_scaler, cosine_probability
        torch.cuda.empty_cache()

        _seed(fold_seed)
        swa_base = ShapeVariantModel("size_specific_mixup").to(device)
        swa_model = AveragedModel(swa_base)
        swa_optimizer = torch.optim.AdamW(swa_base.parameters(), lr=1e-3, weight_decay=1e-4)
        cosine_before_swa = torch.optim.lr_scheduler.CosineAnnealingLR(
            swa_optimizer, T_max=args.swa_start, eta_min=2e-4
        )
        swa_scheduler = SWALR(swa_optimizer, swa_lr=2e-4, anneal_epochs=5)
        swa_scaler = torch.amp.GradScaler("cuda")
        for epoch in range(1, args.epochs + 1):
            _train_epoch(swa_base, full_loader, swa_optimizer, swa_scaler, device)
            if epoch < args.swa_start:
                cosine_before_swa.step()
            else:
                swa_model.update_parameters(swa_base)
                swa_scheduler.step()
        _refresh_batch_norm(swa_model, full_eval_loader, device)
        swa_probability = _predict(swa_model, test_loader, device)
        swa_result = _file_metrics(records, test_idx, swa_probability)
        prediction_rows["long_swa"].extend(
            _prediction_rows(records, test_idx, swa_probability, fold, test_group)
        )
        fold_rows.append({
            "fold": fold, "test_group": test_group, "variant": "long_swa",
            "validation_participants": ",".join(validation_participants),
            "selected_epoch": args.epochs, "swa_start_epoch": args.swa_start,
            "best_validation_macro_f1": best_score,
            "swa_validation_macro_f1": swa_validation["macro_f1"], **swa_result,
        })
        torch.save({
            "model_state": swa_model.module.state_dict(), "epochs": args.epochs,
            "swa_start_epoch": args.swa_start,
            "normalization_mean": full_mean, "normalization_std": full_std,
        }, args.output_root / f"fold_{fold:02d}_long_swa.pt")
        print(
            f"fold {fold}/{len(splits)} cosine acc={cosine_result['accuracy']:.4f} "
            f"macro={cosine_result['macro_f1']:.4f}; swa acc={swa_result['accuracy']:.4f} "
            f"macro={swa_result['macro_f1']:.4f}", flush=True,
        )
        _write_rows(args.output_root / "fold_metrics.csv", fold_rows)
        for variant, rows in prediction_rows.items():
            if rows:
                _write_rows(args.output_root / f"{variant}_file_predictions.csv", rows)
        del swa_base, swa_model, swa_optimizer, cosine_before_swa, swa_scheduler, swa_scaler
        del full_loader, full_eval_loader, test_loader
        torch.cuda.empty_cache()

    summary: dict[str, object] = {
        "protocol": split_config["protocol"], "training_seed": training_seed,
        "epochs": args.epochs, "minimum_selection_epoch": args.minimum_selection_epoch,
        "swa_start_epoch": args.swa_start, "folds": len(splits),
        "file_count": len(prediction_rows["long_cosine"]), "variants": {},
    }
    for variant, rows in prediction_rows.items():
        truth = np.asarray([int(row["y_true"]) for row in rows])
        predicted = np.asarray([int(row["y_pred"]) for row in rows])
        result = _metrics(truth, predicted, 3)
        result.update(_participant_means(rows))
        summary["variants"][variant] = result
    (args.output_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
