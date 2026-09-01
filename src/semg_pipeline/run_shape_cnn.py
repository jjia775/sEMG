from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset, TensorDataset, WeightedRandomSampler
except ImportError as error:  # pragma: no cover
    raise ImportError("Install PyTorch before running the shape CNN experiment") from error

from .cnn_data import (
    WindowRecord,
    apply_channel_normalization,
    apply_window_joint_rms_normalization,
    choose_validation_participants,
    fit_channel_normalization,
    load_shape_window_index,
    materialize_windows,
    participant_loso,
)
from .cnn_models import MultiScaleResidualShapeCNN, ShapeCNN1D


class AugmentedWindowDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, config: dict[str, Any]) -> None:
        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(y)
        self.config = config

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        window = self.x[index].clone()
        low, high = (float(value) for value in self.config["global_amplitude_scale"])
        window *= torch.empty(1).uniform_(low, high)
        low, high = (float(value) for value in self.config["channel_amplitude_scale"])
        window *= torch.empty(window.shape[0], 1).uniform_(low, high)
        noise_sd = float(self.config.get("gaussian_noise_sd", 0.0))
        if noise_sd > 0:
            window += torch.randn_like(window) * noise_sd
        dropout_probability = float(self.config.get("channel_dropout_probability", 0.0))
        if dropout_probability > 0:
            mask = torch.rand(window.shape[0], 1) >= dropout_probability
            if not bool(mask.any()):
                mask[torch.randint(0, window.shape[0], (1,))] = True
            window *= mask
        return window, self.y[index]


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, class_count: int) -> dict[str, Any]:
    labels = list(range(class_count))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "class_recall": recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0).tolist(),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "sample_count": int(len(y_true)),
    }


def _aggregate_probabilities(
    records: list[WindowRecord], indices: np.ndarray, probabilities: np.ndarray, group_field: str
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for position, index in enumerate(indices):
        grouped[str(getattr(records[int(index)], group_field))].append(position)
    truth: list[int] = []
    predicted: list[int] = []
    rows: list[dict[str, Any]] = []
    label_names = sorted({record.shape for record in records})
    label_to_index = {label: index for index, label in enumerate(label_names)}
    for group_id, positions in grouped.items():
        labels = {label_to_index[records[int(indices[position])].shape] for position in positions}
        if len(labels) != 1:
            raise ValueError(f"Conflicting labels in {group_field}={group_id}")
        mean_probability = probabilities[positions].mean(axis=0)
        y_true = int(next(iter(labels)))
        y_pred = int(np.argmax(mean_probability))
        truth.append(y_true)
        predicted.append(y_pred)
        first = records[int(indices[positions[0]])]
        rows.append(
            {
                "group_id": group_id,
                "participant_id": first.participant_id,
                "hand": first.hand,
                "shape": first.shape,
                "size_mm": first.size_mm,
                "y_true": y_true,
                "y_pred": y_pred,
                "probabilities": json.dumps(mean_probability.tolist(), separators=(",", ":")),
                "window_count": len(positions),
            }
        )
    return np.asarray(truth), np.asarray(predicted), rows


@torch.no_grad()
def _predict(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    batches: list[np.ndarray] = []
    for x, _ in loader:
        logits = model(x.to(device, non_blocking=True))
        batches.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(batches)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(
    project_root: Path,
    config_path: Path,
    segments_path: Path,
    preprocessing_config_path: Path,
    output_dir: Path,
    outer_limit: int | None,
    max_epochs: int | None,
    outer_participants: set[str] | None = None,
) -> None:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    seed = int(config["random_seed"])
    _seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU is required for this experiment; use --help after installing CUDA PyTorch")
    task = config["task"]
    input_config = config["input"]
    labels = tuple(task["labels"])
    label_to_index = {label: index for index, label in enumerate(labels)}
    from .batch_qc import load_config as load_preprocessing_config

    _, preprocessing_config = load_preprocessing_config(preprocessing_config_path)
    records = load_shape_window_index(
        segments_path,
        preprocessing_config.sampling_rate_hz,
        float(input_config["window_length_s"]),
        float(input_config["window_step_s"]),
        str(task["include_grip"]),
        labels,
        set(task["include_segmentation_status"]),
        set(int(value) for value in task["include_sizes_mm"])
        if task.get("include_sizes_mm") is not None
        else None,
    )
    splits = participant_loso(records)
    if outer_participants is not None:
        splits = [split for split in splits if split[0] in outer_participants]
        missing = outer_participants - {split[0] for split in splits}
        if missing:
            raise ValueError(f"Unknown outer participants: {sorted(missing)}")
    if outer_limit is not None:
        splits = splits[:outer_limit]
    output_dir.mkdir(parents=True, exist_ok=True)
    all_indices = np.arange(len(records), dtype=np.int64)
    print(f"materializing {len(records)} windows from {len(set(r.file_id for r in records))} files")
    x_all, _ = materialize_windows(
        project_root,
        records,
        all_indices,
        preprocessing_config_path,
        tuple(input_config["channels"]),
        bool(input_config["apply_notch"]),
    )
    y_all = np.asarray([label_to_index[record.shape] for record in records], dtype=np.int64)
    training_config = config["training"]
    epochs = int(max_epochs or training_config["epochs"])
    history_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    file_rows: list[dict[str, Any]] = []
    for fold_number, (test_participant, outer_train, test_indices) in enumerate(splits, start=1):
        fit_indices, validation_indices, validation_participants = choose_validation_participants(
            records,
            outer_train,
            int(config["validation"]["validation_participants_per_fold"]),
            seed + fold_number,
        )
        normalization = str(input_config["normalization"])
        base_x = x_all
        if normalization == "window_joint_rms_then_training_fold_channel_zscore":
            base_x = apply_window_joint_rms_normalization(x_all)
        elif normalization != "training_fold_channel_zscore":
            raise ValueError(f"Unknown normalization strategy {normalization!r}")
        mean, std = fit_channel_normalization(base_x[fit_indices])
        x = apply_channel_normalization(base_x, mean, std)
        loaders: dict[str, DataLoader] = {}
        for name, indices, shuffle in (
            ("fit", fit_indices, True),
            ("validation", validation_indices, False),
            ("test", test_indices, False),
        ):
            augmentation = config.get("augmentation", {})
            dataset: Dataset
            if name == "fit" and augmentation.get("enabled", False):
                dataset = AugmentedWindowDataset(x[indices], y_all[indices], augmentation)
            else:
                dataset = TensorDataset(torch.from_numpy(x[indices]), torch.from_numpy(y_all[indices]))
            sampler = None
            if name == "fit" and config.get("sampling", {}).get("strategy") == "participant_shape_balanced":
                counts: dict[tuple[str, int], int] = defaultdict(int)
                for global_index in indices:
                    counts[(records[int(global_index)].participant_id, int(y_all[global_index]))] += 1
                weights = np.asarray(
                    [
                        1.0 / counts[(records[int(global_index)].participant_id, int(y_all[global_index]))]
                        for global_index in indices
                    ],
                    dtype=np.float64,
                )
                sampler = WeightedRandomSampler(torch.from_numpy(weights), len(weights), replacement=True)
            loaders[name] = DataLoader(
                dataset,
                batch_size=int(training_config["batch_size"]),
                shuffle=shuffle if sampler is None else False,
                sampler=sampler,
                num_workers=int(training_config["num_workers"]),
                pin_memory=True,
            )
        model_config = config["model"]
        if model_config.get("name", "simple") == "multiscale_residual":
            model = MultiScaleResidualShapeCNN(
                len(input_config["channels"]),
                len(labels),
                int(model_config["stem_channels"]),
                int(model_config["branch_channels"]),
                tuple(int(value) for value in model_config["residual_channels"]),
                tuple(int(value) for value in model_config["kernel_sizes"]),
                float(model_config["dropout"]),
            ).to(device)
        else:
            model = ShapeCNN1D(
                len(input_config["channels"]),
                len(labels),
                tuple(int(value) for value in model_config["channels"]),
                tuple(int(value) for value in model_config["kernel_sizes"]),
                float(model_config["dropout"]),
            ).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(training_config["learning_rate"]),
            weight_decay=float(training_config["weight_decay"]),
        )
        criterion = nn.CrossEntropyLoss()
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=float(training_config.get("lr_plateau_factor", 0.5)),
            patience=int(training_config.get("lr_plateau_patience", 3)),
            min_lr=float(training_config.get("minimum_learning_rate", 1e-5)),
        )
        scaler = torch.amp.GradScaler("cuda")
        best_score = -np.inf
        best_state: dict[str, torch.Tensor] | None = None
        stale_epochs = 0
        started = time.perf_counter()
        for epoch in range(1, epochs + 1):
            model.train()
            losses: list[float] = []
            for batch_x, batch_y in loaders["fit"]:
                batch_x = batch_x.to(device, non_blocking=True)
                batch_y = batch_y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(batch_x)
                    loss = criterion(logits, batch_y)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), float(training_config["gradient_clip_norm"]))
                scaler.step(optimizer)
                scaler.update()
                losses.append(float(loss.detach().cpu()))
            validation_probability = _predict(model, loaders["validation"], device)
            validation_truth, validation_prediction, _ = _aggregate_probabilities(
                records, validation_indices, validation_probability, "file_id"
            )
            validation_metrics = _metrics(validation_truth, validation_prediction, len(labels))
            score = float(validation_metrics["macro_f1"])
            scheduler.step(score)
            history_rows.append(
                {
                    "outer_fold": fold_number,
                    "test_participant": test_participant,
                    "epoch": epoch,
                    "train_loss": float(np.mean(losses)),
                    "validation_file_macro_f1": score,
                    "validation_file_balanced_accuracy": validation_metrics["balanced_accuracy"],
                    "learning_rate": optimizer.param_groups[0]["lr"],
                }
            )
            if score > best_score + 1e-8:
                best_score = score
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                stale_epochs = 0
            else:
                stale_epochs += 1
            if stale_epochs >= int(training_config["early_stopping_patience"]):
                break
        if best_state is None:
            raise RuntimeError("Training did not produce a checkpoint")
        model.load_state_dict(best_state)
        checkpoint_path = output_dir / f"fold_{fold_number:02d}_{test_participant}.pt"
        torch.save(
            {
                "model_state": best_state,
                "labels": labels,
                "normalization_mean": mean,
                "normalization_std": std,
                "config": config,
            },
            checkpoint_path,
        )
        test_probability = _predict(model, loaders["test"], device)
        file_truth, file_prediction, predictions = _aggregate_probabilities(
            records, test_indices, test_probability, "file_id"
        )
        metrics = _metrics(file_truth, file_prediction, len(labels))
        for row in predictions:
            file_rows.append({"outer_fold": fold_number, "test_participant": test_participant, **row})
        fold_rows.append(
            {
                "outer_fold": fold_number,
                "test_participant": test_participant,
                "validation_participants": ",".join(validation_participants),
                "fit_window_count": len(fit_indices),
                "validation_window_count": len(validation_indices),
                "test_window_count": len(test_indices),
                "best_validation_file_macro_f1": best_score,
                "test_file_macro_f1": metrics["macro_f1"],
                "test_file_balanced_accuracy": metrics["balanced_accuracy"],
                "test_class_recall": json.dumps(metrics["class_recall"], separators=(",", ":")),
                "test_confusion_matrix": json.dumps(metrics["confusion_matrix"], separators=(",", ":")),
                "epochs_run": epoch,
                "runtime_s": time.perf_counter() - started,
            }
        )
        print(
            f"fold {fold_number}/{len(splits)} {test_participant}: "
            f"file_macro_f1={metrics['macro_f1']:.4f} bacc={metrics['balanced_accuracy']:.4f}"
        )
    _write_csv(output_dir / "training_history.csv", history_rows)
    _write_csv(output_dir / "outer_folds.csv", fold_rows)
    _write_csv(output_dir / "file_predictions.csv", file_rows)
    pooled_truth = np.asarray([int(row["y_true"]) for row in file_rows], dtype=np.int64)
    pooled_prediction = np.asarray([int(row["y_pred"]) for row in file_rows], dtype=np.int64)
    summary = {
        "task": task,
        "labels": labels,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "window_count": len(records),
        "file_count": len(set(record.file_id for record in records)),
        "participant_count": len(set(record.participant_id for record in records)),
        "outer_folds_run": len(fold_rows),
        "mean_file_macro_f1": float(np.mean([row["test_file_macro_f1"] for row in fold_rows])),
        "mean_file_balanced_accuracy": float(np.mean([row["test_file_balanced_accuracy"] for row in fold_rows])),
        "pooled_file_metrics": _metrics(pooled_truth, pooled_prediction, len(labels)),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train participant-independent 1D CNN for shape classification")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--config", type=Path, default=Path("configs/modeling_shape_cnn.json"))
    parser.add_argument("--segments", type=Path, default=Path("artifacts/segmentation/segments.csv"))
    parser.add_argument("--preprocessing-config", type=Path, default=Path("configs/preprocessing.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/modeling/shape_cnn"))
    parser.add_argument("--outer-limit", type=int)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--outer-participants", nargs="+")
    args = parser.parse_args()
    run_experiment(
        args.project_root,
        args.config,
        args.segments,
        args.preprocessing_config,
        args.output_dir,
        args.outer_limit,
        args.max_epochs,
        set(args.outer_participants) if args.outer_participants else None,
    )


if __name__ == "__main__":
    main()
