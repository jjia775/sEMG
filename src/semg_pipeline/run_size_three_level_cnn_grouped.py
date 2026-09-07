from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score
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
from .run_size_classification_cnn_grouped import (
    OrderedCumulativeHead,
    _coral_probabilities,
    _groupdro_objective,
    _initial_group_weights,
    _seed,
)


VARIANTS = ("softmax", "ordinal", "hybrid", "hybrid_groupdro")
GROUP_NAMES = ("small", "medium", "large")


class ThreeLevelSizeCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = SmallCNNEncoder(input_channels=4)
        width = self.encoder.output_dim
        self.class_head = nn.Sequential(nn.Dropout(0.3), nn.Linear(width, 3))
        self.ordinal_head = OrderedCumulativeHead(width, threshold_count=2)
        self.regression_head = nn.Sequential(nn.Dropout(0.3), nn.Linear(width, 1))

    def forward(self, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        embedding = self.encoder(raw)
        return (
            self.class_head(embedding),
            self.ordinal_head(embedding),
            self.regression_head(embedding).squeeze(1),
        )


def _loader(
    raw: np.ndarray,
    selected: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    group_labels: np.ndarray,
    size_mm: np.ndarray,
    participants: np.ndarray,
    shuffle: bool,
    batch_size: int,
) -> DataLoader:
    normalized = ((raw[selected] - mean[None, :, None]) / std[None, :, None]).astype(np.float32)
    return DataLoader(
        TensorDataset(
            torch.from_numpy(normalized),
            torch.from_numpy(group_labels[selected]),
            torch.from_numpy(size_mm[selected]),
            torch.from_numpy(participants[selected]),
        ),
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=torch.cuda.is_available(),
    )


def _sample_losses(
    class_logits: torch.Tensor,
    ordinal_logits: torch.Tensor,
    regression_scaled: torch.Tensor,
    group_label: torch.Tensor,
    size_mm: torch.Tensor,
    variant: str,
) -> torch.Tensor:
    cross_entropy = nn.functional.cross_entropy(class_logits, group_label, reduction="none")
    ordinal_target = (group_label[:, None] > torch.arange(2, device=group_label.device)[None, :]).float()
    ordinal = nn.functional.binary_cross_entropy_with_logits(
        ordinal_logits, ordinal_target, reduction="none"
    ).mean(dim=1)
    size_scaled = (size_mm.float() - 55.0) / 25.0
    huber = nn.functional.smooth_l1_loss(
        regression_scaled, size_scaled, beta=0.4, reduction="none"
    )
    if variant == "softmax":
        return cross_entropy
    if variant == "ordinal":
        return ordinal
    return 0.6 * cross_entropy + 0.25 * ordinal + 0.15 * huber


def _train_epoch(
    model: ThreeLevelSizeCNN,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    variant: str,
    group_weights: torch.Tensor | None,
    groupdro_rate: float,
) -> float:
    model.train()
    total = 0.0
    count = 0
    for raw, group_label, size_mm, participant in loader:
        raw = raw.to(device, non_blocking=True)
        group_label = group_label.to(device, non_blocking=True)
        size_mm = size_mm.to(device, non_blocking=True)
        participant = participant.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            outputs = model(raw)
            losses = _sample_losses(*outputs, group_label, size_mm, variant)
            loss = (
                _groupdro_objective(losses, participant, group_weights, groupdro_rate)
                if group_weights is not None else losses.mean()
            )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        total += float(loss.detach()) * len(raw)
        count += len(raw)
    return total / max(count, 1)


@torch.no_grad()
def _predict(
    model: ThreeLevelSizeCNN,
    loader: DataLoader,
    device: torch.device,
    variant: str,
) -> np.ndarray:
    model.eval()
    output: list[np.ndarray] = []
    for raw, _, _, _ in loader:
        class_logits, ordinal_logits, _ = model(raw.to(device, non_blocking=True))
        probability = _coral_probabilities(ordinal_logits) if variant == "ordinal" else torch.softmax(class_logits, dim=1)
        output.append(probability.cpu().numpy())
    return np.concatenate(output)


def _aggregate(
    records,
    indices: np.ndarray,
    probabilities: np.ndarray,
    ordinal_decode: bool,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, object]]]:
    groups: dict[str, list[int]] = {}
    for local_position, record_index in enumerate(indices):
        groups.setdefault(records[record_index].file_id, []).append(local_position)
    record_by_file = {records[index].file_id: records[index] for index in indices}
    truth: list[int] = []
    predicted: list[int] = []
    rows: list[dict[str, object]] = []
    for file_id, positions in groups.items():
        record = record_by_file[file_id]
        target = int(((record.size_mm - 30) // 10) // 2)
        probability = probabilities[positions].mean(axis=0)
        if ordinal_decode:
            cumulative = np.asarray([probability[index + 1:].sum() for index in range(2)])
            estimate = int(np.sum(cumulative > 0.5))
        else:
            estimate = int(probability.argmax())
        truth.append(target)
        predicted.append(estimate)
        rows.append({
            "participant": record.participant_id,
            "shape": record.shape,
            "file_id": file_id,
            "size_true_mm": record.size_mm,
            "y_true": target,
            "y_pred": estimate,
            "label_true": GROUP_NAMES[target],
            "label_predicted": GROUP_NAMES[estimate],
            "probabilities": json.dumps(probability.tolist(), separators=(",", ":")),
        })
    return np.asarray(truth), np.asarray(predicted), rows


def _metrics(truth: np.ndarray, predicted: np.ndarray) -> dict[str, object]:
    distance = np.abs(predicted - truth)
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, labels=np.arange(3), average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "mean_absolute_group_error": float(distance.mean()),
        "within_one_group": float(np.mean(distance <= 1)),
        "opposite_group_error": float(np.mean(distance == 2)),
        "recall": recall_score(truth, predicted, labels=np.arange(3), average=None, zero_division=0).tolist(),
        "confusion": confusion_matrix(truth, predicted, labels=np.arange(3)).tolist(),
    }


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Small/medium/large size CNN on fixed participant-grouped folds")
    parser.add_argument("--split-config", type=Path, default=Path("configs/shape_grouped_12_train_3_test.json"))
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/modeling/size_three_level_cnn_grouped_12_3"))
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--max-epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--groupdro-rate", type=float, default=0.01)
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
    fine_size = np.asarray([(record.size_mm - 30) // 10 for record in records], dtype=np.int64)
    group_y = fine_size // 2
    size_mm = np.asarray([record.size_mm for record in records], dtype=np.float32)
    participant_names = sorted({record.participant_id for record in records})
    participant_to_index = {name: index for index, name in enumerate(participant_names)}
    participant_y = np.asarray([participant_to_index[record.participant_id] for record in records], dtype=np.int64)
    splits = participant_group_folds(records, test_groups)
    if args.fold_limit is not None:
        splits = splits[:args.fold_limit]
    args.output_root.mkdir(parents=True, exist_ok=True)
    root_summary: dict[str, object] = {
        "protocol": split_config["protocol"], "label_mapping": {
            "small": [30, 40], "medium": [50, 60], "large": [70, 80],
        }, "folds": len(splits), "window_count": len(records),
        "file_count": len({record.file_id for record in records}), "variants": {},
    }

    for variant_position, variant in enumerate(args.variants):
        output = args.output_root / variant
        output.mkdir(parents=True, exist_ok=True)
        fold_rows: list[dict[str, object]] = []
        prediction_rows: list[dict[str, object]] = []
        use_groupdro = variant == "hybrid_groupdro"
        print(f"starting {variant}", flush=True)
        for fold_number, (test_group, outer_train, test_idx) in enumerate(splits, 1):
            fold_seed = seed + variant_position * 1000 + fold_number
            _seed(fold_seed)
            fit_idx, validation_idx, validation_participants = choose_validation_participants(
                records, outer_train, 3, seed + fold_number
            )
            selection_mean, selection_std = fit_channel_normalization(raw[fit_idx])
            fit_loader = _loader(
                raw, fit_idx, selection_mean, selection_std, group_y, size_mm,
                participant_y, True, args.batch_size,
            )
            validation_loader = _loader(
                raw, validation_idx, selection_mean, selection_std, group_y, size_mm,
                participant_y, False, args.batch_size,
            )
            model = ThreeLevelSizeCNN().to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-5
            )
            scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
            group_weights = _initial_group_weights(participant_y[fit_idx], len(participant_names), device) if use_groupdro else None
            best_macro = -1.0
            best_accuracy = -1.0
            best_epoch = 1
            stale = 0
            for epoch in range(1, args.max_epochs + 1):
                _train_epoch(model, fit_loader, optimizer, scaler, device, variant, group_weights, args.groupdro_rate)
                probability = _predict(model, validation_loader, device, variant)
                truth, predicted, _ = _aggregate(
                    records, validation_idx, probability, ordinal_decode=variant == "ordinal"
                )
                result = _metrics(truth, predicted)
                macro = float(result["macro_f1"])
                accuracy = float(result["accuracy"])
                scheduler.step(macro)
                if macro > best_macro + 1e-8 or (abs(macro - best_macro) <= 1e-8 and accuracy > best_accuracy):
                    best_macro = macro
                    best_accuracy = accuracy
                    best_epoch = epoch
                    stale = 0
                else:
                    stale += 1
                if stale >= args.patience:
                    break

            _seed(fold_seed)
            full_mean, full_std = fit_channel_normalization(raw[outer_train])
            full_loader = _loader(
                raw, outer_train, full_mean, full_std, group_y, size_mm,
                participant_y, True, args.batch_size,
            )
            test_loader = _loader(
                raw, test_idx, full_mean, full_std, group_y, size_mm,
                participant_y, False, args.batch_size,
            )
            final_model = ThreeLevelSizeCNN().to(device)
            final_optimizer = torch.optim.AdamW(final_model.parameters(), lr=1e-3, weight_decay=1e-4)
            final_scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
            final_group_weights = _initial_group_weights(participant_y[outer_train], len(participant_names), device) if use_groupdro else None
            for _ in range(best_epoch):
                _train_epoch(
                    final_model, full_loader, final_optimizer, final_scaler, device,
                    variant, final_group_weights, args.groupdro_rate,
                )
            probability = _predict(final_model, test_loader, device, variant)
            truth, predicted, rows = _aggregate(
                records, test_idx, probability, ordinal_decode=variant == "ordinal"
            )
            result = _metrics(truth, predicted)
            fold_rows.append({
                "fold": fold_number, "test_group": test_group,
                "validation_participants": ",".join(validation_participants),
                "selected_epoch": best_epoch, "best_validation_macro_f1": best_macro,
                "best_validation_accuracy": best_accuracy,
                "group_weight_min": float(final_group_weights[final_group_weights > 0].min()) if final_group_weights is not None else "",
                "group_weight_max": float(final_group_weights.max()) if final_group_weights is not None else "",
                **{key: value for key, value in result.items() if key not in {"recall", "confusion"}},
            })
            prediction_rows.extend({"fold": fold_number, "test_group": test_group, **row} for row in rows)
            torch.save({
                "model_state": final_model.state_dict(), "variant": variant,
                "normalization_mean": full_mean, "normalization_std": full_std,
                "selected_epoch": best_epoch, "label_mapping": root_summary["label_mapping"],
                "participant_names": participant_names,
                "group_weights": final_group_weights.cpu() if final_group_weights is not None else None,
            }, output / f"fold_{fold_number:02d}.pt")
            _write_rows(output / "fold_metrics.csv", fold_rows)
            _write_rows(output / "file_predictions.csv", prediction_rows)
            print(
                f"{variant} fold {fold_number}/{len(splits)} {test_group}: epoch={best_epoch} "
                f"acc={result['accuracy']:.4f} macro={result['macro_f1']:.4f} "
                f"opposite={result['opposite_group_error']:.4f}", flush=True,
            )
            del model, final_model, fit_loader, validation_loader, full_loader, test_loader
            if device.type == "cuda":
                torch.cuda.empty_cache()

        truth = np.asarray([int(row["y_true"]) for row in prediction_rows])
        predicted = np.asarray([int(row["y_pred"]) for row in prediction_rows])
        pooled = _metrics(truth, predicted)
        participant_rows: list[dict[str, object]] = []
        for participant in sorted({str(row["participant"]) for row in prediction_rows}):
            selected = [row for row in prediction_rows if row["participant"] == participant]
            result = _metrics(
                np.asarray([int(row["y_true"]) for row in selected]),
                np.asarray([int(row["y_pred"]) for row in selected]),
            )
            participant_rows.append({
                "participant": participant,
                **{key: value for key, value in result.items() if key not in {"recall", "confusion"}},
            })
        _write_rows(output / "participant_metrics.csv", participant_rows)
        summary = {
            "protocol": split_config["protocol"], "variant": variant, "folds": len(splits),
            "file_count": len(prediction_rows), "selected_epochs": [row["selected_epoch"] for row in fold_rows],
            "participant_mean_accuracy": float(np.mean([float(row["accuracy"]) for row in participant_rows])),
            "participant_mean_macro_f1": float(np.mean([float(row["macro_f1"]) for row in participant_rows])),
            "pooled": pooled,
        }
        (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        root_summary["variants"][variant] = summary
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    (args.output_root / "summary.json").write_text(json.dumps(root_summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
