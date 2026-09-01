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
from .cnn_data import (
    choose_validation_participants,
    fit_channel_normalization,
    load_shape_window_index,
    materialize_windows,
    participant_loso,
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
    size_y: np.ndarray,
    shape_y: np.ndarray,
    shuffle: bool,
    batch_size: int = 256,
) -> DataLoader:
    normalized = ((raw[selected] - mean[None, :, None]) / std[None, :, None]).astype(np.float32)
    return DataLoader(
        TensorDataset(
            torch.from_numpy(normalized),
            torch.from_numpy(size_y[selected]),
            torch.from_numpy(shape_y[selected]),
        ),
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=True,
    )


@torch.no_grad()
def _predict(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    probabilities = []
    for raw, size, _ in loader:
        logits, _ = model(raw.to(device), size.to(device))
        probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probabilities)


@torch.no_grad()
def _embeddings(model: ShapeVariantModel, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    embeddings = []
    labels = []
    for raw, _, shape in loader:
        value = nn.functional.normalize(model.raw_encoder(raw.to(device)), dim=1)
        embeddings.append(value.cpu().numpy())
        labels.append(shape.numpy())
    return np.concatenate(embeddings), np.concatenate(labels)


def _prototype_probabilities(
    calibration_embedding: np.ndarray,
    calibration_labels: np.ndarray,
    evaluation_embedding: np.ndarray,
    temperature: float = 0.1,
) -> np.ndarray:
    prototypes = []
    for label in range(3):
        prototype = calibration_embedding[calibration_labels == label].mean(axis=0)
        prototype /= max(float(np.linalg.norm(prototype)), 1e-8)
        prototypes.append(prototype)
    similarity = evaluation_embedding @ np.stack(prototypes).T / temperature
    similarity -= similarity.max(axis=1, keepdims=True)
    probability = np.exp(similarity)
    return probability / probability.sum(axis=1, keepdims=True)


def _select_calibration_files(records, test_idx: np.ndarray, shots: int, seed: int) -> set[str]:
    by_shape: dict[str, list[str]] = defaultdict(list)
    file_metadata = {}
    for index in test_idx:
        record = records[int(index)]
        file_metadata[record.file_id] = (record.shape, record.size_mm, record.hand)
    for file_id, (shape, _, _) in file_metadata.items():
        by_shape[shape].append(file_id)
    selected: set[str] = set()
    for shape_position, shape in enumerate(sorted(by_shape)):
        candidates = sorted(by_shape[shape], key=lambda file_id: (file_metadata[file_id][1], file_metadata[file_id][2], file_id))
        rng = np.random.default_rng(seed + shape_position)
        order = rng.permutation(len(candidates))
        selected.update(candidates[int(position)] for position in order[:shots])
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict-LOSO shape CNN with 1/2/3-shot target-participant calibration")
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/modeling/shape_cnn_few_shot_calibration"))
    parser.add_argument("--seed", type=int, default=20260829)
    parser.add_argument("--calibration-seed", type=int, default=20260829)
    parser.add_argument("--outer-limit", type=int)
    parser.add_argument("--outer-participants", nargs="+")
    parser.add_argument("--shots", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--fine-tune-epochs", type=int, default=10)
    args = parser.parse_args()

    _seed(args.seed)
    device = torch.device("cuda")
    _, preprocessing = load_preprocessing_config(Path("configs/preprocessing.json"))
    records = load_shape_window_index(
        Path("artifacts/segmentation/segments.csv"), preprocessing.sampling_rate_hz,
        0.5, 0.25, "SPH", ("cuboid", "cylinder", "sphere"), {"pass", "warning"}, None,
    )
    indices = np.arange(len(records), dtype=np.int64)
    print(f"materializing {len(records)} windows")
    raw, _ = materialize_windows(
        Path("."), records, indices, Path("configs/preprocessing.json"),
        ("EDC", "FCR", "FDS", "FCU"), True,
    )
    shape_names = ("cuboid", "cylinder", "sphere")
    shape_y = np.asarray([shape_names.index(record.shape) for record in records], dtype=np.int64)
    size_y = np.asarray([SIZE_TO_INDEX[record.size_mm] for record in records], dtype=np.int64)
    splits = participant_loso(records)
    if args.outer_participants:
        selected_participants = set(args.outer_participants)
        splits = [split for split in splits if split[0] in selected_participants]
    elif args.outer_limit is not None:
        splits = splits[: args.outer_limit]
    args.output_root.mkdir(parents=True, exist_ok=True)

    fold_rows = []
    prediction_rows = []
    criterion = nn.CrossEntropyLoss()
    for fold, (test_participant, outer_train, test_idx) in enumerate(splits, 1):
        fold_seed = args.seed + fold
        _seed(fold_seed)
        fit_idx, validation_idx, validation_participants = choose_validation_participants(
            records, outer_train, 3, fold_seed
        )
        mean, std = fit_channel_normalization(raw[fit_idx])
        fit_loader = _loader(raw, fit_idx, mean, std, size_y, shape_y, True)
        validation_loader = _loader(raw, validation_idx, mean, std, size_y, shape_y, False)
        model = ShapeVariantModel("size_embedding").to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-5)
        scaler = torch.amp.GradScaler("cuda")
        best_score = -1.0
        best_state = None
        stale = 0
        for epoch in range(1, 61):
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
            validation_probability = _predict(model, validation_loader, device)
            validation_truth, validation_predicted, _ = _aggregate_probabilities(
                records, validation_idx, validation_probability, "file_id"
            )
            score = _metrics(validation_truth, validation_predicted, 3)["macro_f1"]
            scheduler.step(score)
            if score > best_score + 1e-8:
                best_score = score
                best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
            if stale >= 10:
                break
        if best_state is None:
            raise RuntimeError("Source training did not create a checkpoint")

        test_file_ids = {records[int(index)].file_id for index in test_idx}
        for shots in args.shots:
            calibration_files = _select_calibration_files(
                records, test_idx, shots, args.calibration_seed + fold
            )
            evaluation_files = test_file_ids - calibration_files
            calibration_idx = np.asarray(
                [index for index in test_idx if records[int(index)].file_id in calibration_files], dtype=np.int64
            )
            evaluation_idx = np.asarray(
                [index for index in test_idx if records[int(index)].file_id in evaluation_files], dtype=np.int64
            )
            evaluation_loader = _loader(raw, evaluation_idx, mean, std, size_y, shape_y, False)

            zero_model = ShapeVariantModel("size_embedding").to(device)
            zero_model.load_state_dict(best_state)
            zero_probability = _predict(zero_model, evaluation_loader, device)
            zero_truth, zero_predicted, zero_rows = _aggregate_probabilities(
                records, evaluation_idx, zero_probability, "file_id"
            )
            zero_metrics = _metrics(zero_truth, zero_predicted, 3)
            prediction_rows.extend(
                {"participant": test_participant, "shots_per_shape": shots, "mode": "zero_shot", **row}
                for row in zero_rows
            )

            calibrated_model = ShapeVariantModel("size_embedding").to(device)
            calibrated_model.load_state_dict(best_state)
            for parameter in calibrated_model.raw_encoder.parameters():
                parameter.requires_grad = False
            calibration_loader = _loader(
                raw, calibration_idx, mean, std, size_y, shape_y, True, batch_size=64
            )
            calibration_optimizer = torch.optim.AdamW(
                [parameter for parameter in calibrated_model.parameters() if parameter.requires_grad],
                lr=1e-4,
                weight_decay=1e-4,
            )
            calibration_scaler = torch.amp.GradScaler("cuda")
            for _ in range(args.fine_tune_epochs):
                calibrated_model.train()
                calibrated_model.raw_encoder.eval()
                for batch_raw, batch_size, batch_shape in calibration_loader:
                    batch_raw = batch_raw.to(device)
                    batch_size = batch_size.to(device)
                    batch_shape = batch_shape.to(device)
                    calibration_optimizer.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.float16):
                        logits, _ = calibrated_model(batch_raw, batch_size)
                        loss = criterion(logits, batch_shape)
                    calibration_scaler.scale(loss).backward()
                    calibration_scaler.step(calibration_optimizer)
                    calibration_scaler.update()
            calibrated_probability = _predict(calibrated_model, evaluation_loader, device)
            calibrated_truth, calibrated_predicted, calibrated_rows = _aggregate_probabilities(
                records, evaluation_idx, calibrated_probability, "file_id"
            )
            calibrated_metrics = _metrics(calibrated_truth, calibrated_predicted, 3)
            prediction_rows.extend(
                {"participant": test_participant, "shots_per_shape": shots, "mode": "calibrated", **row}
                for row in calibrated_rows
            )
            prototype_model = ShapeVariantModel("size_embedding").to(device)
            prototype_model.load_state_dict(best_state)
            prototype_calibration_embedding, prototype_calibration_labels = _embeddings(
                prototype_model, calibration_loader, device
            )
            prototype_evaluation_embedding, _ = _embeddings(prototype_model, evaluation_loader, device)
            prototype_probability = _prototype_probabilities(
                prototype_calibration_embedding, prototype_calibration_labels, prototype_evaluation_embedding
            )
            prototype_truth, prototype_predicted, prototype_rows = _aggregate_probabilities(
                records, evaluation_idx, prototype_probability, "file_id"
            )
            prototype_metrics = _metrics(prototype_truth, prototype_predicted, 3)
            prediction_rows.extend(
                {"participant": test_participant, "shots_per_shape": shots, "mode": "prototype", **row}
                for row in prototype_rows
            )
            fold_rows.append(
                {
                    "participant": test_participant,
                    "shots_per_shape": shots,
                    "calibration_files": len(calibration_files),
                    "evaluation_files": len(evaluation_files),
                    "zero_accuracy": zero_metrics["accuracy"],
                    "calibrated_accuracy": calibrated_metrics["accuracy"],
                    "zero_macro_f1": zero_metrics["macro_f1"],
                    "calibrated_macro_f1": calibrated_metrics["macro_f1"],
                    "zero_balanced_accuracy": zero_metrics["balanced_accuracy"],
                    "calibrated_balanced_accuracy": calibrated_metrics["balanced_accuracy"],
                    "prototype_accuracy": prototype_metrics["accuracy"],
                    "prototype_macro_f1": prototype_metrics["macro_f1"],
                    "prototype_balanced_accuracy": prototype_metrics["balanced_accuracy"],
                    "source_epochs": epoch,
                    "validation_participants": ",".join(validation_participants),
                }
            )
            print(
                f"{test_participant} {shots}-shot: accuracy {zero_metrics['accuracy']:.4f}->{calibrated_metrics['accuracy']:.4f} "
                f"prototype={prototype_metrics['accuracy']:.4f} macro_f1 "
                f"{zero_metrics['macro_f1']:.4f}->{calibrated_metrics['macro_f1']:.4f}/{prototype_metrics['macro_f1']:.4f}"
            )
            del zero_model, calibrated_model, prototype_model, calibration_loader, evaluation_loader
            torch.cuda.empty_cache()
        del model, fit_loader, validation_loader
        torch.cuda.empty_cache()

    with (args.output_root / "fold_metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fold_rows[0]))
        writer.writeheader()
        writer.writerows(fold_rows)
    with (args.output_root / "file_predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(prediction_rows[0]))
        writer.writeheader()
        writer.writerows(prediction_rows)

    summary = {"evaluation": "strict_loso_few_shot_calibration", "outer_folds": len(splits), "seed": args.seed, "calibration_seed": args.calibration_seed, "shots": {}}
    for shots in args.shots:
        shot_rows = [row for row in fold_rows if int(row["shots_per_shape"]) == shots]
        summary["shots"][str(shots)] = {
            "participant_mean_zero_accuracy": float(np.mean([row["zero_accuracy"] for row in shot_rows])),
            "participant_mean_calibrated_accuracy": float(np.mean([row["calibrated_accuracy"] for row in shot_rows])),
            "participant_mean_zero_macro_f1": float(np.mean([row["zero_macro_f1"] for row in shot_rows])),
            "participant_mean_calibrated_macro_f1": float(np.mean([row["calibrated_macro_f1"] for row in shot_rows])),
            "participant_mean_zero_balanced_accuracy": float(np.mean([row["zero_balanced_accuracy"] for row in shot_rows])),
            "participant_mean_calibrated_balanced_accuracy": float(np.mean([row["calibrated_balanced_accuracy"] for row in shot_rows])),
            "participant_mean_prototype_accuracy": float(np.mean([row["prototype_accuracy"] for row in shot_rows])),
            "participant_mean_prototype_macro_f1": float(np.mean([row["prototype_macro_f1"] for row in shot_rows])),
            "participant_mean_prototype_balanced_accuracy": float(np.mean([row["prototype_balanced_accuracy"] for row in shot_rows])),
            "mean_evaluation_files_per_participant": float(np.mean([row["evaluation_files"] for row in shot_rows])),
        }
    (args.output_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
