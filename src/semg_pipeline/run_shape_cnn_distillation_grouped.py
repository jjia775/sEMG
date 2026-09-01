from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional

_numba_cache = Path(tempfile.gettempdir()) / "semg_numba_cache"
_numba_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", str(_numba_cache))

from aeon.transformations.collection.convolution_based import MiniRocket
from torch import nn
from torch.optim.swa_utils import AveragedModel, SWALR
from torch.utils.data import DataLoader, TensorDataset

from .batch_qc import load_config as load_preprocessing_config
from .cnn_data import (
    WindowRecord,
    choose_validation_participants,
    fit_channel_normalization,
    load_shape_window_index,
    materialize_windows,
    participant_group_folds,
)
from .cnn_models import ShapeVariantModel
from .run_shape_classic_baselines import build, load_data, probabilities
from .run_shape_cnn import _aggregate_probabilities, _metrics
from .run_shape_cnn_grouped import _predict, _train_epoch
from .run_shape_minirocket_grouped import (
    _fit_classifiers,
    _normalise,
    _predict_probabilities,
)


SIZE_TO_INDEX = {size: index for index, size in enumerate((30, 40, 50, 60, 70, 80))}
MINIROCKET_RUNS = (
    (20260830, Path("artifacts/modeling/shape_minirocket_grouped_12_3/fold_metrics.csv")),
    (20260831, Path("artifacts/modeling/shape_minirocket_grouped_12_3_seed_20260831/fold_metrics.csv")),
    (20260832, Path("artifacts/modeling/shape_minirocket_grouped_12_3_seed_20260832/fold_metrics.csv")),
)


def _seed(value: int) -> None:
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _selected_row(path: Path, fold: int, **filters: str) -> dict[str, str]:
    rows = _csv_rows(path)
    selected = [
        row for row in rows
        if int(row["fold"]) == fold and all(row.get(key) == value for key, value in filters.items())
    ]
    if len(selected) != 1:
        raise ValueError(f"Expected one row in {path} for fold={fold}, filters={filters}; got {len(selected)}")
    return selected[0]


def _file_probabilities(
    records: list[WindowRecord], indices: np.ndarray, probability: np.ndarray
) -> dict[str, np.ndarray]:
    _, _, rows = _aggregate_probabilities(records, indices, probability, "file_id")
    return {
        str(row["group_id"]): np.asarray(json.loads(str(row["probabilities"])), dtype=np.float32)
        for row in rows
    }


def _average_file_probabilities(components: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    if not components:
        raise ValueError("Teacher ensemble requires at least one component")
    expected = set(components[0])
    if any(set(component) != expected for component in components[1:]):
        raise ValueError("Teacher components do not cover identical files")
    return {
        file_id: np.mean([component[file_id] for component in components], axis=0).astype(np.float32)
        for file_id in expected
    }


def _feature_alignment(records: list[WindowRecord], metadata: list[dict[str, str]]) -> np.ndarray:
    key_to_index = {
        (
            str(row["file_id"]), int(row["cycle_index"]),
            int(row["window_start_sample"]), int(row["window_end_sample"]),
        ): index
        for index, row in enumerate(metadata)
    }
    aligned = np.asarray([
        key_to_index[(record.file_id, record.cycle_index, record.start_sample, record.end_sample)]
        for record in records
    ], dtype=np.int64)
    if len(set(aligned.tolist())) != len(records):
        raise ValueError("Classic-feature alignment is not one-to-one")
    return aligned


def _teacher_cache_path(cache_root: Path, fold: int, stage: str, n_kernels: int) -> Path:
    return cache_root / f"fold_{fold:02d}_{stage}_{n_kernels}kernels.npz"


def _teacher_targets(
    *,
    cache_root: Path,
    fold: int,
    stage: str,
    indices: np.ndarray,
    records: list[WindowRecord],
    raw: np.ndarray,
    shape_y: np.ndarray,
    size_y: np.ndarray,
    classic_x: np.ndarray,
    classic_alignment: np.ndarray,
    n_kernels: int,
    n_jobs: int,
    device: torch.device,
) -> np.ndarray:
    cache_path = _teacher_cache_path(cache_root, fold, stage, n_kernels)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        cached = np.load(cache_path)
        if np.array_equal(cached["indices"], indices):
            print(f"fold {fold} {stage}: using cached teacher targets", flush=True)
            return np.asarray(cached["probabilities"], dtype=np.float32)
        raise ValueError(f"Teacher cache index mismatch: {cache_path}")

    components: list[dict[str, np.ndarray]] = []
    mean, std = fit_channel_normalization(raw[indices])
    normalized = _normalise(raw, indices, mean, std)

    for training_seed, metrics_path in MINIROCKET_RUNS:
        row = _selected_row(metrics_path, fold, variant="size_specific")
        fold_seed = training_seed + fold
        transform = MiniRocket(n_kernels=n_kernels, n_jobs=n_jobs, random_state=fold_seed)
        print(f"fold {fold} {stage}: fitting MiniROCKET teacher seed {training_seed}", flush=True)
        features = transform.fit_transform(normalized).astype(np.float32)
        classifiers = _fit_classifiers(
            features, shape_y[indices], size_y[indices], "size_specific",
            float(row["selected_alpha"]), fold_seed,
        )
        probability = _predict_probabilities(
            classifiers, features, size_y[indices], "size_specific", float(row["selected_temperature"])
        )
        components.append(_file_probabilities(records, indices, probability))
        del transform, features, classifiers, probability
        gc.collect()

    classic_row = _selected_row(
        Path("artifacts/modeling/shape_classic_grouped_12_3/fold_metrics.csv"), fold, model="extra_trees"
    )
    classic_indices = classic_alignment[indices]
    classic_model = build("extra_trees", int(classic_row["selected_parameter"]), 20260830 + fold)
    classic_model.fit(classic_x[classic_indices], shape_y[indices])
    classic_probability = probabilities(classic_model, classic_x[classic_indices]).astype(np.float32)
    components.append(_file_probabilities(records, indices, classic_probability))
    del classic_model, classic_probability

    cnn_row = _selected_row(
        Path("artifacts/modeling/shape_cnn_grouped_12_3/size_specific_mixup/fold_metrics.csv"), fold
    )
    selected_epoch = int(cnn_row["selected_epoch"])
    cnn_seed = 20260830 + 2000 + fold
    _seed(cnn_seed)
    cnn_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(normalized),
            torch.from_numpy(size_y[indices]),
            torch.from_numpy(shape_y[indices]),
        ),
        batch_size=256,
        shuffle=True,
        pin_memory=True,
    )
    cnn_teacher = ShapeVariantModel("size_specific_mixup").to(device)
    optimizer = torch.optim.AdamW(cnn_teacher.parameters(), lr=1e-3, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    criterion = nn.CrossEntropyLoss()
    print(f"fold {fold} {stage}: fitting MixUp CNN teacher for {selected_epoch} epochs", flush=True)
    for _ in range(selected_epoch):
        _train_epoch(cnn_teacher, cnn_loader, optimizer, scaler, criterion, device, mixup=True)
    prediction_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(normalized),
            torch.from_numpy(size_y[indices]),
            torch.from_numpy(shape_y[indices]),
        ),
        batch_size=256,
        shuffle=False,
        pin_memory=True,
    )
    cnn_probability = _predict(cnn_teacher, prediction_loader, device)
    components.append(_file_probabilities(records, indices, cnn_probability))
    del cnn_teacher, cnn_loader, prediction_loader, cnn_probability, normalized
    torch.cuda.empty_cache()

    file_teacher = _average_file_probabilities(components)
    teacher = np.stack([file_teacher[records[index].file_id] for index in indices]).astype(np.float32)
    teacher /= teacher.sum(axis=1, keepdims=True)
    np.savez_compressed(cache_path, indices=indices, probabilities=teacher)
    print(f"fold {fold} {stage}: cached five-member teacher targets", flush=True)
    return teacher


def _distill_loader(
    raw: np.ndarray,
    selected: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    sizes: np.ndarray,
    labels: np.ndarray,
    teacher: np.ndarray,
    shuffle: bool,
) -> DataLoader:
    normalized = ((raw[selected] - mean[None, :, None]) / std[None, :, None]).astype(np.float32)
    return DataLoader(
        TensorDataset(
            torch.from_numpy(normalized), torch.from_numpy(sizes[selected]),
            torch.from_numpy(labels[selected]), torch.from_numpy(teacher),
        ),
        batch_size=256,
        shuffle=shuffle,
        pin_memory=True,
    )


def _train_distill_epoch(
    model: ShapeVariantModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    temperature: float,
    hard_weight: float,
) -> None:
    model.train()
    for raw_batch, size, shape, teacher in loader:
        raw_batch = raw_batch.to(device)
        size = size.to(device)
        shape = shape.to(device)
        teacher = teacher.to(device)
        permutation = torch.arange(len(raw_batch), device=device)
        for size_value in torch.unique(size):
            members = torch.where(size == size_value)[0]
            permutation[members] = members[torch.randperm(len(members), device=device)]
        mixing = float(np.random.beta(0.2, 0.2))
        mixed_raw = mixing * raw_batch + (1.0 - mixing) * raw_batch[permutation]
        mixed_teacher = mixing * teacher + (1.0 - mixing) * teacher[permutation]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits, _ = model(mixed_raw, size)
            hard_loss = (
                mixing * functional.cross_entropy(logits, shape)
                + (1.0 - mixing) * functional.cross_entropy(logits, shape[permutation])
            )
            softened_teacher = functional.softmax(
                torch.log(mixed_teacher.clamp_min(1e-6)) / temperature, dim=1
            )
            distill_loss = functional.kl_div(
                functional.log_softmax(logits / temperature, dim=1),
                softened_teacher,
                reduction="batchmean",
            ) * temperature**2
            loss = hard_weight * hard_loss + (1.0 - hard_weight) * distill_loss
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()


@torch.no_grad()
def _predict_distill(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    output: list[np.ndarray] = []
    for batch in loader:
        raw_batch, size = batch[0].to(device), batch[1].to(device)
        logits, _ = model(raw_batch, size)
        output.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(output)


@torch.no_grad()
def _refresh_batch_norm(model: nn.Module, loader: DataLoader, device: torch.device) -> None:
    batch_norms = [module for module in model.modules() if isinstance(module, nn.modules.batchnorm._BatchNorm)]
    if not batch_norms:
        return
    momenta = {module: module.momentum for module in batch_norms}
    for module in batch_norms:
        module.reset_running_stats()
        module.momentum = None
    model.train()
    for raw_batch, size, *_ in loader:
        model(raw_batch.to(device), size.to(device))
    for module, momentum in momenta.items():
        module.momentum = momentum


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


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = list(rows[0])
    for row in rows[1:]:
        fieldnames.extend(key for key in row if key not in fieldnames)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Leakage-safe five-member teacher distillation into one shape CNN")
    parser.add_argument("--split-config", type=Path, default=Path("configs/shape_grouped_12_train_3_test.json"))
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/modeling/shape_cnn_distillation_grouped_12_3"))
    parser.add_argument("--n-kernels", type=int, default=5000)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--temperatures", nargs="+", type=float, default=[2.0, 3.0, 4.0])
    parser.add_argument("--hard-weight", type=float, default=0.6)
    parser.add_argument("--fold-limit", type=int)
    args = parser.parse_args()

    split_config = json.loads(args.split_config.read_text(encoding="utf-8"))
    seed = int(split_config["random_seed"])
    test_groups = [fold["test_participants"] for fold in split_config["folds"]]
    device = torch.device("cuda")
    _, preprocessing = load_preprocessing_config(Path("configs/preprocessing.json"))
    records = load_shape_window_index(
        Path("artifacts/segmentation/segments.csv"), preprocessing.sampling_rate_hz,
        0.5, 0.25, "SPH", ("cuboid", "cylinder", "sphere"), {"pass", "warning"}, None,
    )
    indices = np.arange(len(records), dtype=np.int64)
    print(f"materializing {len(records)} windows", flush=True)
    raw, _ = materialize_windows(
        Path("."), records, indices, Path("configs/preprocessing.json"),
        ("EDC", "FCR", "FDS", "FCU"), True,
    )
    shape_y = np.asarray([("cuboid", "cylinder", "sphere").index(record.shape) for record in records], dtype=np.int64)
    size_y = np.asarray([SIZE_TO_INDEX[record.size_mm] for record in records], dtype=np.int64)
    classic_x, _, _, _, _, classic_metadata = load_data(Path("artifacts/features/features_500ms_50pct_overlap.csv"))
    classic_alignment = _feature_alignment(records, classic_metadata)
    splits = participant_group_folds(records, test_groups)
    if args.fold_limit is not None:
        splits = splits[: args.fold_limit]

    args.output_root.mkdir(parents=True, exist_ok=True)
    cache_root = args.output_root / "teacher_cache"
    prediction_rows: dict[str, list[dict[str, object]]] = {"distilled": [], "distilled_swa": []}
    fold_rows: list[dict[str, object]] = []

    for fold, (test_group, outer_train, test_idx) in enumerate(splits, 1):
        fit_idx, validation_idx, validation_participants = choose_validation_participants(
            records, outer_train, 3, seed + fold
        )
        fit_teacher = _teacher_targets(
            cache_root=cache_root, fold=fold, stage="fit", indices=fit_idx, records=records,
            raw=raw, shape_y=shape_y, size_y=size_y, classic_x=classic_x,
            classic_alignment=classic_alignment, n_kernels=args.n_kernels, n_jobs=args.n_jobs, device=device,
        )
        selection_mean, selection_std = fit_channel_normalization(raw[fit_idx])
        validation_loader = _distill_loader(
            raw, validation_idx, selection_mean, selection_std, size_y, shape_y,
            np.full((len(validation_idx), 3), 1 / 3, dtype=np.float32), False,
        )

        candidates: list[tuple[float, float, int]] = []
        for temperature in args.temperatures:
            fold_seed = seed + fold
            _seed(fold_seed)
            fit_loader = _distill_loader(
                raw, fit_idx, selection_mean, selection_std, size_y, shape_y, fit_teacher, True
            )
            model = ShapeVariantModel("size_specific_mixup").to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-5
            )
            scaler = torch.amp.GradScaler("cuda")
            best_score, best_epoch, stale = -1.0, 1, 0
            for epoch in range(1, 61):
                _train_distill_epoch(
                    model, fit_loader, optimizer, scaler, device, temperature, args.hard_weight
                )
                probability = _predict_distill(model, validation_loader, device)
                truth, predicted, _ = _aggregate_probabilities(records, validation_idx, probability, "file_id")
                score = float(_metrics(truth, predicted, 3)["macro_f1"])
                scheduler.step(score)
                if score > best_score + 1e-8:
                    best_score, best_epoch, stale = score, epoch, 0
                else:
                    stale += 1
                if stale >= 10:
                    break
            candidates.append((best_score, temperature, best_epoch))
            print(
                f"fold {fold}: temperature={temperature:g} best_epoch={best_epoch} "
                f"validation_macro={best_score:.4f}", flush=True,
            )
            del model, optimizer, scheduler, scaler, fit_loader
            torch.cuda.empty_cache()

        best_score, selected_temperature, selected_epoch = max(
            candidates, key=lambda value: (value[0], -value[1])
        )
        full_teacher = _teacher_targets(
            cache_root=cache_root, fold=fold, stage="full", indices=outer_train, records=records,
            raw=raw, shape_y=shape_y, size_y=size_y, classic_x=classic_x,
            classic_alignment=classic_alignment, n_kernels=args.n_kernels, n_jobs=args.n_jobs, device=device,
        )
        full_mean, full_std = fit_channel_normalization(raw[outer_train])
        full_loader = _distill_loader(
            raw, outer_train, full_mean, full_std, size_y, shape_y, full_teacher, True
        )
        test_loader = _distill_loader(
            raw, test_idx, full_mean, full_std, size_y, shape_y,
            np.full((len(test_idx), 3), 1 / 3, dtype=np.float32), False,
        )

        _seed(seed + fold)
        model = ShapeVariantModel("size_specific_mixup").to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda")
        for _ in range(selected_epoch):
            _train_distill_epoch(
                model, full_loader, optimizer, scaler, device, selected_temperature, args.hard_weight
            )
        probability = _predict_distill(model, test_loader, device)
        truth, predicted, rows = _aggregate_probabilities(records, test_idx, probability, "file_id")
        result = _metrics(truth, predicted, 3)
        fold_rows.append({
            "fold": fold, "test_group": test_group, "variant": "distilled",
            "validation_participants": ",".join(validation_participants),
            "selected_temperature": selected_temperature, "selected_epoch": selected_epoch,
            "best_validation_macro_f1": best_score, **result,
        })
        prediction_rows["distilled"].extend({
            "fold": fold, "test_group": test_group, "participant": row["participant_id"],
            "file_id": row["group_id"], "y_true": row["y_true"], "y_pred": row["y_pred"],
            "probabilities": row["probabilities"],
        } for row in rows)
        torch.save(
            {"model_state": model.state_dict(), "temperature": selected_temperature,
             "selected_epoch": selected_epoch, "normalization_mean": full_mean, "normalization_std": full_std},
            args.output_root / f"fold_{fold:02d}_distilled.pt",
        )
        print(
            f"fold {fold}/{len(splits)} distilled: accuracy={result['accuracy']:.4f} "
            f"macro={result['macro_f1']:.4f}", flush=True,
        )
        del model, optimizer, scaler
        torch.cuda.empty_cache()

        total_epochs = max(20, selected_epoch + 10)
        swa_start = max(5, selected_epoch)
        _seed(seed + fold)
        swa_base = ShapeVariantModel("size_specific_mixup").to(device)
        swa_model = AveragedModel(swa_base)
        swa_optimizer = torch.optim.AdamW(swa_base.parameters(), lr=1e-3, weight_decay=1e-4)
        swa_scheduler = SWALR(swa_optimizer, swa_lr=2e-4, anneal_epochs=5)
        swa_scaler = torch.amp.GradScaler("cuda")
        for epoch in range(1, total_epochs + 1):
            _train_distill_epoch(
                swa_base, full_loader, swa_optimizer, swa_scaler, device,
                selected_temperature, args.hard_weight,
            )
            if epoch >= swa_start:
                swa_model.update_parameters(swa_base)
                swa_scheduler.step()
        _refresh_batch_norm(swa_model, full_loader, device)
        swa_probability = _predict_distill(swa_model, test_loader, device)
        swa_truth, swa_predicted, swa_rows = _aggregate_probabilities(
            records, test_idx, swa_probability, "file_id"
        )
        swa_result = _metrics(swa_truth, swa_predicted, 3)
        fold_rows.append({
            "fold": fold, "test_group": test_group, "variant": "distilled_swa",
            "validation_participants": ",".join(validation_participants),
            "selected_temperature": selected_temperature, "selected_epoch": total_epochs,
            "swa_start_epoch": swa_start, "best_validation_macro_f1": best_score, **swa_result,
        })
        prediction_rows["distilled_swa"].extend({
            "fold": fold, "test_group": test_group, "participant": row["participant_id"],
            "file_id": row["group_id"], "y_true": row["y_true"], "y_pred": row["y_pred"],
            "probabilities": row["probabilities"],
        } for row in swa_rows)
        torch.save(
            {"model_state": swa_model.module.state_dict(), "temperature": selected_temperature,
             "total_epochs": total_epochs, "swa_start_epoch": swa_start,
             "normalization_mean": full_mean, "normalization_std": full_std},
            args.output_root / f"fold_{fold:02d}_distilled_swa.pt",
        )
        print(
            f"fold {fold}/{len(splits)} distilled_swa: accuracy={swa_result['accuracy']:.4f} "
            f"macro={swa_result['macro_f1']:.4f}", flush=True,
        )
        _write_rows(args.output_root / "fold_metrics.csv", fold_rows)
        for variant, variant_rows in prediction_rows.items():
            if variant_rows:
                _write_rows(args.output_root / f"{variant}_file_predictions.csv", variant_rows)
        del swa_base, swa_model, swa_optimizer, swa_scheduler, swa_scaler
        del full_loader, test_loader, fit_teacher, full_teacher
        torch.cuda.empty_cache()

    summary: dict[str, object] = {
        "protocol": split_config["protocol"], "folds": len(splits),
        "file_count": len(prediction_rows["distilled"]),
        "teacher": "3x size-specific MiniROCKET + MixUp CNN + Extra Trees",
        "hard_weight": args.hard_weight, "temperatures": args.temperatures, "variants": {},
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
