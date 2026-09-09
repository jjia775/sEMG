from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset, WeightedRandomSampler

from .batch_qc import load_config as load_preprocessing_config
from .cnn_data import (
    apply_window_channel_rms_normalization,
    apply_window_channel_robust_normalization,
    apply_window_joint_rms_normalization,
    fit_channel_normalization,
    load_shape_phase_window_index,
    load_shape_window_index,
    materialize_windows,
)
from .cnn_models import ShapeVariantModel
from .run_shape_cnn import _aggregate_probabilities, _metrics
from .run_shape_within_participant_cv import SIZE_TO_INDEX, _seed


SHAPE_NAMES = ("cuboid", "cylinder", "sphere")
NORMALIZATION_MODES = (
    "training_channel_zscore",
    "cycle_rest_rms_then_training_channel_zscore",
    "window_joint_rms_then_training_channel_zscore",
    "window_channel_rms_then_training_channel_zscore",
    "window_channel_robust_then_training_channel_zscore",
)


class _SessionShiftDataset(Dataset):
    """Apply small electrode/session-like perturbations to training windows."""

    def __init__(
        self, raw: np.ndarray, sizes: np.ndarray, shapes: np.ndarray,
        domains: np.ndarray | None = None,
    ) -> None:
        self.raw = torch.from_numpy(raw)
        self.sizes = torch.from_numpy(sizes)
        self.shapes = torch.from_numpy(shapes)
        self.domains = None if domains is None else torch.from_numpy(domains)

    def __len__(self) -> int:
        return len(self.raw)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        window = self.raw[index].clone()
        overall_gain = torch.empty(1).uniform_(0.8, 1.25)
        channel_gain = torch.empty(window.shape[0], 1).uniform_(0.75, 1.33)
        window.mul_(overall_gain * channel_gain)
        if bool(torch.rand(()) < 0.5):
            window.add_(torch.randn_like(window) * 0.02)
        shift = int(torch.randint(-30, 31, ()).item())
        window = torch.roll(window, shifts=shift, dims=1)
        if bool(torch.rand(()) < 0.1):
            channel = int(torch.randint(0, window.shape[0], ()).item())
            window[channel].mul_(float(torch.empty(1).uniform_(0.0, 0.2).item()))
        values = (window, self.sizes[index], self.shapes[index])
        if self.domains is None:
            return values
        return (*values, self.domains[index])


def _loader(
    raw: np.ndarray,
    selected: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    size_y: np.ndarray,
    shape_y: np.ndarray,
    shuffle: bool,
    augmentation: str = "none",
    balance_keys: np.ndarray | None = None,
    domain_y: np.ndarray | None = None,
) -> DataLoader:
    normalized = ((raw[selected] - mean[None, :, None]) / std[None, :, None]).astype(np.float32)
    if augmentation == "session_shift":
        dataset: Dataset = _SessionShiftDataset(
            normalized, size_y[selected], shape_y[selected],
            None if domain_y is None else domain_y[selected],
        )
    elif augmentation == "none":
        tensors = [
            torch.from_numpy(normalized), torch.from_numpy(size_y[selected]),
            torch.from_numpy(shape_y[selected]),
        ]
        if domain_y is not None:
            tensors.append(torch.from_numpy(domain_y[selected]))
        dataset = TensorDataset(*tensors)
    else:
        raise ValueError(f"Unknown augmentation: {augmentation}")
    sampler = None
    if balance_keys is not None:
        selected_keys = [tuple(balance_keys[int(index)]) for index in selected]
        counts: dict[tuple[object, ...], int] = {}
        for key in selected_keys:
            counts[key] = counts.get(key, 0) + 1
        weights = torch.as_tensor(
            [1.0 / counts[key] for key in selected_keys], dtype=torch.double
        )
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
    return DataLoader(
        dataset,
        batch_size=128,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        pin_memory=True,
    )


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _early_stopping_state(
    scores: list[float], minimum_epoch: int, patience: int, minimum_delta: float
) -> tuple[int, float, bool]:
    """Return the best eligible epoch, score, and whether patience is exhausted."""
    if minimum_epoch < 1:
        raise ValueError("minimum_epoch must be at least 1")
    if patience < 1:
        raise ValueError("patience must be at least 1")
    best_epoch = minimum_epoch
    best_score = -float("inf")
    stale = 0
    for epoch, score in enumerate(scores, 1):
        if epoch < minimum_epoch:
            continue
        if score > best_score + minimum_delta:
            best_epoch = epoch
            best_score = score
            stale = 0
        else:
            stale += 1
    return best_epoch, best_score, stale >= patience


def _train_epoch(
    model: ShapeVariantModel,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    criterion: nn.Module,
    device: torch.device,
    coral_weight: float = 0.0,
    supcon_weight: float = 0.0,
    supcon_temperature: float = 0.1,
) -> None:
    model.train()
    for batch in loader:
        batch_raw, batch_size, batch_shape = batch[:3]
        batch_domain = batch[3].to(device) if len(batch) == 4 else None
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits, embedding = model(batch_raw.to(device), batch_size.to(device))
            loss = criterion(logits, batch_shape.to(device))
            if coral_weight > 0:
                if embedding is None or batch_domain is None:
                    raise ValueError("CORAL requires an embedding-returning model and domain labels")
                loss = loss + coral_weight * _coral_loss(embedding, batch_domain)
            if supcon_weight > 0:
                if embedding is None or batch_domain is None:
                    raise ValueError("Cross-session SupCon requires embeddings and domain labels")
                loss = loss + supcon_weight * _cross_session_supcon_loss(
                    embedding,
                    batch_shape.to(device),
                    batch_size.to(device),
                    batch_domain,
                    supcon_temperature,
                )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()


def _coral_loss(embedding: torch.Tensor, domains: torch.Tensor) -> torch.Tensor:
    means: list[torch.Tensor] = []
    covariances: list[torch.Tensor] = []
    for domain in torch.unique(domains):
        values = embedding[domains == domain]
        if len(values) < 2:
            continue
        mean = values.mean(dim=0)
        means.append(mean)
        centered = values - mean
        covariances.append(centered.T @ centered / (len(values) - 1))
    if len(means) < 2:
        return embedding.sum() * 0.0
    return (
        torch.stack(means).var(dim=0, unbiased=False).mean()
        + torch.stack(covariances).var(dim=0, unbiased=False).mean()
    )


def _cross_session_supcon_loss(
    embedding: torch.Tensor,
    shapes: torch.Tensor,
    sizes: torch.Tensor,
    domains: torch.Tensor,
    temperature: float = 0.1,
) -> torch.Tensor:
    """Pull matched shape/size examples together only across sessions."""
    if temperature <= 0:
        raise ValueError("SupCon temperature must be positive")
    normalized = nn.functional.normalize(embedding, dim=1)
    logits = normalized @ normalized.T / temperature
    self_mask = torch.eye(len(embedding), dtype=torch.bool, device=embedding.device)
    positive = (
        shapes[:, None].eq(shapes[None, :])
        & sizes[:, None].eq(sizes[None, :])
        & domains[:, None].ne(domains[None, :])
        & ~self_mask
    )
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    exp_logits = torch.exp(logits).masked_fill(self_mask, 0.0)
    log_probability = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))
    positive_count = positive.sum(dim=1)
    valid = positive_count > 0
    if not bool(valid.any()):
        return embedding.sum() * 0.0
    mean_positive_log_probability = (
        (log_probability * positive).sum(dim=1)[valid] / positive_count[valid]
    )
    return -mean_positive_log_probability.mean()


@torch.no_grad()
def _predict(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    output: list[np.ndarray] = []
    for batch in loader:
        raw, size = batch[:2]
        logits, _ = model(raw.to(device), size.to(device))
        output.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(output)


def _apply_input_normalization(raw: np.ndarray, mode: str) -> np.ndarray:
    if mode in {"training_channel_zscore", "cycle_rest_rms_then_training_channel_zscore"}:
        return raw
    if mode == "window_joint_rms_then_training_channel_zscore":
        return apply_window_joint_rms_normalization(raw)
    if mode == "window_channel_rms_then_training_channel_zscore":
        return apply_window_channel_rms_normalization(raw)
    if mode == "window_channel_robust_then_training_channel_zscore":
        return apply_window_channel_robust_normalization(raw)
    raise ValueError(f"Unknown normalization mode: {mode}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train hand-specific shape CNNs on selected sessions and test a held-out session."
    )
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--segments", type=Path, required=True)
    parser.add_argument("--preprocessing-config", type=Path, default=Path("configs/preprocessing.json"))
    parser.add_argument("--train-participant", action="append", required=True)
    parser.add_argument("--test-participant", required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument(
        "--phase",
        choices=("stable_all", "onset", "transition", "early_hold", "late_hold"),
        default="stable_all",
        help="Signal phase used as CNN input; non-stable modes use one window per cycle.",
    )
    parser.add_argument(
        "--epoch-selection", choices=("cross_session", "fixed"), default="cross_session"
    )
    parser.add_argument("--early-stopping-patience", type=int, default=10)
    parser.add_argument("--minimum-selection-epoch", type=int, default=5)
    parser.add_argument("--early-stopping-min-delta", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20260907)
    parser.add_argument(
        "--variant",
        choices=(
            "ordinary", "size_embedding", "size_embedding_groupnorm",
            "size_embedding_small_groupnorm",
            "size_embedding_groupnorm_coral",
            "size_embedding_groupnorm_supcon",
        ),
        default="size_embedding",
    )
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--coral-weight", type=float, default=0.0)
    parser.add_argument("--supcon-weight", type=float, default=0.0)
    parser.add_argument("--supcon-temperature", type=float, default=0.1)
    parser.add_argument(
        "--normalization-mode", choices=NORMALIZATION_MODES,
        default="training_channel_zscore",
    )
    parser.add_argument("--augmentation", choices=("none", "session_shift"), default="none")
    parser.add_argument(
        "--sampling", choices=("shuffle", "session_shape_size_balanced"), default="shuffle"
    )
    parser.add_argument("--unnamed-logical-channels", type=int, nargs=4)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires CUDA")
    if args.minimum_selection_epoch > args.epochs:
        raise ValueError("minimum-selection-epoch cannot exceed epochs")

    train_participants = tuple(sorted(set(args.train_participant)))
    if args.epoch_selection == "cross_session" and len(train_participants) < 2:
        raise ValueError("Cross-session early stopping requires at least two training sessions")
    if args.test_participant in train_participants:
        raise ValueError("Test participant/session must not appear in training participants/sessions")

    _seed(args.seed)
    device = torch.device("cuda")
    _, preprocessing = load_preprocessing_config(args.preprocessing_config)
    if args.phase == "stable_all":
        records = load_shape_window_index(
            args.segments,
            preprocessing.sampling_rate_hz,
            0.5,
            0.25,
            "SPH",
            SHAPE_NAMES,
            {"pass", "warning"},
            None,
        )
    else:
        records = load_shape_phase_window_index(
            args.segments,
            preprocessing.sampling_rate_hz,
            args.phase,
            "SPH",
            SHAPE_NAMES,
            {"pass", "warning"},
            None,
        )
    available = {record.participant_id for record in records}
    missing = set(train_participants + (args.test_participant,)) - available
    if missing:
        raise ValueError(f"Requested participant/session IDs missing from segments: {sorted(missing)}")

    indices = np.arange(len(records), dtype=np.int64)
    print(f"materializing {len(records)} windows", flush=True)
    raw, _ = materialize_windows(
        args.project_root,
        records,
        indices,
        args.preprocessing_config,
        ("EDC", "FCR", "FDS", "FCU"),
        True,
        tuple(args.unnamed_logical_channels) if args.unnamed_logical_channels else None,
        cycle_rest_rms_normalization=(
            args.normalization_mode == "cycle_rest_rms_then_training_channel_zscore"
        ),
    )
    raw = _apply_input_normalization(raw, args.normalization_mode)
    shape_y = np.asarray([SHAPE_NAMES.index(record.shape) for record in records], dtype=np.int64)
    size_y = np.asarray([SIZE_TO_INDEX[record.size_mm] for record in records], dtype=np.int64)
    participant_y = np.asarray([record.participant_id for record in records], dtype=object)
    hand_y = np.asarray([record.hand for record in records], dtype=object)
    session_names = sorted({record.participant_id for record in records})
    session_to_index = {name: index for index, name in enumerate(session_names)}
    domain_y = np.asarray(
        [session_to_index[record.participant_id] for record in records], dtype=np.int64
    )
    balance_keys = np.asarray(
        [(record.participant_id, record.shape, record.size_mm) for record in records],
        dtype=object,
    )

    args.output_root.mkdir(parents=True, exist_ok=True)
    checkpoint_root = args.output_root / "checkpoints"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    metric_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    selection_rows: list[dict[str, object]] = []
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    for hand_position, hand in enumerate(("L", "R")):
        fit_idx = np.flatnonzero(np.isin(participant_y, train_participants) & (hand_y == hand))
        test_idx = np.flatnonzero((participant_y == args.test_participant) & (hand_y == hand))
        fit_files = sorted({records[int(index)].file_id for index in fit_idx})
        test_files = sorted({records[int(index)].file_id for index in test_idx})
        if set(fit_files) & set(test_files):
            raise AssertionError("File leakage between training and test sessions")
        if set(np.unique(shape_y[fit_idx])) != {0, 1, 2} or set(np.unique(shape_y[test_idx])) != {0, 1, 2}:
            raise ValueError(f"All shape classes are required for hand {hand}")

        selected_epoch = args.epochs
        best_selection_score: float | None = None
        stopped_epoch = args.epochs
        if args.epoch_selection == "cross_session":
            # Select the epoch without looking at P00. Each training session is
            # held out in turn, so the stopping signal measures session transfer.
            selection_runs: list[dict[str, object]] = []
            for validation_position, validation_session in enumerate(train_participants):
                inner_fit_idx = np.flatnonzero(
                    np.isin(participant_y, tuple(
                        p for p in train_participants if p != validation_session
                    )) & (hand_y == hand)
                )
                validation_idx = np.flatnonzero(
                    (participant_y == validation_session) & (hand_y == hand)
                )
                inner_mean, inner_std = fit_channel_normalization(raw[inner_fit_idx])
                _seed(args.seed + hand_position * 100 + validation_position)
                selection_model = ShapeVariantModel(args.variant, dropout=args.dropout).to(device)
                selection_runs.append({
                    "validation_session": validation_session,
                    "validation_idx": validation_idx,
                    "fit_loader": _loader(
                        raw, inner_fit_idx, inner_mean, inner_std, size_y, shape_y, True,
                        args.augmentation,
                        balance_keys if args.sampling == "session_shape_size_balanced" else None,
                        domain_y,
                    ),
                    "validation_loader": _loader(
                        raw, validation_idx, inner_mean, inner_std, size_y, shape_y, False
                    ),
                    "model": selection_model,
                    "optimizer": torch.optim.AdamW(
                        selection_model.parameters(), lr=1e-3, weight_decay=1e-4
                    ),
                    "scaler": torch.amp.GradScaler("cuda"),
                })

            mean_selection_scores: list[float] = []
            selected_epoch = args.minimum_selection_epoch
            best_selection_score = -float("inf")
            for epoch in range(1, args.epochs + 1):
                session_scores: dict[str, float] = {}
                for run in selection_runs:
                    _train_epoch(
                        run["model"], run["fit_loader"], run["optimizer"],
                        run["scaler"], criterion, device, args.coral_weight,
                        args.supcon_weight, args.supcon_temperature,
                    )
                    validation_probability = _predict(
                        run["model"], run["validation_loader"], device
                    )
                    validation_idx = run["validation_idx"]
                    validation_truth, validation_predicted, _ = _aggregate_probabilities(
                        records, validation_idx, validation_probability, "file_id"
                    )
                    session_scores[str(run["validation_session"])] = float(
                        _metrics(validation_truth, validation_predicted, 3)["macro_f1"]
                    )
                mean_score = float(np.mean(list(session_scores.values())))
                mean_selection_scores.append(mean_score)
                selected_epoch, best_selection_score, should_stop = _early_stopping_state(
                    mean_selection_scores,
                    args.minimum_selection_epoch,
                    args.early_stopping_patience,
                    args.early_stopping_min_delta,
                )
                selection_rows.append({
                    "hand": hand,
                    "epoch": epoch,
                    **{
                        f"validation_{session}_macro_f1": session_scores[session]
                        for session in train_participants
                    },
                    "mean_validation_macro_f1": mean_score,
                    "best_epoch_so_far": selected_epoch,
                    "best_score_so_far": best_selection_score,
                })
                if should_stop:
                    stopped_epoch = epoch
                    break
            del selection_runs, run, selection_model
            torch.cuda.empty_cache()

        _seed(args.seed + hand_position)
        mean, std = fit_channel_normalization(raw[fit_idx])
        fit_loader = _loader(
            raw, fit_idx, mean, std, size_y, shape_y, True, args.augmentation,
            balance_keys if args.sampling == "session_shape_size_balanced" else None,
            domain_y,
        )
        fit_eval_loader = _loader(
            raw, fit_idx, mean, std, size_y, shape_y, False, domain_y=domain_y
        )
        test_loader = _loader(
            raw, test_idx, mean, std, size_y, shape_y, False, domain_y=domain_y
        )
        model = ShapeVariantModel(args.variant, dropout=args.dropout).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda")
        for _ in range(selected_epoch):
            _train_epoch(
                model, fit_loader, optimizer, scaler, criterion, device,
                args.coral_weight, args.supcon_weight, args.supcon_temperature,
            )

        fit_probability = _predict(model, fit_eval_loader, device)
        fit_truth, fit_predicted, _ = _aggregate_probabilities(records, fit_idx, fit_probability, "file_id")
        train_metrics = _metrics(fit_truth, fit_predicted, 3)
        test_probability = _predict(model, test_loader, device)
        truth, predicted, rows = _aggregate_probabilities(records, test_idx, test_probability, "file_id")
        test_metrics = _metrics(truth, predicted, 3)

        torch.save({
            "state_dict": model.state_dict(),
            "train_participants": train_participants,
            "test_participant": args.test_participant,
            "hand": hand,
            "selected_epoch": selected_epoch,
            "maximum_epochs": args.epochs,
            "early_stopped_epoch": stopped_epoch,
            "best_cross_session_validation_macro_f1": best_selection_score,
            "early_stopping_patience": args.early_stopping_patience,
            "seed": args.seed + hand_position,
            "variant": args.variant,
            "normalization_mode": args.normalization_mode,
            "phase": args.phase,
            "epoch_selection": args.epoch_selection,
            "augmentation": args.augmentation,
            "sampling": args.sampling,
            "dropout": args.dropout,
            "label_smoothing": args.label_smoothing,
            "coral_weight": args.coral_weight,
            "supcon_weight": args.supcon_weight,
            "supcon_temperature": args.supcon_temperature,
            "shape_names": SHAPE_NAMES,
            "size_to_index": SIZE_TO_INDEX,
            "channel_mean": mean,
            "channel_std": std,
            "fit_files": fit_files,
            "test_files": test_files,
        }, checkpoint_root / f"train_{'_'.join(train_participants)}_test_{args.test_participant}_{hand}.pt")

        metric_rows.append({
            "hand": hand,
            "train_participants": "+".join(train_participants),
            "test_participant": args.test_participant,
            "train_files": len(fit_files),
            "test_files": len(test_files),
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "selected_epoch": selected_epoch,
            "early_stopped_epoch": stopped_epoch,
            "best_cross_session_validation_macro_f1": best_selection_score,
            "accuracy": test_metrics["accuracy"],
            "macro_f1": test_metrics["macro_f1"],
            "balanced_accuracy": test_metrics["balanced_accuracy"],
            "accuracy_gap": train_metrics["accuracy"] - test_metrics["accuracy"],
        })
        prediction_rows.extend({"hand": hand, **row} for row in rows)
        print(
            f"{hand}: selected_epoch={selected_epoch} stopped_epoch={stopped_epoch} "
            f"train_acc={train_metrics['accuracy']:.4f} "
            f"test_acc={test_metrics['accuracy']:.4f} macro={test_metrics['macro_f1']:.4f}",
            flush=True,
        )

    _write_rows(args.output_root / "hand_metrics.csv", metric_rows)
    _write_rows(args.output_root / "file_predictions.csv", prediction_rows)
    _write_rows(args.output_root / "early_stopping_history.csv", selection_rows)
    if len(prediction_rows) != len({row["group_id"] for row in prediction_rows}):
        raise ValueError("Each held-out test file must appear exactly once")
    pooled_truth = np.asarray([int(row["y_true"]) for row in prediction_rows])
    pooled_predicted = np.asarray([int(row["y_pred"]) for row in prediction_rows])
    pooled = _metrics(pooled_truth, pooled_predicted, 3)
    summary = {
        "evaluation": "cross_session_hand_specific_train_sessions_test_session",
        "train_participants_as_sessions": list(train_participants),
        "test_participant_as_session": args.test_participant,
        "same_physical_participant": True,
        "variant": args.variant,
        "normalization_mode": args.normalization_mode,
        "phase": args.phase,
        "epoch_selection": args.epoch_selection,
        "augmentation": args.augmentation,
        "sampling": args.sampling,
        "dropout": args.dropout,
        "label_smoothing": args.label_smoothing,
        "coral_weight": args.coral_weight,
        "supcon_weight": args.supcon_weight,
        "supcon_temperature": args.supcon_temperature,
        "maximum_epochs": args.epochs,
        "early_stopping": {
            "validation": "bidirectional_leave_one_training_session_out_mean_macro_f1",
            "minimum_selection_epoch": args.minimum_selection_epoch,
            "patience": args.early_stopping_patience,
            "minimum_delta": args.early_stopping_min_delta,
            "test_session_used_for_selection": False,
        },
        "seed": args.seed,
        "train_file_count": int(sum(int(row["train_files"]) for row in metric_rows)),
        "test_file_count": len(prediction_rows),
        "hand_results": metric_rows,
        "pooled": pooled,
    }
    (args.output_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
