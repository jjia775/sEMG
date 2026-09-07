from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .batch_qc import load_config as load_preprocessing_config
from .cnn_data import (
    apply_window_channel_robust_normalization,
    fit_channel_normalization,
    load_shape_window_index,
    materialize_windows,
)
from .cnn_models import ShapeVariantModel
from .run_shape_cnn import _aggregate_probabilities, _metrics
from .run_shape_cross_session_hand import _loader, _predict, _train_epoch
from .run_shape_within_participant_cv import SIZE_TO_INDEX, _seed


SHAPES = ("cuboid", "cylinder", "sphere")


def _labels(records):
    shape = np.asarray([SHAPES.index(record.shape) for record in records], dtype=np.int64)
    size = np.asarray([SIZE_TO_INDEX[record.size_mm] for record in records], dtype=np.int64)
    hand = np.asarray([record.hand for record in records], dtype=object)
    participant = np.asarray([record.participant_id for record in records], dtype=object)
    return shape, size, hand, participant


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Population-pretrained hand CNN for held-out-session shape")
    parser.add_argument("--pretrain-segments", type=Path, required=True)
    parser.add_argument("--target-segments", type=Path, required=True)
    parser.add_argument("--train-participant", action="append", required=True)
    parser.add_argument("--test-participant", required=True)
    parser.add_argument("--pretrain-epochs", type=int, default=20)
    parser.add_argument("--finetune-epochs", type=int, default=80)
    parser.add_argument("--finetune-lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20260907)
    parser.add_argument("--unnamed-logical-channels", type=int, nargs=4)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires CUDA")

    train_sessions = tuple(sorted(set(args.train_participant)))
    _, preprocessing = load_preprocessing_config(Path("configs/preprocessing.json"))
    pretrain_records = load_shape_window_index(
        args.pretrain_segments, preprocessing.sampling_rate_hz, 0.5, 0.25,
        "SPH", SHAPES, {"pass", "warning"}, None,
    )
    target_records = load_shape_window_index(
        args.target_segments, preprocessing.sampling_rate_hz, 0.5, 0.25,
        "SPH", SHAPES, {"pass", "warning"}, None,
    )
    pretrain_people = sorted({record.participant_id for record in pretrain_records})
    if set(pretrain_people) & (set(train_sessions) | {args.test_participant}):
        raise ValueError("Pretraining participants must exclude target train and test sessions")

    print(f"materializing {len(pretrain_records)} pretraining windows", flush=True)
    pretrain_raw, _ = materialize_windows(
        Path("."), pretrain_records, np.arange(len(pretrain_records)),
        Path("configs/preprocessing.json"), ("EDC", "FCR", "FDS", "FCU"), True,
    )
    print(f"materializing {len(target_records)} target windows", flush=True)
    target_raw, _ = materialize_windows(
        Path("."), target_records, np.arange(len(target_records)),
        Path("configs/preprocessing.json"), ("EDC", "FCR", "FDS", "FCU"), True,
        tuple(args.unnamed_logical_channels) if args.unnamed_logical_channels else None,
    )
    pretrain_raw = apply_window_channel_robust_normalization(pretrain_raw)
    target_raw = apply_window_channel_robust_normalization(target_raw)
    pre_shape, pre_size, pre_hand, _ = _labels(pretrain_records)
    target_shape, target_size, target_hand, target_people = _labels(target_records)

    device = torch.device("cuda")
    criterion = nn.CrossEntropyLoss()
    args.output_root.mkdir(parents=True, exist_ok=True)
    checkpoint_root = args.output_root / "checkpoints"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    metric_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    for hand_position, hand in enumerate(("L", "R")):
        _seed(args.seed + hand_position)
        pre_idx = np.flatnonzero(pre_hand == hand)
        target_train = np.flatnonzero(np.isin(target_people, train_sessions) & (target_hand == hand))
        target_test = np.flatnonzero((target_people == args.test_participant) & (target_hand == hand))
        pre_mean, pre_std = fit_channel_normalization(pretrain_raw[pre_idx])
        pre_loader = _loader(
            pretrain_raw, pre_idx, pre_mean, pre_std, pre_size, pre_shape, True
        )
        model = ShapeVariantModel("size_embedding_groupnorm").to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda")
        for _ in range(args.pretrain_epochs):
            _train_epoch(model, pre_loader, optimizer, scaler, criterion, device)

        target_mean, target_std = fit_channel_normalization(target_raw[target_train])
        train_loader = _loader(
            target_raw, target_train, target_mean, target_std,
            target_size, target_shape, True,
        )
        train_eval_loader = _loader(
            target_raw, target_train, target_mean, target_std,
            target_size, target_shape, False,
        )
        test_loader = _loader(
            target_raw, target_test, target_mean, target_std,
            target_size, target_shape, False,
        )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.finetune_lr, weight_decay=1e-4
        )
        scaler = torch.amp.GradScaler("cuda")
        for _ in range(args.finetune_epochs):
            _train_epoch(model, train_loader, optimizer, scaler, criterion, device)

        train_probability = _predict(model, train_eval_loader, device)
        train_truth, train_predicted, _ = _aggregate_probabilities(
            target_records, target_train, train_probability, "file_id"
        )
        train_result = _metrics(train_truth, train_predicted, 3)
        probability = _predict(model, test_loader, device)
        truth, predicted, rows = _aggregate_probabilities(
            target_records, target_test, probability, "file_id"
        )
        result = _metrics(truth, predicted, 3)
        metric_rows.append({
            "hand": hand,
            "train_accuracy": train_result["accuracy"],
            "accuracy": result["accuracy"],
            "macro_f1": result["macro_f1"],
            "balanced_accuracy": result["balanced_accuracy"],
            "accuracy_gap": train_result["accuracy"] - result["accuracy"],
        })
        prediction_rows.extend({"hand": hand, **row} for row in rows)
        torch.save({
            "state_dict": model.state_dict(),
            "variant": "size_embedding_groupnorm",
            "normalization": "window_channel_robust_then_target_training_channel_zscore",
            "pretraining_participants": pretrain_people,
            "train_sessions": train_sessions,
            "test_session": args.test_participant,
            "pretrain_epochs": args.pretrain_epochs,
            "finetune_epochs": args.finetune_epochs,
            "finetune_lr": args.finetune_lr,
            "target_mean": target_mean,
            "target_std": target_std,
            "hand": hand,
        }, checkpoint_root / f"pretrained_finetuned_{hand}.pt")
        print(
            f"{hand}: train={float(train_result['accuracy']):.4f} "
            f"test={float(result['accuracy']):.4f} macro={float(result['macro_f1']):.4f}",
            flush=True,
        )

    _write_rows(args.output_root / "hand_metrics.csv", metric_rows)
    _write_rows(args.output_root / "file_predictions.csv", prediction_rows)
    truth = np.asarray([int(row["y_true"]) for row in prediction_rows])
    predicted = np.asarray([int(row["y_pred"]) for row in prediction_rows])
    summary = {
        "protocol": "P01_P15_pretrain_then_P16_P17_finetune_P00_test_hand_specific",
        "pretraining_participants": pretrain_people,
        "train_sessions": list(train_sessions),
        "test_session": args.test_participant,
        "test_used_for_training_or_selection": False,
        "pretrain_epochs": args.pretrain_epochs,
        "finetune_epochs": args.finetune_epochs,
        "finetune_lr": args.finetune_lr,
        "seed": args.seed,
        "hand_results": metric_rows,
        "pooled": _metrics(truth, predicted, 3),
    }
    (args.output_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
