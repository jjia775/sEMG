from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .batch_qc import load_config as load_preprocessing_config
from .cnn_data import (
    fit_channel_normalization,
    load_shape_window_index,
    materialize_windows,
    participant_group_folds,
    participant_inner_folds,
)
from .cnn_models import ShapeVariantModel
from .run_shape_cnn import _metrics
from .run_shape_cnn_groupdro_grouped import (
    SIZE_TO_INDEX,
    _file_result,
    _initial_group_weights,
    _loader,
    _participant_metrics,
    _predict,
    _seed,
    _train_epoch,
    _write_rows,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Nested round-1 tuning for shape Participant GroupDRO")
    parser.add_argument("--split-config", type=Path, default=Path("configs/shape_grouped_12_train_3_test.json"))
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/modeling/shape_groupdro_tuning_round1_12_3"))
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--minimum-selection-epoch", type=int, default=5)
    parser.add_argument("--stability-penalty", type=float, default=0.25)
    parser.add_argument("--groupdro-rates", nargs="+", type=float, default=[0.003, 0.01, 0.03])
    parser.add_argument("--mixup-alphas", nargs="+", type=float, default=[0.1, 0.2, 0.4])
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--fold-limit", type=int)
    args = parser.parse_args()
    if not 1 <= args.minimum_selection_epoch <= args.epochs:
        raise ValueError("minimum-selection-epoch must be between 1 and epochs")

    split_config = json.loads(args.split_config.read_text(encoding="utf-8"))
    split_seed = int(split_config["random_seed"])
    training_seed = split_seed if args.seed is None else args.seed
    test_groups = [fold["test_participants"] for fold in split_config["folds"]]
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires CUDA")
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
    participant_names = sorted({record.participant_id for record in records})
    participant_to_index = {name: index for index, name in enumerate(participant_names)}
    participant_y = np.asarray([participant_to_index[record.participant_id] for record in records], dtype=np.int64)
    splits = participant_group_folds(records, test_groups)
    if args.fold_limit is not None:
        splits = splits[:args.fold_limit]
    configs = [
        (rate, alpha)
        for rate in args.groupdro_rates
        for alpha in args.mixup_alphas
    ]
    args.output_root.mkdir(parents=True, exist_ok=True)
    search_rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []

    for fold, (test_group, outer_train, test_idx) in enumerate(splits, 1):
        fold_seed = training_seed + 10000 + fold * 100
        inner_splits = participant_inner_folds(records, outer_train, 3, training_seed + fold * 97)
        fold_candidates: list[dict[str, object]] = []
        for config_position, (groupdro_rate, mixup_alpha) in enumerate(configs):
            print(
                f"fold {fold}/{len(splits)} config {config_position + 1}/{len(configs)} "
                f"rate={groupdro_rate:g} alpha={mixup_alpha:g}", flush=True,
            )
            inner_scores: list[list[float]] = []
            validation_groups: list[str] = []
            for inner_number, (fit_idx, validation_idx, validation_participants) in enumerate(inner_splits, 1):
                _seed(fold_seed + inner_number)
                mean, std = fit_channel_normalization(raw[fit_idx])
                fit_loader = _loader(
                    raw, fit_idx, mean, std, size_y, shape_y, participant_y, True, args.batch_size
                )
                validation_loader = _loader(
                    raw, validation_idx, mean, std, size_y, shape_y, participant_y, False, args.batch_size
                )
                model = ShapeVariantModel("size_specific_mixup", dropout=args.dropout).to(device)
                optimizer = torch.optim.AdamW(
                    model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
                )
                scaler = torch.amp.GradScaler("cuda")
                group_weights = _initial_group_weights(participant_y[fit_idx], len(participant_names), device)
                scores: list[float] = []
                for _ in range(args.epochs):
                    _train_epoch(
                        model, fit_loader, optimizer, scaler, device, group_weights,
                        groupdro_rate, mixup_alpha,
                    )
                    probability = _predict(model, validation_loader, device)
                    result, _ = _file_result(records, validation_idx, probability)
                    scores.append(float(result["macro_f1"]))
                inner_scores.append(scores)
                validation_groups.append(",".join(validation_participants))
                del model, optimizer, scaler, fit_loader, validation_loader, probability
                torch.cuda.empty_cache()

            score_matrix = np.asarray(inner_scores, dtype=np.float64).T
            epoch_rows: list[dict[str, float | int]] = []
            for epoch, values in enumerate(score_matrix, 1):
                mean_score = float(values.mean())
                std_score = float(values.std(ddof=0))
                epoch_rows.append({
                    "epoch": epoch,
                    "mean_macro_f1": mean_score,
                    "std_macro_f1": std_score,
                    "selection_score": mean_score - args.stability_penalty * std_score,
                })
            best = max(
                epoch_rows[args.minimum_selection_epoch - 1:],
                key=lambda row: (float(row["selection_score"]), float(row["mean_macro_f1"]), -int(row["epoch"])),
            )
            candidate = {
                "fold": fold,
                "test_group": test_group,
                "config_position": config_position,
                "groupdro_rate": groupdro_rate,
                "mixup_alpha": mixup_alpha,
                "selected_epoch": int(best["epoch"]),
                "mean_macro_f1": float(best["mean_macro_f1"]),
                "std_macro_f1": float(best["std_macro_f1"]),
                "selection_score": float(best["selection_score"]),
                "inner_validation_groups": "|".join(validation_groups),
            }
            search_rows.append(candidate)
            fold_candidates.append(candidate)
            _write_rows(args.output_root / "search_results.csv", search_rows)

        selected = max(
            fold_candidates,
            key=lambda row: (
                float(row["selection_score"]), float(row["mean_macro_f1"]),
                -int(row["config_position"]),
            ),
        )
        selected_rate = float(selected["groupdro_rate"])
        selected_alpha = float(selected["mixup_alpha"])
        selected_epoch = int(selected["selected_epoch"])
        print(
            f"fold {fold}: selected rate={selected_rate:g} alpha={selected_alpha:g} "
            f"epoch={selected_epoch} score={float(selected['selection_score']):.4f}", flush=True,
        )
        _seed(fold_seed)
        full_mean, full_std = fit_channel_normalization(raw[outer_train])
        full_loader = _loader(
            raw, outer_train, full_mean, full_std, size_y, shape_y, participant_y, True, args.batch_size
        )
        test_loader = _loader(
            raw, test_idx, full_mean, full_std, size_y, shape_y, participant_y, False, args.batch_size
        )
        model = ShapeVariantModel("size_specific_mixup", dropout=args.dropout).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
        )
        scaler = torch.amp.GradScaler("cuda")
        group_weights = _initial_group_weights(participant_y[outer_train], len(participant_names), device)
        for _ in range(selected_epoch):
            _train_epoch(
                model, full_loader, optimizer, scaler, device, group_weights,
                selected_rate, selected_alpha,
            )
        probability = _predict(model, test_loader, device)
        result, rows = _file_result(records, test_idx, probability)
        fold_rows.append({
            "fold": fold,
            "test_group": test_group,
            "selected_groupdro_rate": selected_rate,
            "selected_mixup_alpha": selected_alpha,
            "selected_epoch": selected_epoch,
            "inner_selection_score": selected["selection_score"],
            "accuracy": result["accuracy"],
            "macro_f1": result["macro_f1"],
            "balanced_accuracy": result["balanced_accuracy"],
        })
        prediction_rows.extend({
            "fold": fold,
            "test_group": test_group,
            "participant": row["participant_id"],
            "file_id": row["group_id"],
            "y_true": row["y_true"],
            "y_pred": row["y_pred"],
            "probabilities": row["probabilities"],
        } for row in rows)
        torch.save({
            "model_state": model.state_dict(),
            "variant": "size_specific_mixup_groupdro_tuned_round1",
            "selected_groupdro_rate": selected_rate,
            "selected_mixup_alpha": selected_alpha,
            "selected_epoch": selected_epoch,
            "normalization_mean": full_mean,
            "normalization_std": full_std,
            "participant_names": participant_names,
            "group_weights": group_weights.cpu(),
        }, args.output_root / f"fold_{fold:02d}.pt")
        _write_rows(args.output_root / "fold_metrics.csv", fold_rows)
        _write_rows(args.output_root / "file_predictions.csv", prediction_rows)
        print(
            f"fold {fold} test: acc={float(result['accuracy']):.4f} "
            f"macro={float(result['macro_f1']):.4f}", flush=True,
        )
        del model, optimizer, scaler, full_loader, test_loader, probability
        torch.cuda.empty_cache()

    participant_rows = _participant_metrics(prediction_rows)
    _write_rows(args.output_root / "participant_metrics.csv", participant_rows)
    truth = np.asarray([int(row["y_true"]) for row in prediction_rows])
    predicted = np.asarray([int(row["y_pred"]) for row in prediction_rows])
    pooled = _metrics(truth, predicted, 3)
    summary = {
        "protocol": split_config["protocol"],
        "training_seed": training_seed,
        "search": {
            "groupdro_rates": args.groupdro_rates,
            "mixup_alphas": args.mixup_alphas,
            "epochs": args.epochs,
            "selection": f"mean_macro_f1-{args.stability_penalty}*std_macro_f1",
        },
        "fixed": {
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "dropout": args.dropout,
            "batch_size": args.batch_size,
        },
        "folds": len(splits),
        "file_count": len(prediction_rows),
        "selected_parameters": fold_rows,
        "participant_mean_accuracy": float(np.mean([row["accuracy"] for row in participant_rows])),
        "participant_mean_macro_f1": float(np.mean([row["macro_f1"] for row in participant_rows])),
        "pooled": pooled,
    }
    (args.output_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
