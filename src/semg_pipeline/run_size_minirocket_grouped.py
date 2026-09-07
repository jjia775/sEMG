from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

_numba_cache = Path(tempfile.gettempdir()) / "semg_numba_cache"
_numba_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", str(_numba_cache))

from aeon.transformations.collection.convolution_based import MiniRocket  # noqa: E402

from .batch_qc import load_config as load_preprocessing_config
from .cnn_data import (
    choose_validation_participants,
    fit_channel_normalization,
    load_shape_window_index,
    materialize_windows,
    participant_group_folds,
)
from .size_regression import aggregate_predictions, regression_metrics


def _normalise(raw: np.ndarray, selected: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((raw[selected] - mean[None, :, None]) / std[None, :, None]).astype(np.float32)


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="MiniROCKET size regression on fixed participant-grouped folds")
    parser.add_argument("--split-config", type=Path, default=Path("configs/shape_grouped_12_train_3_test.json"))
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/modeling/size_minirocket_grouped_12_3"))
    parser.add_argument("--n-kernels", type=int, default=5000)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.1, 1.0, 10.0, 100.0])
    parser.add_argument("--fold-limit", type=int)
    args = parser.parse_args()

    split_config = json.loads(args.split_config.read_text(encoding="utf-8"))
    seed = int(split_config["random_seed"])
    test_groups = [fold["test_participants"] for fold in split_config["folds"]]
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
    target = np.asarray([record.size_mm for record in records], dtype=np.float64)
    file_ids = np.asarray([record.file_id for record in records], dtype=object)
    splits = participant_group_folds(records, test_groups)
    if args.fold_limit is not None:
        splits = splits[:args.fold_limit]
    args.output_root.mkdir(parents=True, exist_ok=True)
    fold_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []

    for fold_number, (test_group, outer_train, test_idx) in enumerate(splits, 1):
        fit_idx, validation_idx, validation_participants = choose_validation_participants(
            records, outer_train, 3, seed + fold_number
        )
        selection_mean, selection_std = fit_channel_normalization(raw[fit_idx])
        selection_transform = MiniRocket(n_kernels=args.n_kernels, n_jobs=args.n_jobs, random_state=seed + fold_number)
        print(f"fold {fold_number}: selection transform", flush=True)
        fit_features = selection_transform.fit_transform(_normalise(raw, fit_idx, selection_mean, selection_std)).astype(np.float32)
        validation_features = selection_transform.transform(_normalise(raw, validation_idx, selection_mean, selection_std)).astype(np.float32)
        scores: list[tuple[float, float, float]] = []
        for alpha in args.alphas:
            regressor = Ridge(alpha=alpha).fit(fit_features, target[fit_idx])
            prediction = np.clip(regressor.predict(validation_features), 30.0, 80.0)
            truth, estimate, _ = aggregate_predictions(file_ids[validation_idx], target[validation_idx], prediction)
            result = regression_metrics(truth, estimate)
            scores.append((float(result["mae_mm"]), float(result["rmse_mm"]), alpha))
        selected_alpha = min(scores)[2]
        del selection_transform, fit_features, validation_features
        gc.collect()

        full_mean, full_std = fit_channel_normalization(raw[outer_train])
        final_transform = MiniRocket(n_kernels=args.n_kernels, n_jobs=args.n_jobs, random_state=seed + fold_number)
        print(f"fold {fold_number}: final transform", flush=True)
        train_features = final_transform.fit_transform(_normalise(raw, outer_train, full_mean, full_std)).astype(np.float32)
        test_features = final_transform.transform(_normalise(raw, test_idx, full_mean, full_std)).astype(np.float32)
        regressor = Ridge(alpha=selected_alpha).fit(train_features, target[outer_train])
        prediction = np.clip(regressor.predict(test_features), 30.0, 80.0)
        truth, estimate, rows = aggregate_predictions(file_ids[test_idx], target[test_idx], prediction)
        result = regression_metrics(truth, estimate)
        fold_rows.append({
            "fold": fold_number, "test_group": test_group, "selected_alpha": selected_alpha,
            "validation_participants": ",".join(validation_participants),
            **{key: value for key, value in result.items() if key != "rounded_confusion"},
        })
        file_to_record = {records[index].file_id: records[index] for index in test_idx}
        prediction_rows.extend({
            "fold": fold_number, "test_group": test_group,
            "participant": file_to_record[str(row["group_id"])].participant_id,
            "shape": file_to_record[str(row["group_id"])].shape,
            "file_id": row.pop("group_id"), **row,
        } for row in rows)
        print(
            f"fold {fold_number}/{len(splits)} {test_group}: MAE={result['mae_mm']:.3f} "
            f"RMSE={result['rmse_mm']:.3f} within10={result['within_10mm']:.3f} "
            f"rounded_acc={result['rounded_accuracy']:.3f}", flush=True,
        )
        del final_transform, train_features, test_features, regressor
        gc.collect()
        _write_rows(args.output_root / "fold_metrics.csv", fold_rows)
        _write_rows(args.output_root / "file_predictions.csv", prediction_rows)

    truth = np.asarray([float(row["size_true_mm"]) for row in prediction_rows])
    estimate = np.asarray([float(row["size_predicted_mm"]) for row in prediction_rows])
    summary = {
        "protocol": split_config["protocol"], "folds": len(splits), "n_kernels": args.n_kernels,
        "window_count": len(records), "file_count": len(prediction_rows),
        "fold_mean_mae_mm": float(np.mean([float(row["mae_mm"]) for row in fold_rows])),
        "pooled": regression_metrics(truth, estimate),
    }
    (args.output_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
