from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np

_numba_cache = Path(tempfile.gettempdir()) / "semg_numba_cache"
_numba_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", str(_numba_cache))

from aeon.transformations.collection.convolution_based import MiniRocket  # noqa: E402

from .batch_qc import load_config as load_preprocessing_config
from .cnn_data import (
    apply_window_channel_robust_normalization,
    fit_channel_normalization,
    load_shape_window_index,
    materialize_windows,
)
from .run_shape_cnn import _aggregate_probabilities, _metrics
from .run_shape_minirocket_grouped import (
    SIZE_TO_INDEX,
    _fit_classifiers,
    _predict_probabilities,
)


SHAPES = ("cuboid", "cylinder", "sphere")


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hand-specific MiniROCKET cross-session shape baseline")
    parser.add_argument("--segments", type=Path, required=True)
    parser.add_argument("--train-participant", action="append", required=True)
    parser.add_argument("--test-participant", required=True)
    parser.add_argument("--n-kernels", type=int, default=5000)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20260907)
    parser.add_argument("--unnamed-logical-channels", type=int, nargs=4)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    train_sessions = tuple(sorted(set(args.train_participant)))
    _, preprocessing = load_preprocessing_config(Path("configs/preprocessing.json"))
    records = load_shape_window_index(
        args.segments, preprocessing.sampling_rate_hz, 0.5, 0.25,
        "SPH", SHAPES, {"pass", "warning"}, None,
    )
    indices = np.arange(len(records), dtype=np.int64)
    raw, _ = materialize_windows(
        Path("."), records, indices, Path("configs/preprocessing.json"),
        ("EDC", "FCR", "FDS", "FCU"), True,
        tuple(args.unnamed_logical_channels) if args.unnamed_logical_channels else None,
    )
    raw = apply_window_channel_robust_normalization(raw)
    shape_y = np.asarray([SHAPES.index(record.shape) for record in records], dtype=np.int64)
    size_y = np.asarray([SIZE_TO_INDEX[record.size_mm] for record in records], dtype=np.int64)
    participant_y = np.asarray([record.participant_id for record in records], dtype=object)
    hand_y = np.asarray([record.hand for record in records], dtype=object)

    args.output_root.mkdir(parents=True, exist_ok=True)
    model_root = args.output_root / "models"
    model_root.mkdir(parents=True, exist_ok=True)
    metrics_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    for hand_position, hand in enumerate(("L", "R")):
        train_idx = np.flatnonzero(np.isin(participant_y, train_sessions) & (hand_y == hand))
        test_idx = np.flatnonzero((participant_y == args.test_participant) & (hand_y == hand))
        mean, std = fit_channel_normalization(raw[train_idx])
        train_raw = ((raw[train_idx] - mean[None, :, None]) / std[None, :, None]).astype(np.float32)
        test_raw = ((raw[test_idx] - mean[None, :, None]) / std[None, :, None]).astype(np.float32)
        transform = MiniRocket(
            n_kernels=args.n_kernels, n_jobs=args.n_jobs,
            random_state=args.seed + hand_position,
        )
        train_features = transform.fit_transform(train_raw).astype(np.float32)
        test_features = transform.transform(test_raw).astype(np.float32)
        for variant in ("shared", "size_specific"):
            classifiers = _fit_classifiers(
                train_features, shape_y[train_idx], size_y[train_idx], variant,
                args.alpha, args.seed + hand_position,
            )
            probability = _predict_probabilities(
                classifiers, test_features, size_y[test_idx], variant, args.temperature
            )
            truth, predicted, rows = _aggregate_probabilities(
                records, test_idx, probability, "file_id"
            )
            result = _metrics(truth, predicted, 3)
            metrics_rows.append({"hand": hand, "variant": variant, **result})
            prediction_rows.extend({
                "hand": hand, "variant": variant, **row
            } for row in rows)
            joblib.dump(classifiers, model_root / f"{hand}_{variant}_classifiers.joblib")
            print(
                f"{hand} {variant}: accuracy={float(result['accuracy']):.4f} "
                f"macro={float(result['macro_f1']):.4f}", flush=True,
            )
        joblib.dump(transform, model_root / f"{hand}_minirocket.joblib")
        np.savez(model_root / f"{hand}_normalization.npz", mean=mean, std=std)

    _write_rows(args.output_root / "hand_metrics.csv", metrics_rows)
    _write_rows(args.output_root / "file_predictions.csv", prediction_rows)
    summary: dict[str, object] = {
        "protocol": "hand_specific_train_P16_P17_test_P00",
        "train_sessions": list(train_sessions),
        "test_session": args.test_participant,
        "test_used_for_selection": False,
        "normalization": "window_channel_robust_then_training_channel_zscore",
        "n_kernels": args.n_kernels,
        "alpha": args.alpha,
        "temperature": args.temperature,
        "seed": args.seed,
        "variants": {},
    }
    for variant in ("shared", "size_specific"):
        selected = [row for row in prediction_rows if row["variant"] == variant]
        truth = np.asarray([int(row["y_true"]) for row in selected])
        predicted = np.asarray([int(row["y_pred"]) for row in selected])
        summary["variants"][variant] = _metrics(truth, predicted, 3)
    (args.output_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
