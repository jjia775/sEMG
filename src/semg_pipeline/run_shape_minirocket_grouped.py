from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.metrics import log_loss
from sklearn.linear_model import SGDClassifier

# Numba otherwise attempts to create its cache beside a protected Python runtime.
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
from .run_shape_cnn import _aggregate_probabilities, _metrics


VARIANTS = ("shared", "size_specific")
SIZE_TO_INDEX = {size: index for index, size in enumerate((30, 40, 50, 60, 70, 80))}


def _normalise(raw: np.ndarray, selected: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((raw[selected] - mean[None, :, None]) / std[None, :, None]).astype(np.float32)


def _fit_classifiers(
    features: np.ndarray,
    labels: np.ndarray,
    sizes: np.ndarray,
    variant: str,
    alpha: float,
    seed: int,
) -> list[SGDClassifier]:
    classifiers: list[SGDClassifier] = []
    group_values = range(6) if variant == "size_specific" else (None,)
    for group_position, size_value in enumerate(group_values):
        selected = np.ones(len(labels), dtype=bool) if size_value is None else sizes == size_value
        classifier = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=alpha,
            max_iter=2000,
            tol=1e-4,
            random_state=seed + group_position,
            average=True,
        )
        classifier.fit(features[selected], labels[selected])
        if not np.array_equal(classifier.classes_, np.arange(3)):
            raise ValueError(f"Classifier {variant}/{size_value} did not observe all shape classes")
        classifiers.append(classifier)
    return classifiers


def _safe_probabilities(classifier: SGDClassifier, features: np.ndarray, temperature: float) -> np.ndarray:
    scores = np.asarray(classifier.decision_function(features), dtype=np.float64)
    scores = np.nan_to_num(scores, nan=0.0, posinf=50.0, neginf=-50.0)
    values = expit(np.clip(scores / temperature, -50.0, 50.0))
    denominator = values.sum(axis=1, keepdims=True)
    return (values / np.maximum(denominator, 1e-12)).astype(np.float32)


def _predict_probabilities(
    classifiers: list[SGDClassifier], features: np.ndarray, sizes: np.ndarray, variant: str,
    temperature: float,
) -> np.ndarray:
    if variant == "shared":
        return _safe_probabilities(classifiers[0], features, temperature)
    output = np.empty((len(features), 3), dtype=np.float32)
    for size_value, classifier in enumerate(classifiers):
        selected = sizes == size_value
        output[selected] = _safe_probabilities(classifier, features[selected], temperature)
    return output


def _file_log_loss(rows: list[dict[str, object]]) -> float:
    truth = np.asarray([int(row["y_true"]) for row in rows])
    probability = np.asarray([json.loads(str(row["probabilities"])) for row in rows], dtype=np.float64)
    probability /= probability.sum(axis=1, keepdims=True)
    return float(log_loss(truth, probability, labels=[0, 1, 2]))


def _participant_metrics(rows: list[dict[str, object]]) -> dict[str, float]:
    values: dict[str, list[float]] = {"accuracy": [], "macro_f1": [], "balanced_accuracy": []}
    participants = sorted({str(row["participant_id"]) for row in rows})
    for participant in participants:
        selected = [row for row in rows if str(row["participant_id"]) == participant]
        truth = np.asarray([int(row["y_true"]) for row in selected])
        predicted = np.asarray([int(row["y_pred"]) for row in selected])
        result = _metrics(truth, predicted, 3)
        for key in values:
            values[key].append(float(result[key]))
    return {f"participant_mean_{key}": float(np.mean(value)) for key, value in values.items()}


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="MiniROCKET shape models on fixed 12-train/3-test folds")
    parser.add_argument("--split-config", type=Path, default=Path("configs/shape_grouped_12_train_3_test.json"))
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/modeling/shape_minirocket_grouped_12_3"))
    parser.add_argument("--n-kernels", type=int, default=10000)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--fold-limit", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--alphas", nargs="+", type=float, default=[1e-5, 1e-4, 1e-3])
    parser.add_argument("--temperatures", nargs="+", type=float, default=[0.25, 0.5, 1.0, 2.0, 4.0])
    args = parser.parse_args()

    split_config = json.loads(args.split_config.read_text(encoding="utf-8"))
    split_seed = int(split_config["random_seed"])
    seed = split_seed if args.seed is None else args.seed
    test_groups = [fold["test_participants"] for fold in split_config["folds"]]
    _, preprocessing = load_preprocessing_config(Path("configs/preprocessing.json"))
    records = load_shape_window_index(
        Path("artifacts/segmentation/segments.csv"),
        preprocessing.sampling_rate_hz,
        0.5,
        0.25,
        "SPH",
        ("cuboid", "cylinder", "sphere"),
        {"pass", "warning"},
        None,
    )
    indices = np.arange(len(records), dtype=np.int64)
    print(f"materializing {len(records)} windows", flush=True)
    raw, _ = materialize_windows(
        Path("."), indices=indices, records=records, preprocessing_config_path=Path("configs/preprocessing.json"),
        expected_channels=("EDC", "FCR", "FDS", "FCU"), apply_notch=True,
    )
    shape_y = np.asarray([("cuboid", "cylinder", "sphere").index(record.shape) for record in records], dtype=np.int64)
    size_y = np.asarray([SIZE_TO_INDEX[record.size_mm] for record in records], dtype=np.int64)
    splits = participant_group_folds(records, test_groups)
    if args.fold_limit is not None:
        splits = splits[: args.fold_limit]

    args.output_root.mkdir(parents=True, exist_ok=True)
    fold_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []

    for fold_number, (test_group, outer_train, test_idx) in enumerate(splits, 1):
        fold_seed = seed + fold_number
        fit_idx, validation_idx, validation_participants = choose_validation_participants(
            records, outer_train, 3, split_seed + fold_number
        )
        selection_mean, selection_std = fit_channel_normalization(raw[fit_idx])
        selection_transform = MiniRocket(
            n_kernels=args.n_kernels, n_jobs=args.n_jobs, random_state=fold_seed
        )
        print(f"fold {fold_number}: fitting selection transform", flush=True)
        fit_features = selection_transform.fit_transform(
            _normalise(raw, fit_idx, selection_mean, selection_std)
        ).astype(np.float32)
        validation_features = selection_transform.transform(
            _normalise(raw, validation_idx, selection_mean, selection_std)
        ).astype(np.float32)

        selected_alphas: dict[str, float] = {}
        selected_temperatures: dict[str, float] = {}
        for variant in args.variants:
            scored: list[tuple[float, float, float, float]] = []
            for alpha in args.alphas:
                classifiers = _fit_classifiers(
                    fit_features, shape_y[fit_idx], size_y[fit_idx], variant, alpha, fold_seed
                )
                for temperature in args.temperatures:
                    probability = _predict_probabilities(
                        classifiers, validation_features, size_y[validation_idx], variant, temperature
                    )
                    truth, predicted, rows = _aggregate_probabilities(
                        records, validation_idx, probability, "file_id"
                    )
                    scored.append((
                        _metrics(truth, predicted, 3)["macro_f1"],
                        -_file_log_loss(rows),
                        alpha,
                        temperature,
                    ))
            selected = max(scored, key=lambda value: (value[0], value[1], -value[2], -value[3]))
            selected_alphas[variant] = selected[2]
            selected_temperatures[variant] = selected[3]
            print(
                f"fold {fold_number}: {variant} selected alpha={selected_alphas[variant]:g} "
                f"temperature={selected_temperatures[variant]:g}", flush=True,
            )

        del selection_transform, fit_features, validation_features
        gc.collect()
        full_mean, full_std = fit_channel_normalization(raw[outer_train])
        final_transform = MiniRocket(
            n_kernels=args.n_kernels, n_jobs=args.n_jobs, random_state=fold_seed
        )
        print(f"fold {fold_number}: fitting final transform", flush=True)
        train_features = final_transform.fit_transform(
            _normalise(raw, outer_train, full_mean, full_std)
        ).astype(np.float32)
        test_features = final_transform.transform(
            _normalise(raw, test_idx, full_mean, full_std)
        ).astype(np.float32)

        for variant in args.variants:
            classifiers = _fit_classifiers(
                train_features, shape_y[outer_train], size_y[outer_train], variant,
                selected_alphas[variant], fold_seed,
            )
            probability = _predict_probabilities(
                classifiers, test_features, size_y[test_idx], variant, selected_temperatures[variant]
            )
            truth, predicted, rows = _aggregate_probabilities(records, test_idx, probability, "file_id")
            result = _metrics(truth, predicted, 3)
            fold_rows.append({
                "fold": fold_number,
                "test_group": test_group,
                "variant": variant,
                "selected_alpha": selected_alphas[variant],
                "selected_temperature": selected_temperatures[variant],
                "validation_participants": ",".join(validation_participants),
                **result,
            })
            prediction_rows.extend({
                "fold": fold_number,
                "test_group": test_group,
                "variant": variant,
                "participant": row["participant_id"],
                "file_id": row["group_id"],
                "y_true": row["y_true"],
                "y_pred": row["y_pred"],
                "probabilities": row["probabilities"],
            } for row in rows)
            print(
                f"fold {fold_number}/{len(splits)} {test_group} {variant}: "
                f"accuracy={result['accuracy']:.4f} macro={result['macro_f1']:.4f} "
                f"bacc={result['balanced_accuracy']:.4f}",
                flush=True,
            )
        del final_transform, train_features, test_features
        gc.collect()
        _write_rows(args.output_root / "fold_metrics.csv", fold_rows)
        _write_rows(args.output_root / "file_predictions.csv", prediction_rows)

    summary: dict[str, object] = {
        "protocol": split_config["protocol"],
        "n_kernels": args.n_kernels,
        "training_seed": seed,
        "folds": len(splits),
        "window_count": len(records),
        "file_count": len({record.file_id for record in records}),
        "variants": {},
    }
    for variant in args.variants:
        selected = [row for row in prediction_rows if row["variant"] == variant]
        truth = np.asarray([int(row["y_true"]) for row in selected])
        predicted = np.asarray([int(row["y_pred"]) for row in selected])
        result: dict[str, object] = _metrics(truth, predicted, 3)
        participant_rows = [{
            "participant_id": row["participant"], "y_true": row["y_true"], "y_pred": row["y_pred"]
        } for row in selected]
        result.update(_participant_metrics(participant_rows))
        summary["variants"][variant] = result
    (args.output_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
