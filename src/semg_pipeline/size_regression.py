from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, r2_score


SIZE_VALUES = np.asarray((30.0, 40.0, 50.0, 60.0, 70.0, 80.0), dtype=np.float64)


def nearest_size(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return SIZE_VALUES[np.abs(values[:, None] - SIZE_VALUES[None, :]).argmin(axis=1)]


def concordance_correlation_coefficient(truth: np.ndarray, predicted: np.ndarray) -> float:
    truth = np.asarray(truth, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    truth_centered = truth - truth.mean()
    predicted_centered = predicted - predicted.mean()
    covariance = float(np.mean(truth_centered * predicted_centered))
    denominator = float(truth.var() + predicted.var() + (truth.mean() - predicted.mean()) ** 2)
    return 0.0 if denominator <= 0.0 else float(2.0 * covariance / denominator)


def regression_metrics(truth: np.ndarray, predicted: np.ndarray) -> dict[str, object]:
    truth = np.asarray(truth, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    if truth.shape != predicted.shape or truth.ndim != 1 or not len(truth):
        raise ValueError("truth and predicted must be equally sized, non-empty 1D arrays")
    error = predicted - truth
    absolute_error = np.abs(error)
    rounded_truth = nearest_size(truth)
    rounded_predicted = nearest_size(predicted)
    return {
        "mae_mm": float(absolute_error.mean()),
        "rmse_mm": float(np.sqrt(np.mean(error ** 2))),
        "median_ae_mm": float(np.median(absolute_error)),
        "mean_error_mm": float(error.mean()),
        "r2": float(r2_score(truth, predicted)),
        "ccc": concordance_correlation_coefficient(truth, predicted),
        "within_5mm": float(np.mean(absolute_error <= 5.0)),
        "within_10mm": float(np.mean(absolute_error <= 10.0)),
        "rounded_accuracy": float(accuracy_score(rounded_truth, rounded_predicted)),
        "rounded_macro_f1": float(f1_score(rounded_truth, rounded_predicted, labels=SIZE_VALUES, average="macro", zero_division=0)),
        "rounded_confusion": confusion_matrix(rounded_truth, rounded_predicted, labels=SIZE_VALUES).tolist(),
    }


def aggregate_predictions(
    group_ids: np.ndarray,
    truth: np.ndarray,
    predicted: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, object]]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, group_id in enumerate(group_ids):
        groups[str(group_id)].append(index)
    output_truth: list[float] = []
    output_predicted: list[float] = []
    rows: list[dict[str, object]] = []
    for group_id, positions in groups.items():
        labels = {float(truth[index]) for index in positions}
        if len(labels) != 1:
            raise ValueError(f"Conflicting size labels in {group_id}: {sorted(labels)}")
        target = labels.pop()
        estimate = float(np.mean(predicted[positions]))
        output_truth.append(target)
        output_predicted.append(estimate)
        rows.append({
            "group_id": group_id,
            "size_true_mm": target,
            "size_predicted_mm": estimate,
            "size_predicted_class_mm": float(nearest_size(np.asarray([estimate]))[0]),
            "absolute_error_mm": abs(estimate - target),
            "window_count": len(positions),
        })
    return np.asarray(output_truth), np.asarray(output_predicted), rows
