from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.special import expit
from sklearn.base import ClassifierMixin
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from .validate_features import METADATA_FIELDS


@dataclass(frozen=True)
class FeatureDataset:
    x: np.ndarray
    y: np.ndarray
    feature_names: tuple[str, ...]
    metadata: dict[str, np.ndarray]
    negative_label: str
    positive_label: str


def load_task_dataset(
    feature_path: Path,
    include_shapes: set[str],
    include_segmentation_status: set[str],
    negative_label: str,
    positive_label: str,
) -> FeatureDataset:
    rows: list[dict[str, str]] = []
    with feature_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        feature_names = tuple(field for field in fieldnames if field not in METADATA_FIELDS)
        for row in reader:
            if row["shape"] not in include_shapes:
                continue
            if row["segmentation_status"] not in include_segmentation_status:
                continue
            if row["grip"] not in {negative_label, positive_label}:
                continue
            rows.append(row)
    if not rows:
        raise ValueError("No rows matched the modeling task")

    x = np.asarray([[float(row[name]) for name in feature_names] for row in rows], dtype=np.float64)
    y = np.asarray([1 if row["grip"] == positive_label else 0 for row in rows], dtype=np.int8)
    metadata_fields = (
        "window_id", "segment_id", "file_id", "participant_id", "hand", "shape", "size_mm",
        "grip", "condition_key", "cycle_index", "segmentation_status", "segmentation_flags",
    )
    metadata = {field: np.asarray([row[field] for row in rows], dtype=object) for field in metadata_fields}
    if not np.isfinite(x).all():
        raise ValueError("Feature matrix contains non-finite values")
    return FeatureDataset(x, y, feature_names, metadata, negative_label, positive_label)


def outer_loso_splits(participants: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray]]:
    splits: list[tuple[str, np.ndarray, np.ndarray]] = []
    for participant in sorted(set(str(value) for value in participants)):
        test_index = np.flatnonzero(participants == participant)
        train_index = np.flatnonzero(participants != participant)
        if set(participants[train_index]) & set(participants[test_index]):
            raise AssertionError("Participant leakage detected in outer split")
        splits.append((participant, train_index, test_index))
    return splits


def build_pipeline(model_name: str, parameters: dict[str, Any], random_seed: int) -> Pipeline:
    k = parameters.get("k", "all")
    if model_name == "majority":
        estimator: ClassifierMixin = DummyClassifier(strategy="most_frequent")
        k = "all"
    elif model_name == "lda":
        estimator = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    elif model_name == "logistic_regression":
        estimator = LogisticRegression(
            C=float(parameters["C"]),
            class_weight="balanced",
            max_iter=2000,
            random_state=random_seed,
            solver="liblinear",
        )
    elif model_name == "linear_svm":
        estimator = LinearSVC(
            C=float(parameters["C"]),
            class_weight="balanced",
            dual="auto",
            max_iter=10000,
            random_state=random_seed,
        )
    elif model_name == "rbf_svm":
        gamma: str | float = parameters["gamma"]
        if not isinstance(gamma, str):
            gamma = float(gamma)
        estimator = SVC(
            C=float(parameters["C"]),
            gamma=gamma,
            kernel="rbf",
            class_weight="balanced",
            cache_size=2000,
            random_state=random_seed,
        )
    elif model_name == "extra_trees":
        estimator = ExtraTreesClassifier(
            n_estimators=int(parameters["n_estimators"]),
            max_features=parameters["max_features"],
            min_samples_leaf=int(parameters["min_samples_leaf"]),
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_seed,
        )
    elif model_name == "hist_gradient_boosting":
        estimator = HistGradientBoostingClassifier(
            learning_rate=float(parameters["learning_rate"]),
            max_leaf_nodes=int(parameters["max_leaf_nodes"]),
            l2_regularization=float(parameters["l2_regularization"]),
            max_iter=int(parameters["max_iter"]),
            class_weight="balanced",
            random_state=random_seed,
        )
    else:
        raise ValueError(f"Unknown model {model_name!r}")
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("selector", SelectKBest(score_func=f_classif, k=k)),
            ("classifier", estimator),
        ]
    )


def deterministic_group_subsample(
    indices: np.ndarray,
    participants: np.ndarray,
    y: np.ndarray,
    max_per_participant_class: int,
) -> np.ndarray:
    """Cap training windows per participant and class using deterministic even spacing."""
    selected: list[int] = []
    for participant in sorted(set(str(value) for value in participants[indices])):
        for target in (0, 1):
            group = indices[(participants[indices] == participant) & (y[indices] == target)]
            if len(group) > max_per_participant_class:
                positions = np.linspace(0, len(group) - 1, max_per_participant_class, dtype=int)
                group = group[positions]
            selected.extend(int(value) for value in group)
    return np.asarray(sorted(selected), dtype=np.int64)


def positive_scores(estimator: Pipeline, x: np.ndarray) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        probability = estimator.predict_proba(x)
        classes = np.asarray(estimator.classes_)
        positive_positions = np.flatnonzero(classes == 1)
        if len(positive_positions) != 1:
            raise ValueError(f"Positive class missing from fitted estimator: {classes}")
        return probability[:, int(positive_positions[0])]
    decision = np.asarray(estimator.decision_function(x), dtype=np.float64)
    return expit(np.clip(decision, -40.0, 40.0))


def aggregate_binary_scores(
    group_ids: Iterable[str],
    y_true: np.ndarray,
    positive_score: np.ndarray,
    threshold: float,
) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for group_id, truth, score in zip(group_ids, y_true, positive_score, strict=True):
        key = str(group_id)
        entry = grouped.setdefault(key, {"truth": set(), "scores": []})
        entry["truth"].add(int(truth))
        entry["scores"].append(float(score))
    output: list[dict[str, Any]] = []
    for group_id, entry in grouped.items():
        if len(entry["truth"]) != 1:
            raise ValueError(f"Conflicting labels within group {group_id!r}: {entry['truth']}")
        mean_score = float(np.mean(entry["scores"]))
        output.append(
            {
                "group_id": group_id,
                "y_true": int(next(iter(entry["truth"]))),
                "positive_score": mean_score,
                "y_pred": int(mean_score >= threshold),
                "window_count": len(entry["scores"]),
            }
        )
    return output


def classification_metrics(y_true: Iterable[int], y_pred: Iterable[int]) -> dict[str, Any]:
    truth = np.asarray(list(y_true), dtype=np.int8)
    predicted = np.asarray(list(y_pred), dtype=np.int8)
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(truth, predicted, labels=[0, 1]).tolist(),
        "sample_count": int(len(truth)),
    }


def bootstrap_mean_interval(
    values: Iterable[float], random_seed: int, resamples: int, confidence_level: float
) -> dict[str, float]:
    array = np.asarray(list(values), dtype=np.float64)
    if not len(array):
        raise ValueError("Cannot bootstrap an empty metric")
    generator = np.random.default_rng(random_seed)
    indices = generator.integers(0, len(array), size=(resamples, len(array)))
    means = np.mean(array[indices], axis=1)
    alpha = (1.0 - confidence_level) / 2.0
    return {
        "mean": float(np.mean(array)),
        "ci_low": float(np.quantile(means, alpha)),
        "ci_high": float(np.quantile(means, 1.0 - alpha)),
    }


def json_parameters(parameters: dict[str, Any]) -> str:
    return json.dumps(parameters, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
