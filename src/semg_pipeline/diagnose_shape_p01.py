from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:
    path = Path("artifacts/features/features_500ms_50pct_overlap.csv")
    metadata = {
        "window_id", "window_config", "segment_id", "file_id", "relative_path", "participant_id",
        "hand", "gender", "shape", "size_mm", "grip", "condition_key", "cycle_index",
        "segmentation_status", "segmentation_flags", "window_start_sample", "window_end_sample",
        "window_start_s", "window_end_s",
    }
    labels = ("cuboid", "cylinder", "sphere")
    label_to_index = {label: index for index, label in enumerate(labels)}
    x_rows: list[list[float]] = []
    y: list[int] = []
    participants: list[str] = []
    files: list[str] = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        feature_names = [name for name in reader.fieldnames or [] if name not in metadata]
        for row in reader:
            if row["grip"] != "SPH" or row["shape"] not in label_to_index:
                continue
            x_rows.append([float(row[name]) for name in feature_names])
            y.append(label_to_index[row["shape"]])
            participants.append(row["participant_id"])
            files.append(row["file_id"])
    x = np.asarray(x_rows, dtype=np.float32)
    y_array = np.asarray(y)
    participant_array = np.asarray(participants, dtype=object)
    file_array = np.asarray(files, dtype=object)
    train = participant_array != "P01"
    test = ~train
    results: dict[str, object] = {
        "train_window_class_counts": np.bincount(y_array[train], minlength=3).tolist(),
        "test_window_class_counts": np.bincount(y_array[test], minlength=3).tolist(),
        "test_file_class_counts": [len(set(file_array[test & (y_array == index)])) for index in range(3)],
        "models": {},
    }
    rms_columns = [index for index, name in enumerate(feature_names) if name.endswith("__rms_uv")]
    results["mean_channel_rms_uv"] = {
        "training_participants": x[train][:, rms_columns].mean(axis=0).tolist(),
        "P01_all": x[test][:, rms_columns].mean(axis=0).tolist(),
        "P01_by_shape": {
            label: x[test & (y_array == index)][:, rms_columns].mean(axis=0).tolist()
            for index, label in enumerate(labels)
        },
        "column_order": [feature_names[index] for index in rms_columns],
    }
    models = {
        "logistic_regression": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000),
        ),
        "extra_trees": make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesClassifier(
                n_estimators=300, max_features="sqrt", min_samples_leaf=2,
                class_weight="balanced_subsample", n_jobs=-1, random_state=20260829,
            ),
        ),
    }
    for name, model in models.items():
        model.fit(x[train], y_array[train])
        probability = model.predict_proba(x[test])
        grouped: dict[str, list[int]] = defaultdict(list)
        test_positions = np.flatnonzero(test)
        for local, global_index in enumerate(test_positions):
            grouped[str(file_array[global_index])].append(local)
        truth: list[int] = []
        predicted: list[int] = []
        for positions in grouped.values():
            global_index = test_positions[positions[0]]
            truth.append(int(y_array[global_index]))
            predicted.append(int(np.argmax(probability[positions].mean(axis=0))))
        results["models"][name] = {
            "file_macro_f1": float(f1_score(truth, predicted, average="macro", zero_division=0)),
            "file_balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
            "class_recall": recall_score(truth, predicted, labels=[0, 1, 2], average=None, zero_division=0).tolist(),
            "confusion_matrix": confusion_matrix(truth, predicted, labels=[0, 1, 2]).tolist(),
            "predicted_class_counts": np.bincount(predicted, minlength=3).tolist(),
        }
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
