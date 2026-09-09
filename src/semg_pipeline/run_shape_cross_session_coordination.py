from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

from .batch_qc import load_config as load_preprocessing_config
from .cnn_data import load_shape_phase_window_index, load_shape_window_index, materialize_windows


SESSIONS = ("P00", "P16", "P17")
SHAPES = ("cuboid", "cylinder", "sphere")
CHANNELS = ("EDC", "FCR", "FDS", "FCU")


def _matrix_log_vector(covariance: np.ndarray) -> np.ndarray:
    covariance = covariance + np.eye(len(covariance)) * 1e-5
    covariance = covariance / np.trace(covariance)
    values, vectors = np.linalg.eigh(covariance)
    matrix_log = (vectors * np.log(np.maximum(values, 1e-8))) @ vectors.T
    output: list[float] = []
    for row in range(len(covariance)):
        for column in range(row, len(covariance)):
            scale = np.sqrt(2.0) if row != column else 1.0
            output.append(float(matrix_log[row, column] * scale))
    return np.asarray(output, dtype=np.float64)


def _stable_covariance_features(raw: np.ndarray, records: list) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    names = [f"covlog_{left}_{right}" for left_index, left in enumerate(CHANNELS) for right in CHANNELS[left_index:]]
    for window, record in zip(raw, records, strict=True):
        covariance = np.cov(window, bias=False)
        vector = _matrix_log_vector(covariance)
        rows.append({"file_id": record.file_id, **dict(zip(names, vector, strict=True))})
    return pd.DataFrame(rows).groupby("file_id", as_index=False).median()


def _transition_features(raw: np.ndarray, records: list) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for window, record in zip(raw, records, strict=True):
        bins = np.array_split(window, 4, axis=1)
        bin_rms = np.stack([np.sqrt(np.mean(np.square(values), axis=1)) for values in bins], axis=1)
        channel_scale = np.sqrt(np.mean(np.square(window), axis=1)).clip(1e-8)
        relative_trajectory = bin_rms / channel_scale[:, None]
        channel_share = channel_scale / channel_scale.sum()
        values: dict[str, object] = {"file_id": record.file_id}
        for channel_index, channel in enumerate(CHANNELS):
            for bin_index in range(4):
                values[f"transition_{channel}_relative_rms_q{bin_index + 1}"] = float(
                    relative_trajectory[channel_index, bin_index]
                )
            values[f"transition_{channel}_rms_share"] = float(channel_share[channel_index])
            values[f"transition_{channel}_late_early_log_ratio"] = float(
                np.log((bin_rms[channel_index, -1] + 1e-8) / (bin_rms[channel_index, 0] + 1e-8))
            )
        correlation = np.corrcoef(window)
        for left_index, left in enumerate(CHANNELS):
            for right_index in range(left_index + 1, len(CHANNELS)):
                values[f"transition_corr_{left}_{CHANNELS[right_index]}"] = float(
                    correlation[left_index, right_index]
                )
        rows.append(values)
    return pd.DataFrame(rows).groupby("file_id", as_index=False).median()


def _metadata_and_existing_features(path: Path) -> tuple[pd.DataFrame, list[str]]:
    windows = pd.read_csv(path, low_memory=False)
    selected = windows.loc[
        windows["participant_id"].isin(SESSIONS)
        & windows["grip"].eq("SPH")
        & windows["shape"].isin(SHAPES)
    ].copy()
    feature_columns = [column for column in selected if "__" in column]
    metadata = ["file_id", "participant_id", "hand", "shape", "size_mm"]
    table = selected.groupby(metadata, as_index=False)[feature_columns].median()
    magnitude_suffixes = (
        "__mav_uv", "__rms_uv", "__sd_uv", "__variance_uv2", "__waveform_length_uv", "__total_power"
    )
    for column in feature_columns:
        if column.endswith(magnitude_suffixes):
            table[column] = np.log1p(np.maximum(table[column], 0.0))
    return table, feature_columns


def _model_candidates() -> dict[str, list[dict[str, object]]]:
    return {
        "logistic": [{"C": value} for value in (0.01, 0.1, 1.0, 10.0)],
        "rbf_svm": [
            {"C": c, "gamma": gamma}
            for c in (0.1, 1.0, 10.0)
            for gamma in ("scale", 0.01, 0.1)
        ],
        "shrinkage_lda": [{}],
    }


def _build_model(name: str, parameters: dict[str, object]):
    if name == "logistic":
        estimator = LogisticRegression(
            C=float(parameters["C"]), max_iter=5000, class_weight="balanced", random_state=20260908
        )
    elif name == "rbf_svm":
        estimator = SVC(
            C=float(parameters["C"]),
            gamma=parameters["gamma"],
            class_weight="balanced",
            probability=True,
            random_state=20260908,
        )
    elif name == "shrinkage_lda":
        estimator = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    else:
        raise ValueError(name)
    return make_pipeline(RobustScaler(quantile_range=(10.0, 90.0)), estimator)


def _select_parameters(
    table: pd.DataFrame,
    x: np.ndarray,
    train_sessions: tuple[str, str],
    hand: str,
    model_name: str,
) -> tuple[dict[str, object], float]:
    candidates = _model_candidates()[model_name]
    best_parameters = candidates[0]
    best_score = -np.inf
    hand_mask = table["hand"].eq(hand).to_numpy()
    for parameters in candidates:
        scores: list[float] = []
        for validation_session in train_sessions:
            fit_session = train_sessions[0] if validation_session == train_sessions[1] else train_sessions[1]
            fit = hand_mask & table["participant_id"].eq(fit_session).to_numpy()
            validation = hand_mask & table["participant_id"].eq(validation_session).to_numpy()
            model = _build_model(model_name, parameters)
            model.fit(x[fit], table.loc[fit, "shape"])
            scores.append(f1_score(table.loc[validation, "shape"], model.predict(x[validation]), average="macro"))
        score = float(np.mean(scores))
        if score > best_score:
            best_score = score
            best_parameters = parameters
    return best_parameters, best_score


def _evaluate_direction(
    table: pd.DataFrame,
    feature_groups: dict[str, list[str]],
    train_sessions: tuple[str, str],
    test_session: str,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    metrics: list[dict[str, object]] = []
    predictions: list[dict[str, object]] = []
    for feature_group, columns in feature_groups.items():
        size_one_hot = pd.get_dummies(table["size_mm"], prefix="size", dtype=float).to_numpy()
        x = np.column_stack([table[columns].to_numpy(dtype=float), size_one_hot])
        for model_name in _model_candidates():
            pooled_true: list[str] = []
            pooled_predicted: list[str] = []
            for hand in ("L", "R"):
                parameters, validation_score = _select_parameters(
                    table, x, train_sessions, hand, model_name
                )
                fit = table["participant_id"].isin(train_sessions).to_numpy() & table["hand"].eq(hand).to_numpy()
                test = table["participant_id"].eq(test_session).to_numpy() & table["hand"].eq(hand).to_numpy()
                model = _build_model(model_name, parameters)
                model.fit(x[fit], table.loc[fit, "shape"])
                predicted = model.predict(x[test])
                probabilities = model.predict_proba(x[test])
                probability_classes = model.classes_.tolist()
                true = table.loc[test, "shape"].to_numpy()
                pooled_true.extend(true.tolist())
                pooled_predicted.extend(predicted.tolist())
                for (_, row), output, probability in zip(
                    table.loc[test].iterrows(), predicted, probabilities, strict=True
                ):
                    ordered_probability = [
                        float(probability[probability_classes.index(shape)]) for shape in SHAPES
                    ]
                    predictions.append(
                        {
                            "train_sessions": "+".join(train_sessions),
                            "test_session": test_session,
                            "feature_group": feature_group,
                            "model": model_name,
                            "hand": hand,
                            "file_id": row["file_id"],
                            "y_true": row["shape"],
                            "y_pred": output,
                            "probabilities": json.dumps(ordered_probability, separators=(",", ":")),
                            "selected_parameters": json.dumps(parameters, separators=(",", ":")),
                            "inner_macro_f1": validation_score,
                        }
                    )
            recalls = recall_score(pooled_true, pooled_predicted, labels=SHAPES, average=None, zero_division=0)
            metrics.append(
                {
                    "train_sessions": "+".join(train_sessions),
                    "test_session": test_session,
                    "feature_group": feature_group,
                    "model": model_name,
                    "feature_count_including_size": x.shape[1],
                    "accuracy": accuracy_score(pooled_true, pooled_predicted),
                    "macro_f1": f1_score(pooled_true, pooled_predicted, average="macro"),
                    "balanced_accuracy": balanced_accuracy_score(pooled_true, pooled_predicted),
                    "cuboid_recall": recalls[0],
                    "cylinder_recall": recalls[1],
                    "sphere_recall": recalls[2],
                    "confusion_matrix": json.dumps(
                        confusion_matrix(pooled_true, pooled_predicted, labels=SHAPES).tolist(), separators=(",", ":")
                    ),
                }
            )
    return metrics, predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-session shape models using covariance and transition features")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--segments", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--preprocessing-config", type=Path, default=Path("configs/preprocessing.json"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--unnamed-logical-channels", type=int, nargs=4)
    args = parser.parse_args()
    _, preprocessing = load_preprocessing_config(args.preprocessing_config)
    stable_records = load_shape_window_index(
        args.segments, preprocessing.sampling_rate_hz, 0.5, 0.25, "SPH", SHAPES, {"pass", "warning"}
    )
    transition_records = load_shape_phase_window_index(
        args.segments, preprocessing.sampling_rate_hz, "transition", "SPH", SHAPES, {"pass", "warning"}
    )
    mapping = tuple(args.unnamed_logical_channels) if args.unnamed_logical_channels else None
    stable_raw, _ = materialize_windows(
        args.project_root, stable_records, range(len(stable_records)), args.preprocessing_config, CHANNELS, True, mapping
    )
    transition_raw, _ = materialize_windows(
        args.project_root, transition_records, range(len(transition_records)), args.preprocessing_config, CHANNELS, True, mapping
    )
    covariance = _stable_covariance_features(stable_raw, stable_records)
    transition = _transition_features(transition_raw, transition_records)
    table, existing = _metadata_and_existing_features(args.features)
    table = table.merge(covariance, on="file_id", validate="one_to_one").merge(
        transition, on="file_id", validate="one_to_one"
    )
    covariance_columns = [column for column in table if column.startswith("covlog_")]
    transition_columns = [column for column in table if column.startswith("transition_")]
    feature_groups = {
        "riemannian_covariance": covariance_columns,
        "transition_dynamics": transition_columns,
        "coordination_combined": covariance_columns + transition_columns,
        "existing_plus_coordination": existing + covariance_columns + transition_columns,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_root / "file_level_coordination_features.csv", index=False)
    all_metrics: list[dict[str, object]] = []
    all_predictions: list[dict[str, object]] = []
    for train_sessions, test_session in ((("P16", "P17"), "P00"), (("P00", "P16"), "P17")):
        metrics, predictions = _evaluate_direction(table, feature_groups, train_sessions, test_session)
        all_metrics.extend(metrics)
        all_predictions.extend(predictions)
    metrics_frame = pd.DataFrame(all_metrics).sort_values(
        ["test_session", "macro_f1", "accuracy"], ascending=[True, False, False]
    )
    metrics_frame.to_csv(args.output_root / "metrics.csv", index=False)
    pd.DataFrame(all_predictions).to_csv(args.output_root / "file_predictions.csv", index=False)
    summary = {
        "evaluation": "same_person_cross_session_hand_specific_file_level",
        "test_session_used_for_parameter_selection": False,
        "feature_groups": {key: len(value) for key, value in feature_groups.items()},
        "best_by_test_session": {
            session: metrics_frame.loc[metrics_frame["test_session"].eq(session)].iloc[0].to_dict()
            for session in ("P00", "P17")
        },
    }
    (args.output_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(metrics_frame.to_string(index=False), flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
