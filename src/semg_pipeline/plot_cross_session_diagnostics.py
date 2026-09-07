from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler


SESSIONS = ("P00", "P16", "P17")
SHAPES = ("cuboid", "cylinder", "sphere")
CHANNELS = ("EDC", "FCR", "FDS", "FCU")
SESSION_COLORS = {"P00": "#3366CC", "P16": "#E67E22", "P17": "#2A9D8F"}
SHAPE_COLORS = {"cuboid": "#7B2CBF", "cylinder": "#D95F02", "sphere": "#1B9E77"}
SHAPE_MARKERS = {"cuboid": "s", "cylinder": "^", "sphere": "o"}


def _feature_columns(frame: pd.DataFrame) -> list[str]:
    return [column for column in frame.columns if "__" in column]


def _log_skewed_magnitude_features(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    result = frame[columns].astype(float).copy()
    magnitude_suffixes = (
        "__mav_uv",
        "__rms_uv",
        "__sd_uv",
        "__variance_uv2",
        "__waveform_length_uv",
        "__total_power",
    )
    for column in columns:
        if column.endswith(magnitude_suffixes):
            result[column] = np.log1p(np.maximum(result[column].to_numpy(), 0.0))
    return result


def _file_level_table(windows: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    selected = windows.loc[
        windows["participant_id"].isin(SESSIONS)
        & windows["grip"].eq("SPH")
        & windows["shape"].isin(SHAPES)
    ].copy()
    features = _feature_columns(selected)
    metadata = [
        "file_id",
        "relative_path",
        "participant_id",
        "hand",
        "shape",
        "size_mm",
        "grip",
    ]
    file_level = selected.groupby(metadata, as_index=False, sort=True)[features].median()
    file_level["condition_id"] = (
        file_level["hand"].astype(str)
        + "_"
        + file_level["shape"].astype(str)
        + "_"
        + file_level["size_mm"].astype(int).astype(str)
    )
    file_level["session_shape"] = file_level["participant_id"] + "-" + file_level["shape"]
    return file_level, features


def _prepare_feature_matrix(file_level: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, RobustScaler]:
    transformed = _log_skewed_magnitude_features(file_level, features)
    if not np.isfinite(transformed.to_numpy()).all():
        raise ValueError("Non-finite values in the file-level feature matrix")
    scaler = RobustScaler(quantile_range=(25.0, 75.0))
    return scaler.fit_transform(transformed), scaler


def _classification_diagnostics(
    file_level: pd.DataFrame, feature_matrix: np.ndarray
) -> tuple[dict[str, object], pd.DataFrame]:
    session_true: list[str] = []
    session_pred: list[str] = []
    logo = LeaveOneGroupOut()
    for train_index, test_index in logo.split(
        feature_matrix, file_level["participant_id"], groups=file_level["condition_id"]
    ):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=3000, class_weight="balanced", random_state=20260907),
        )
        model.fit(feature_matrix[train_index], file_level.iloc[train_index]["participant_id"])
        session_true.extend(file_level.iloc[test_index]["participant_id"].tolist())
        session_pred.extend(model.predict(feature_matrix[test_index]).tolist())

    shape_rows: list[dict[str, object]] = []
    shape_true_all: list[str] = []
    shape_pred_all: list[str] = []
    for held_session in SESSIONS:
        train_mask = file_level["participant_id"].ne(held_session).to_numpy()
        test_mask = ~train_mask
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=3000, class_weight="balanced", random_state=20260907),
        )
        model.fit(feature_matrix[train_mask], file_level.loc[train_mask, "shape"])
        predicted = model.predict(feature_matrix[test_mask])
        true = file_level.loc[test_mask, "shape"].to_numpy()
        shape_true_all.extend(true.tolist())
        shape_pred_all.extend(predicted.tolist())
        shape_rows.append(
            {
                "held_out_session": held_session,
                "accuracy": accuracy_score(true, predicted),
                "balanced_accuracy": balanced_accuracy_score(true, predicted),
                "n_test_files": int(test_mask.sum()),
            }
        )

    metrics: dict[str, object] = {
        "session_classifier": {
            "protocol": "leave-one-matched-condition-out (hand x shape x size)",
            "accuracy": accuracy_score(session_true, session_pred),
            "balanced_accuracy": balanced_accuracy_score(session_true, session_pred),
            "chance_level": 1.0 / len(SESSIONS),
            "confusion_matrix": confusion_matrix(session_true, session_pred, labels=SESSIONS).tolist(),
        },
        "shape_classifier": {
            "protocol": "leave-one-session-out",
            "accuracy": accuracy_score(shape_true_all, shape_pred_all),
            "balanced_accuracy": balanced_accuracy_score(shape_true_all, shape_pred_all),
            "chance_level": 1.0 / len(SHAPES),
            "confusion_matrix": confusion_matrix(shape_true_all, shape_pred_all, labels=SHAPES).tolist(),
        },
    }
    return metrics, pd.DataFrame(shape_rows)


def _feature_group_separability(
    file_level: pd.DataFrame, feature_matrix: np.ndarray, features: list[str]
) -> pd.DataFrame:
    feature_groups = {
        "all_80_features": list(range(len(features))),
        "absolute_magnitude": [
            index
            for index, name in enumerate(features)
            if name.endswith(
                (
                    "__mav_uv",
                    "__rms_uv",
                    "__sd_uv",
                    "__variance_uv2",
                    "__waveform_length_uv",
                    "__total_power",
                )
            )
        ],
        "channel_balance": [
            index
            for index, name in enumerate(features)
            if name.endswith("__rms_share") or "__log_rms_ratio" in name or "__correlation" in name
        ],
        "spectral_shape": [
            index
            for index, name in enumerate(features)
            if "bandpower_" in name
            or name.endswith("__mean_frequency_hz")
            or name.endswith("__median_frequency_hz")
            or name.endswith("__spectral_entropy")
        ],
        "temporal_events": [
            index
            for index, name in enumerate(features)
            if name.endswith(
                ("__zero_crossing_rate", "__slope_sign_change_rate", "__willison_rate")
            )
        ],
    }
    rows: list[dict[str, object]] = []
    for group_name, indices in feature_groups.items():
        metrics, _ = _classification_diagnostics(file_level, feature_matrix[:, indices])
        rows.append(
            {
                "feature_group": group_name,
                "n_features": len(indices),
                "session_accuracy": metrics["session_classifier"]["accuracy"],
                "shape_loso_accuracy": metrics["shape_classifier"]["accuracy"],
            }
        )
    return pd.DataFrame(rows)


def _distance_diagnostics(
    file_level: pd.DataFrame, feature_matrix: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object], pd.DataFrame]:
    rows: list[dict[str, object]] = []
    index_by_condition_session = {
        (row.condition_id, row.participant_id): index
        for index, row in file_level.reset_index(drop=True).iterrows()
    }
    for condition in sorted(file_level["condition_id"].unique()):
        for left, right in combinations(SESSIONS, 2):
            left_index = index_by_condition_session[(condition, left)]
            right_index = index_by_condition_session[(condition, right)]
            rows.append(
                {
                    "comparison_type": "same shape, cross-session",
                    "left": f"{left}:{condition}",
                    "right": f"{right}:{condition}",
                    "distance": float(np.linalg.norm(feature_matrix[left_index] - feature_matrix[right_index])),
                }
            )

    index_by_exact = {
        (row["participant_id"], row["hand"], int(row["size_mm"]), row["shape"]): index
        for index, row in file_level.reset_index(drop=True).iterrows()
    }
    for session in SESSIONS:
        for hand in ("L", "R"):
            for size in sorted(file_level["size_mm"].unique()):
                for left_shape, right_shape in combinations(SHAPES, 2):
                    left_index = index_by_exact[(session, hand, int(size), left_shape)]
                    right_index = index_by_exact[(session, hand, int(size), right_shape)]
                    rows.append(
                        {
                            "comparison_type": "cross-shape, same session",
                            "left": f"{session}:{hand}:{size}:{left_shape}",
                            "right": f"{session}:{hand}:{size}:{right_shape}",
                            "distance": float(
                                np.linalg.norm(feature_matrix[left_index] - feature_matrix[right_index])
                            ),
                        }
                    )
    distances = pd.DataFrame(rows)

    centroid_rows: list[dict[str, object]] = []
    centroids: dict[str, np.ndarray] = {}
    for session in SESSIONS:
        for shape in SHAPES:
            mask = file_level["participant_id"].eq(session) & file_level["shape"].eq(shape)
            key = f"{session}-{shape}"
            centroids[key] = feature_matrix[mask.to_numpy()].mean(axis=0)
    keys = [f"{session}-{shape}" for session in SESSIONS for shape in SHAPES]
    centroid_matrix = np.zeros((len(keys), len(keys)), dtype=float)
    for left_index, left in enumerate(keys):
        for right_index, right in enumerate(keys):
            value = float(np.linalg.norm(centroids[left] - centroids[right]))
            centroid_matrix[left_index, right_index] = value
            centroid_rows.append({"left": left, "right": right, "distance": value})
    centroid_table = pd.DataFrame(centroid_rows)

    p17_cuboid_rows: list[dict[str, object]] = []
    target = centroids["P17-cuboid"]
    for session in ("P00", "P16"):
        for shape in SHAPES:
            p17_cuboid_rows.append(
                {
                    "target": "P17-cuboid",
                    "reference": f"{session}-{shape}",
                    "distance": float(np.linalg.norm(target - centroids[f"{session}-{shape}"])),
                }
            )
    p17_cuboid = pd.DataFrame(p17_cuboid_rows).sort_values("distance")

    cross_session = distances.loc[
        distances["comparison_type"].eq("same shape, cross-session"), "distance"
    ]
    cross_shape = distances.loc[
        distances["comparison_type"].eq("cross-shape, same session"), "distance"
    ]
    summary = {
        "same_shape_cross_session_median": float(cross_session.median()),
        "same_shape_cross_session_mean": float(cross_session.mean()),
        "cross_shape_same_session_median": float(cross_shape.median()),
        "cross_shape_same_session_mean": float(cross_shape.mean()),
        "median_distance_ratio_session_over_shape": float(cross_session.median() / cross_shape.median()),
    }
    centroid_wide = pd.DataFrame(centroid_matrix, index=keys, columns=keys)
    return distances, centroid_table, p17_cuboid, summary | {"centroid_keys": keys}, centroid_wide


def _boxplot_by_session_and_channel(
    axis: plt.Axes, file_level: pd.DataFrame, suffix: str, title: str, ylabel: str, log10: bool = False
) -> None:
    width = 0.22
    offsets = np.linspace(-width, width, len(SESSIONS))
    for session_index, session in enumerate(SESSIONS):
        values: list[np.ndarray] = []
        positions: list[float] = []
        for channel_index, channel in enumerate(CHANNELS):
            current = file_level.loc[file_level["participant_id"].eq(session), f"{channel}__{suffix}"].to_numpy()
            if log10:
                current = np.log10(np.maximum(current, np.finfo(float).tiny))
            values.append(current)
            positions.append(channel_index + offsets[session_index])
        box = axis.boxplot(
            values,
            positions=positions,
            widths=width * 0.82,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "black", "linewidth": 1.0},
        )
        for patch in box["boxes"]:
            patch.set_facecolor(SESSION_COLORS[session])
            patch.set_alpha(0.68)
        axis.plot([], [], color=SESSION_COLORS[session], linewidth=7, alpha=0.68, label=session)
    axis.set_xticks(range(len(CHANNELS)), CHANNELS)
    axis.set_title(title)
    axis.set_ylabel(ylabel)
    axis.grid(axis="y", alpha=0.22)
    axis.legend(frameon=False, ncol=3)


def _plot_feature_overview(
    file_level: pd.DataFrame, feature_matrix: np.ndarray, features: list[str], output_path: Path
) -> pd.DataFrame:
    figure, axes = plt.subplots(2, 2, figsize=(17, 12), constrained_layout=True)
    _boxplot_by_session_and_channel(
        axes[0, 0], file_level, "rms_uv", "Amplitude distribution after preprocessing", "log10 RMS (uV)", True
    )
    _boxplot_by_session_and_channel(
        axes[0, 1], file_level, "median_frequency_hz", "Median-frequency distribution", "Median frequency (Hz)"
    )

    rms_share = np.array(
        [
            [
                file_level.loc[file_level["participant_id"].eq(session), f"{channel}__rms_share"].median()
                for channel in CHANNELS
            ]
            for session in SESSIONS
        ]
    )
    image = axes[1, 0].imshow(rms_share, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=max(0.4, rms_share.max()))
    axes[1, 0].set_xticks(range(len(CHANNELS)), CHANNELS)
    axes[1, 0].set_yticks(range(len(SESSIONS)), SESSIONS)
    axes[1, 0].set_title("Median channel contribution to total RMS")
    for row in range(rms_share.shape[0]):
        for column in range(rms_share.shape[1]):
            axes[1, 0].text(column, row, f"{rms_share[row, column]:.2f}", ha="center", va="center")
    figure.colorbar(image, ax=axes[1, 0], fraction=0.046, label="RMS share")

    session_medians = np.vstack(
        [np.median(feature_matrix[file_level["participant_id"].eq(session).to_numpy()], axis=0) for session in SESSIONS]
    )
    drift_score = np.ptp(session_medians, axis=0)
    top_indices = np.argsort(drift_score)[-15:][::-1]
    top_features = pd.DataFrame(
        {
            "feature": [features[index] for index in top_indices],
            "session_median_range_robust_scaled": drift_score[top_indices],
        }
    )
    drift_image = axes[1, 1].imshow(session_medians[:, top_indices], cmap="coolwarm", aspect="auto")
    labels = [features[index].replace("bandpower_", "bp_") for index in top_indices]
    axes[1, 1].set_xticks(range(len(labels)), labels, rotation=65, ha="right", fontsize=8)
    axes[1, 1].set_yticks(range(len(SESSIONS)), SESSIONS)
    axes[1, 1].set_title("Top 15 session-shifted features (robust-scaled medians)")
    figure.colorbar(drift_image, ax=axes[1, 1], fraction=0.046, label="Robust-scaled value")

    figure.suptitle("Cross-session sEMG comparison: same person, SPH grip, 108 files", fontsize=16)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    return top_features


def _scatter_embedding(axis: plt.Axes, coordinates: np.ndarray, file_level: pd.DataFrame, color_by: str) -> None:
    color_map = SESSION_COLORS if color_by == "participant_id" else SHAPE_COLORS
    values = SESSIONS if color_by == "participant_id" else SHAPES
    for value in values:
        value_mask = file_level[color_by].eq(value).to_numpy()
        if color_by == "participant_id":
            for shape in SHAPES:
                mask = value_mask & file_level["shape"].eq(shape).to_numpy()
                axis.scatter(
                    coordinates[mask, 0], coordinates[mask, 1], s=48, alpha=0.78,
                    color=color_map[value], marker=SHAPE_MARKERS[shape], edgecolors="white", linewidths=0.4,
                )
            axis.scatter([], [], s=55, color=color_map[value], label=value)
        else:
            mask = value_mask
            axis.scatter(
                coordinates[mask, 0], coordinates[mask, 1], s=48, alpha=0.78,
                color=color_map[value], marker=SHAPE_MARKERS[value], edgecolors="white", linewidths=0.4, label=value,
            )
    axis.axhline(0, color="grey", linewidth=0.6, alpha=0.5)
    axis.axvline(0, color="grey", linewidth=0.6, alpha=0.5)
    axis.grid(alpha=0.18)
    axis.legend(frameon=False)


def _plot_embedding_and_distances(
    file_level: pd.DataFrame,
    feature_matrix: np.ndarray,
    distances: pd.DataFrame,
    centroid_wide: pd.DataFrame,
    output_path: Path,
) -> dict[str, float]:
    pca = PCA(n_components=2, random_state=20260907)
    coordinates = pca.fit_transform(feature_matrix)
    figure, axes = plt.subplots(2, 2, figsize=(17, 13), constrained_layout=True)
    _scatter_embedding(axes[0, 0], coordinates, file_level, "participant_id")
    axes[0, 0].set_title("PCA colored by session (marker = shape)")
    _scatter_embedding(axes[0, 1], coordinates, file_level, "shape")
    axes[0, 1].set_title("Same PCA colored by shape")
    for axis in axes[0]:
        axis.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% variance)")
        axis.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% variance)")

    heatmap = axes[1, 0].imshow(centroid_wide.to_numpy(), cmap="magma", aspect="auto")
    labels = centroid_wide.index.tolist()
    axes[1, 0].set_xticks(range(len(labels)), labels, rotation=60, ha="right", fontsize=8)
    axes[1, 0].set_yticks(range(len(labels)), labels, fontsize=8)
    axes[1, 0].set_title("Distance between session-shape centroids")
    figure.colorbar(heatmap, ax=axes[1, 0], fraction=0.046, label="Euclidean distance")

    types = ("same shape, cross-session", "cross-shape, same session")
    values = [distances.loc[distances["comparison_type"].eq(kind), "distance"].to_numpy() for kind in types]
    boxes = axes[1, 1].boxplot(
        values,
        tick_labels=["Same shape\nacross sessions", "Different shapes\nwithin session"],
        patch_artist=True,
        showfliers=False,
    )
    for patch, color in zip(boxes["boxes"], ("#4C78A8", "#F58518"), strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.72)
    rng = np.random.default_rng(20260907)
    for position, current in enumerate(values, start=1):
        x = rng.normal(position, 0.035, size=len(current))
        axes[1, 1].scatter(x, current, s=11, alpha=0.25, color="black")
    axes[1, 1].set_ylabel("Distance in robust-scaled 80-feature space")
    axes[1, 1].set_title("Matched-condition distance comparison")
    axes[1, 1].grid(axis="y", alpha=0.22)

    figure.suptitle("Does session identity dominate shape information?", fontsize=16)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    return {
        "pca_pc1_explained_variance": float(pca.explained_variance_ratio_[0]),
        "pca_pc2_explained_variance": float(pca.explained_variance_ratio_[1]),
    }


def _plot_matched_profiles(file_level: pd.DataFrame, output_path: Path) -> None:
    rms_columns = [f"{channel}__rms_uv" for channel in CHANNELS]
    overall_rms = np.sqrt(np.mean(np.square(file_level[rms_columns].to_numpy()), axis=1))
    plot_frame = file_level[["participant_id", "hand", "shape", "size_mm"]].copy()
    plot_frame["overall_rms"] = overall_rms
    figure, axes = plt.subplots(2, 3, figsize=(17, 9), sharex=True, constrained_layout=True)
    for row, hand in enumerate(("L", "R")):
        for column, shape in enumerate(SHAPES):
            axis = axes[row, column]
            for session in SESSIONS:
                subset = plot_frame.loc[
                    plot_frame["participant_id"].eq(session)
                    & plot_frame["hand"].eq(hand)
                    & plot_frame["shape"].eq(shape)
                ].sort_values("size_mm")
                axis.plot(
                    subset["size_mm"], subset["overall_rms"], marker="o", linewidth=1.8,
                    color=SESSION_COLORS[session], label=session,
                )
            axis.set_yscale("log")
            axis.set_title(f"{hand} hand - {shape}")
            axis.set_xlabel("Size (mm)")
            axis.set_ylabel("4-channel RMS magnitude (uV, log scale)")
            axis.grid(alpha=0.22)
            if row == 0 and column == 0:
                axis.legend(frameon=False, ncol=3)
    figure.suptitle("Condition-matched amplitude profiles across sessions", fontsize=16)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def run(features_path: Path, output_dir: Path) -> dict[str, object]:
    windows = pd.read_csv(features_path, low_memory=False)
    selected_window_count = int(
        (
            windows["participant_id"].isin(SESSIONS)
            & windows["grip"].eq("SPH")
            & windows["shape"].isin(SHAPES)
        ).sum()
    )
    file_level, features = _file_level_table(windows)
    expected_files = len(SESSIONS) * 2 * len(SHAPES) * 6
    if len(file_level) != expected_files:
        raise ValueError(f"Expected {expected_files} matched SPH files, found {len(file_level)}")
    counts = file_level.groupby(["participant_id", "hand", "shape"], observed=True).size()
    if not counts.eq(6).all():
        raise ValueError(f"Unbalanced matched conditions:\n{counts}")
    feature_matrix, _ = _prepare_feature_matrix(file_level, features)

    output_dir.mkdir(parents=True, exist_ok=True)
    file_level.to_csv(output_dir / "file_level_features.csv", index=False)
    classification, shape_by_session = _classification_diagnostics(file_level, feature_matrix)
    shape_by_session.to_csv(output_dir / "shape_loso_diagnostic.csv", index=False)
    feature_group_separability = _feature_group_separability(file_level, feature_matrix, features)
    feature_group_separability.to_csv(output_dir / "feature_group_separability.csv", index=False)
    distances, centroid_table, p17_cuboid, distance_summary, centroid_wide = _distance_diagnostics(
        file_level, feature_matrix
    )
    distances.to_csv(output_dir / "matched_feature_distances.csv", index=False)
    centroid_table.to_csv(output_dir / "session_shape_centroid_distances.csv", index=False)
    p17_cuboid.to_csv(output_dir / "p17_cuboid_nearest_centroids.csv", index=False)
    top_features = _plot_feature_overview(
        file_level, feature_matrix, features, output_dir / "session_feature_overview.png"
    )
    top_features.to_csv(output_dir / "top_session_shift_features.csv", index=False)
    pca_summary = _plot_embedding_and_distances(
        file_level,
        feature_matrix,
        distances,
        centroid_wide,
        output_dir / "session_shape_embedding_and_distances.png",
    )
    _plot_matched_profiles(file_level, output_dir / "condition_matched_rms_profiles.png")

    session_summary_rows: list[dict[str, object]] = []
    for session in SESSIONS:
        subset = file_level.loc[file_level["participant_id"].eq(session)]
        row: dict[str, object] = {"session": session, "n_files": len(subset)}
        for channel in CHANNELS:
            row[f"{channel}_median_rms_uv"] = float(subset[f"{channel}__rms_uv"].median())
            row[f"{channel}_median_frequency_hz"] = float(subset[f"{channel}__median_frequency_hz"].median())
            row[f"{channel}_median_rms_share"] = float(subset[f"{channel}__rms_share"].median())
        session_summary_rows.append(row)
    pd.DataFrame(session_summary_rows).to_csv(output_dir / "session_summary.csv", index=False)

    summary: dict[str, object] = {
        "input_features": str(features_path),
        "participants": list(SESSIONS),
        "grip": "SPH",
        "n_windows_input": int(len(windows)),
        "n_windows_used": selected_window_count,
        "n_file_level_samples": int(len(file_level)),
        "n_features": len(features),
        "aggregation": "median of all stable-grip windows within each file",
        "classification_diagnostics": classification,
        "feature_group_separability": feature_group_separability.to_dict(orient="records"),
        "distance_diagnostics": distance_summary,
        "pca": pca_summary,
        "p17_cuboid_nearest_reference": p17_cuboid.iloc[0].to_dict(),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare same-person sEMG sessions at matched conditions")
    parser.add_argument(
        "--features",
        type=Path,
        default=Path("artifacts/p00_p16_p17_processing/features/features_500ms_50pct_overlap.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/analysis/p00_p16_p17_cross_session"),
    )
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.features, arguments.output_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
