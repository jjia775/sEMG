from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_samples(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        samples = np.asarray(handle["RawData/Samples"], dtype=np.float64)
    if samples.ndim != 2 or samples.shape[1] != 3:
        raise ValueError(f"Expected (samples, 3), got {samples.shape} in {path}")
    return samples


def plot_pair(
    participant_5_path: Path,
    participant_10_path: Path,
    output_path: Path,
    sampling_rate_hz: float = 1200.0,
    zoom_start_s: float = 33.0,
) -> dict[str, object]:
    samples_5 = _load_samples(participant_5_path)
    samples_10 = _load_samples(participant_10_path)
    if samples_5.shape != samples_10.shape:
        raise ValueError(f"Shape mismatch: {samples_5.shape} versus {samples_10.shape}")

    difference = samples_10 - samples_5
    hashes = (_sha256(participant_5_path), _sha256(participant_10_path))
    metrics: dict[str, object] = {
        "participant_5_file": participant_5_path.name,
        "participant_10_file": participant_10_path.name,
        "sha256_participant_5": hashes[0],
        "sha256_participant_10": hashes[1],
        "same_sha256": hashes[0] == hashes[1],
        "sample_shape": list(samples_5.shape),
        "sampling_rate_hz": sampling_rate_hz,
        "duration_s": samples_5.shape[0] / sampling_rate_hz,
        "array_equal": bool(np.array_equal(samples_5, samples_10)),
        "different_sample_values": int(np.count_nonzero(difference)),
        "max_absolute_difference_uv": float(np.max(np.abs(difference))),
        "mean_absolute_difference_uv": float(np.mean(np.abs(difference))),
        "per_channel_max_absolute_difference_uv": np.max(np.abs(difference), axis=0).tolist(),
    }

    overview_step = max(1, int(round(sampling_rate_hz / 60.0)))
    overview_indices = np.arange(0, len(samples_5), overview_step)
    overview_time = overview_indices / sampling_rate_hz
    zoom_start = int(round(zoom_start_s * sampling_rate_hz))
    zoom_end = min(len(samples_5), zoom_start + int(round(sampling_rate_hz)))
    if zoom_start >= len(samples_5):
        zoom_start = max(0, len(samples_5) - int(round(sampling_rate_hz)))
        zoom_end = len(samples_5)
    zoom_indices = np.arange(zoom_start, zoom_end)
    zoom_time = zoom_indices / sampling_rate_hz

    figure = plt.figure(figsize=(16, 13), constrained_layout=True)
    grid = figure.add_gridspec(4, 2, height_ratios=[1, 1, 1, 0.9])
    colors = ("#2457A7", "#E67E22")

    for channel in range(3):
        overview_axis = figure.add_subplot(grid[channel, 0])
        overview_axis.plot(
            overview_time,
            samples_5[overview_indices, channel],
            color=colors[0],
            linewidth=0.8,
            alpha=0.85,
            label="Participant 5",
        )
        overview_axis.plot(
            overview_time,
            samples_10[overview_indices, channel],
            color=colors[1],
            linewidth=0.8,
            linestyle="--",
            alpha=0.75,
            label="Participant 10",
        )
        overview_axis.set_title(f"Channel {channel + 1}: full-record overlay")
        overview_axis.set_ylabel("Amplitude (uV)")
        overview_axis.grid(alpha=0.22)
        if channel == 0:
            overview_axis.legend(loc="upper right")
        if channel == 2:
            overview_axis.set_xlabel("Time (s)")

        zoom_axis = figure.add_subplot(grid[channel, 1])
        zoom_axis.plot(
            zoom_time,
            samples_5[zoom_indices, channel],
            color=colors[0],
            linewidth=1.4,
            alpha=0.9,
            label="Participant 5",
        )
        zoom_axis.plot(
            zoom_time,
            samples_10[zoom_indices, channel],
            color=colors[1],
            linewidth=1.0,
            linestyle=(0, (4, 2)),
            alpha=0.9,
            label="Participant 10",
        )
        zoom_axis.set_title(f"Channel {channel + 1}: one-second detail")
        zoom_axis.set_ylabel("Amplitude (uV)")
        zoom_axis.grid(alpha=0.22)
        if channel == 0:
            zoom_axis.legend(loc="upper right")
        if channel == 2:
            zoom_axis.set_xlabel("Time (s)")

    difference_axis = figure.add_subplot(grid[3, 0])
    for channel, color in enumerate(("#7B2CBF", "#2A9D8F", "#D62828")):
        difference_axis.plot(
            overview_time,
            difference[overview_indices, channel],
            color=color,
            linewidth=1.0,
            label=f"Channel {channel + 1}",
        )
    difference_axis.axhline(0.0, color="black", linewidth=0.8)
    difference_axis.set_title("Pointwise difference: Participant 10 minus Participant 5")
    difference_axis.set_xlabel("Time (s)")
    difference_axis.set_ylabel("Difference (uV)")
    difference_axis.grid(alpha=0.22)
    difference_axis.legend(loc="upper right", ncol=3)
    difference_axis.text(
        0.01,
        0.08,
        f"Maximum absolute difference = {metrics['max_absolute_difference_uv']:.6g} uV",
        transform=difference_axis.transAxes,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9},
    )

    scatter_axis = figure.add_subplot(grid[3, 1])
    scatter_step = max(1, len(samples_5) // 12000)
    scatter_x = samples_5[::scatter_step].reshape(-1)
    scatter_y = samples_10[::scatter_step].reshape(-1)
    scatter_axis.scatter(scatter_x, scatter_y, s=7, alpha=0.25, color="#2457A7")
    lower = float(min(scatter_x.min(), scatter_y.min()))
    upper = float(max(scatter_x.max(), scatter_y.max()))
    scatter_axis.plot([lower, upper], [lower, upper], "--", color="#D62828", linewidth=1.2, label="y = x")
    scatter_axis.set_xlim(lower, upper)
    scatter_axis.set_ylim(lower, upper)
    scatter_axis.set_aspect("equal", adjustable="box")
    scatter_axis.set_title("Sample-by-sample agreement")
    scatter_axis.set_xlabel("Participant 5 amplitude (uV)")
    scatter_axis.set_ylabel("Participant 10 amplitude (uV)")
    scatter_axis.grid(alpha=0.22)
    scatter_axis.legend(loc="lower right")

    figure.suptitle(
        "Exact duplicate audit: 30 mm cube, Participants 5 and 10\n"
        f"Array equal: {metrics['array_equal']} | Different values: {metrics['different_sample_values']:,} | "
        f"SHA-256 equal: {metrics['same_sha256']}",
        fontsize=16,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    output_path.with_suffix(".json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize one exact duplicate pair in the new sEMG data")
    parser.add_argument("participant_5_path", type=Path)
    parser.add_argument("participant_10_path", type=Path)
    parser.add_argument("output_path", type=Path)
    parser.add_argument("--sampling-rate-hz", type=float, default=1200.0)
    parser.add_argument("--zoom-start-s", type=float, default=33.0)
    arguments = parser.parse_args()
    metrics = plot_pair(
        arguments.participant_5_path,
        arguments.participant_10_path,
        arguments.output_path,
        arguments.sampling_rate_hz,
        arguments.zoom_start_s,
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
