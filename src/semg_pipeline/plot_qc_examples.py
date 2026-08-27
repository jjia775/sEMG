from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from .batch_qc import load_config
from .io import load_recording
from .preprocessing import preprocess


def select_examples(rows: list[dict[str, str]]) -> list[tuple[str, dict[str, str]]]:
    channels = ("EDC", "FCR", "FDS", "FCU")
    residual = lambda row: max(float(row[f"filtered_harmonic_ratio_{channel}"]) for channel in channels)
    activity = lambda row: float(
        np.median([float(row[f"nominal_hold_rest_rms_ratio_{channel}"]) for channel in channels])
    )
    passes = sorted((row for row in rows if row["qc_status"] == "pass"), key=residual)
    representative = passes[len(passes) // 2]
    worst_residual = max(rows, key=residual)
    weakest_activity = min(rows, key=activity)
    return [
        ("representative_pass", representative),
        ("highest_residual_line_noise", worst_residual),
        ("weakest_activity_separation", weakest_activity),
    ]


def plot_psd(
    project_root: Path,
    row: dict[str, str],
    label: str,
    config_path: Path,
    output_dir: Path,
) -> dict[str, str]:
    raw_config, config = load_config(config_path)
    channels = tuple(raw_config["expected_channels"])
    samples, metadata = load_recording(project_root / row["relative_path"])
    filtered = preprocess(samples, config, apply_notch=True)
    frequencies, raw_psd = signal.welch(samples, fs=metadata.sampling_rate_hz, axis=0, nperseg=4096)
    _, filtered_psd = signal.welch(filtered, fs=metadata.sampling_rate_hz, axis=0, nperseg=4096)

    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for index, (axis, channel) in enumerate(zip(axes.ravel(), channels, strict=True)):
        axis.semilogy(frequencies, raw_psd[:, index], color="#9ca3af", linewidth=0.8, label="Raw")
        axis.semilogy(frequencies, filtered_psd[:, index], color="#2563eb", linewidth=0.9, label="Processed")
        axis.set_xlim(0, 500)
        axis.set_title(channel)
        axis.grid(alpha=0.2)
        axis.set_ylabel("PSD (uV²/Hz)")
        for harmonic in range(50, 451, 50):
            axis.axvline(harmonic, color="#ef4444", alpha=0.12, linewidth=0.7)
    axes[1, 0].set_xlabel("Frequency (Hz)")
    axes[1, 1].set_xlabel("Frequency (Hz)")
    axes[0, 0].legend(loc="upper right")
    figure.suptitle(f"{label}: {row['participant_id']} {row['hand']} {row['condition_key']}")
    figure.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{label}.png"
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return {"label": label, "relative_path": row["relative_path"], "figure": str(output_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot representative raw and processed PSD examples.")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--qc", type=Path, default=Path("artifacts/signal_qc/file_qc.csv"))
    parser.add_argument("--config", type=Path, default=Path("configs/preprocessing.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/signal_qc/figures"))
    args = parser.parse_args()
    with args.qc.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    outputs = [
        plot_psd(args.project_root, row, label, args.config, args.output_dir)
        for label, row in select_examples(rows)
    ]
    (args.output_dir / "figure_index.json").write_text(
        json.dumps(outputs, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(outputs, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
