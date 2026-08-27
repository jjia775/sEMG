from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from .batch_qc import load_config as load_preprocessing_config
from .batch_segmentation import load_segmentation_config
from .io import load_recording
from .preprocessing import preprocess
from .segmentation import rms_envelope


def _load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _choose_examples(rows: list[dict[str, str]]) -> list[tuple[str, dict[str, str]]]:
    pass_rows = [row for row in rows if row["segmentation_status"] == "pass" and row["cycle_index"] == "3"]
    representative = min(pass_rows, key=lambda row: abs(float(row["stable_duration_s"]) - 4.0))
    fallback = next(row for row in rows if "offset_not_detected" in row["segmentation_flags"])
    shortest = min(rows, key=lambda row: float(row["stable_duration_s"]))
    weak = min(
        (row for row in rows if "weak_hold_rest_separation" in row["segmentation_flags"]),
        key=lambda row: float(row["median_hold_rest_envelope_ratio"]),
    )
    return [
        ("Representative pass", representative),
        ("Offset fallback", fallback),
        ("Shortest stable region", shortest),
        ("Weakest hold/rest separation", weak),
    ]


def _plot_example(
    axis: plt.Axes,
    project_root: Path,
    row: dict[str, str],
    preprocessing_config: Any,
    segmentation_config: Any,
    title: str,
) -> None:
    samples, _ = load_recording(project_root / row["relative_path"])
    processed = preprocess(samples, preprocessing_config, apply_notch=True)
    envelope = rms_envelope(
        processed,
        preprocessing_config.sampling_rate_hz,
        segmentation_config.rms_window_s,
        segmentation_config.smoothing_window_s,
    )
    cycle_index = int(row["cycle_index"]) - 1
    cycle_start = cycle_index * segmentation_config.cycle_duration_s
    nominal_onset = float(row["nominal_onset_s"])
    nominal_offset = float(row["nominal_offset_s"])
    view_start = max(0.0, cycle_start)
    view_end = min(len(envelope) / preprocessing_config.sampling_rate_hz, nominal_offset + 1.5)
    start = int(round(view_start * preprocessing_config.sampling_rate_hz))
    end = int(round(view_end * preprocessing_config.sampling_rate_hz))
    time = np.arange(start, end) / preprocessing_config.sampling_rate_hz

    rest_start = int(round((cycle_start + 0.5) * preprocessing_config.sampling_rate_hz))
    rest_end = int(round((nominal_onset - 0.75) * preprocessing_config.sampling_rate_hz))
    baseline = np.median(envelope[rest_start:rest_end], axis=0)
    normalized = np.divide(
        envelope[start:end], baseline, out=np.zeros_like(envelope[start:end]), where=baseline > 0
    )
    aggregate = np.median(normalized, axis=1)
    axis.plot(time, aggregate, color="#2458a6", linewidth=1.2, label="median normalized RMS")
    axis.axvline(nominal_onset, color="#777777", linestyle=":", linewidth=1.0, label="nominal")
    axis.axvline(nominal_offset, color="#777777", linestyle=":", linewidth=1.0)
    axis.axvline(float(row["detected_onset_s"]), color="#138a45", linewidth=1.2, label="detected")
    axis.axvline(float(row["detected_offset_s"]), color="#c53a32", linewidth=1.2)
    axis.axvspan(
        float(row["stable_start_s"]),
        float(row["stable_end_s"]),
        color="#5cae75",
        alpha=0.18,
        label="stable region",
    )
    axis.set_xlim(view_start, view_end)
    axis.set_xlabel("Time (s)")
    axis.set_ylabel("RMS / rest baseline")
    axis.set_title(
        f"{title}: {row['participant_id']}{row['hand']} {row['condition_key']} cycle {row['cycle_index']}\n"
        f"stable={float(row['stable_duration_s']):.2f}s; flags={row['segmentation_flags'] or 'none'}",
        fontsize=9,
    )
    axis.grid(alpha=0.2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot representative segmentation boundary examples.")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--segments", type=Path, default=Path("artifacts/segmentation/segments.csv"))
    parser.add_argument("--preprocessing-config", type=Path, default=Path("configs/preprocessing.json"))
    parser.add_argument("--segmentation-config", type=Path, default=Path("configs/segmentation.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/segmentation/figures"))
    args = parser.parse_args()

    _, preprocessing_config = load_preprocessing_config(args.preprocessing_config)
    _, segmentation_config = load_segmentation_config(
        args.segmentation_config, preprocessing_config.sampling_rate_hz
    )
    examples = _choose_examples(_load_rows(args.segments))
    figure, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
    index: list[dict[str, str]] = []
    for axis, (title, row) in zip(axes.flat, examples, strict=True):
        _plot_example(axis, args.project_root, row, preprocessing_config, segmentation_config, title)
        index.append(
            {
                "example": title,
                "segment_id": row["segment_id"],
                "relative_path": row["relative_path"],
                "flags": row["segmentation_flags"],
            }
        )
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "segmentation_boundary_examples.png"
    figure.savefig(output, dpi=180)
    plt.close(figure)
    (args.output_dir / "figure_index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(output)


if __name__ == "__main__":
    main()
