from __future__ import annotations

from itertools import combinations

import numpy as np


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=np.float64),
        where=np.isfinite(denominator) & (denominator != 0),
    )


def _event_features(window: np.ndarray, threshold_fraction: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    threshold = np.std(window, axis=0) * threshold_fraction
    adjacent = window[1:] * window[:-1] < 0
    crossing_size = np.abs(window[1:] - window[:-1]) >= threshold
    zero_crossing_rate = np.mean(adjacent & crossing_size, axis=0)

    left = window[1:-1] - window[:-2]
    right = window[1:-1] - window[2:]
    slope_change = (left * right > 0) & ((np.abs(left) >= threshold) | (np.abs(right) >= threshold))
    slope_sign_change_rate = np.mean(slope_change, axis=0)
    willison_rate = np.mean(np.abs(np.diff(window, axis=0)) >= threshold, axis=0)
    return zero_crossing_rate, slope_sign_change_rate, willison_rate


def extract_window_features(
    window: np.ndarray,
    sampling_rate_hz: float,
    channel_names: tuple[str, ...],
    frequency_bands_hz: tuple[tuple[float, float], ...],
    event_threshold_fraction: float,
) -> dict[str, float]:
    """Extract deterministic time, frequency and inter-channel sEMG features."""
    if window.ndim != 2 or window.shape[1] != len(channel_names):
        raise ValueError(f"Window/channel mismatch: {window.shape}, {channel_names}")
    if len(window) < 4:
        raise ValueError("Window is too short for feature extraction")

    mav = np.mean(np.abs(window), axis=0)
    rms = np.sqrt(np.mean(np.square(window), axis=0))
    standard_deviation = np.std(window, axis=0, ddof=1)
    variance = np.var(window, axis=0, ddof=1)
    waveform_length = np.sum(np.abs(np.diff(window, axis=0)), axis=0)
    zero_crossing, slope_sign_change, willison = _event_features(window, event_threshold_fraction)

    frequencies = np.fft.rfftfreq(len(window), d=1.0 / sampling_rate_hz)
    spectrum = np.fft.rfft(window, axis=0)
    power = np.square(np.abs(spectrum)) / len(window)
    frequency_mask = (frequencies >= 20.0) & (frequencies <= 450.0)
    selected_frequencies = frequencies[frequency_mask]
    selected_power = power[frequency_mask]
    total_power = np.sum(selected_power, axis=0)
    mean_frequency = _safe_divide(
        np.sum(selected_frequencies[:, None] * selected_power, axis=0), total_power
    )
    cumulative = np.cumsum(selected_power, axis=0)
    median_frequency = np.zeros(len(channel_names), dtype=np.float64)
    for channel_index in range(len(channel_names)):
        if total_power[channel_index] > 0:
            position = int(np.searchsorted(cumulative[:, channel_index], total_power[channel_index] / 2.0))
            median_frequency[channel_index] = selected_frequencies[min(position, len(selected_frequencies) - 1)]
    normalized_power = _safe_divide(selected_power, total_power[None, :])
    spectral_entropy = -np.sum(
        np.where(normalized_power > 0, normalized_power * np.log(normalized_power + 1e-15), 0.0), axis=0
    ) / np.log(len(selected_frequencies))

    features: dict[str, float] = {}
    channel_metrics = {
        "mav_uv": mav,
        "rms_uv": rms,
        "sd_uv": standard_deviation,
        "variance_uv2": variance,
        "waveform_length_uv": waveform_length,
        "zero_crossing_rate": zero_crossing,
        "slope_sign_change_rate": slope_sign_change,
        "willison_rate": willison,
        "total_power": total_power,
        "mean_frequency_hz": mean_frequency,
        "median_frequency_hz": median_frequency,
        "spectral_entropy": spectral_entropy,
    }
    for metric_name, values in channel_metrics.items():
        for channel_name, value in zip(channel_names, values, strict=True):
            features[f"{channel_name}__{metric_name}"] = float(value)

    for low, high in frequency_bands_hz:
        mask = (selected_frequencies >= low) & (
            selected_frequencies <= high if high == frequency_bands_hz[-1][1] else selected_frequencies < high
        )
        band_power = np.sum(selected_power[mask], axis=0)
        relative_power = _safe_divide(band_power, total_power)
        band_label = f"bandpower_{int(low)}_{int(high)}_rel"
        for channel_name, value in zip(channel_names, relative_power, strict=True):
            features[f"{channel_name}__{band_label}"] = float(value)

    rms_total = np.sum(rms)
    rms_share = rms / rms_total if rms_total > 0 else np.zeros_like(rms)
    for channel_name, value in zip(channel_names, rms_share, strict=True):
        features[f"{channel_name}__rms_share"] = float(value)

    for left_index, right_index in combinations(range(len(channel_names)), 2):
        left_name = channel_names[left_index]
        right_name = channel_names[right_index]
        epsilon = np.finfo(np.float64).eps
        features[f"pair__{left_name}_{right_name}__log_rms_ratio"] = float(
            np.log((rms[left_index] + epsilon) / (rms[right_index] + epsilon))
        )
        left_values = window[:, left_index]
        right_values = window[:, right_index]
        if np.std(left_values) == 0 or np.std(right_values) == 0:
            correlation = 0.0
        else:
            correlation = float(np.corrcoef(left_values, right_values)[0, 1])
        features[f"pair__{left_name}_{right_name}__correlation"] = correlation

    if not np.all(np.isfinite(list(features.values()))):
        raise ValueError("Non-finite feature value generated")
    return features


def iter_window_bounds(start_sample: int, end_sample: int, window_samples: int, step_samples: int):
    if window_samples <= 0 or step_samples <= 0:
        raise ValueError("Window and step sizes must be positive")
    position = start_sample
    while position + window_samples <= end_sample:
        yield position, position + window_samples
        position += step_samples
