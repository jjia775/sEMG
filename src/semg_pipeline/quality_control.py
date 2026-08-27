from __future__ import annotations

import numpy as np
from scipy import signal

from .preprocessing import PreprocessingConfig, bandpass_filter, notch_filter, remove_offset


def _power_ratio(frequencies: np.ndarray, psd: np.ndarray, bands: list[tuple[float, float]]) -> np.ndarray:
    total_mask = (frequencies >= 20.0) & (frequencies <= 450.0)
    total = np.trapezoid(psd[total_mask], frequencies[total_mask], axis=0)
    selected = np.zeros(psd.shape[1], dtype=np.float64)
    for low, high in bands:
        mask = (frequencies >= low) & (frequencies <= high)
        selected += np.trapezoid(psd[mask], frequencies[mask], axis=0)
    return np.divide(selected, total, out=np.zeros_like(selected), where=total > 0)


def spectral_ratios(samples: np.ndarray, sampling_rate_hz: float) -> tuple[np.ndarray, np.ndarray]:
    frequencies, psd = signal.welch(
        samples,
        fs=sampling_rate_hz,
        axis=0,
        nperseg=min(4096, len(samples)),
        noverlap=min(2048, max(0, len(samples) // 2)),
        detrend="constant",
    )
    line_50 = _power_ratio(frequencies, psd, [(49.0, 51.0)])
    harmonic_bands = [(frequency - 1.0, frequency + 1.0) for frequency in range(50, 451, 50)]
    harmonics = _power_ratio(frequencies, psd, harmonic_bands)
    return line_50, harmonics


def nominal_hold_rest_ratio(samples: np.ndarray, sampling_rate_hz: float) -> np.ndarray:
    rest_blocks: list[np.ndarray] = []
    hold_blocks: list[np.ndarray] = []
    for cycle in range(5):
        rest_start = int((cycle * 10.0 + 0.5) * sampling_rate_hz)
        rest_end = int((cycle * 10.0 + 4.5) * sampling_rate_hz)
        hold_start = int((cycle * 10.0 + 5.5) * sampling_rate_hz)
        hold_end = int((cycle * 10.0 + 9.5) * sampling_rate_hz)
        if hold_end <= len(samples):
            rest_blocks.append(samples[rest_start:rest_end])
            hold_blocks.append(samples[hold_start:hold_end])
    if not rest_blocks:
        return np.full(samples.shape[1], np.nan)
    rest = np.concatenate(rest_blocks)
    hold = np.concatenate(hold_blocks)
    rest_rms = np.sqrt(np.mean(np.square(rest), axis=0))
    hold_rms = np.sqrt(np.mean(np.square(hold), axis=0))
    return np.divide(hold_rms, rest_rms, out=np.full_like(hold_rms, np.nan), where=rest_rms > 0)


def compute_quality_metrics(
    samples: np.ndarray,
    config: PreprocessingConfig,
    device_min: float,
    device_max: float,
    near_limit_fraction: float,
) -> dict[str, float | int | list[float]]:
    raw_line_50, raw_harmonics = spectral_ratios(samples, config.sampling_rate_hz)
    bandpassed = bandpass_filter(remove_offset(samples), config)
    processed = notch_filter(bandpassed, config)
    filtered_line_50, filtered_harmonics = spectral_ratios(processed, config.sampling_rate_hz)
    near_min = samples <= device_min * near_limit_fraction
    near_max = samples >= device_max * near_limit_fraction
    clipping_fraction = np.mean(near_min | near_max, axis=0)
    return {
        "sample_count": int(len(samples)),
        "duration_s": float(len(samples) / config.sampling_rate_hz),
        "raw_rms_uv": np.sqrt(np.mean(np.square(samples), axis=0)).tolist(),
        "raw_peak_abs_uv": np.max(np.abs(samples), axis=0).tolist(),
        "raw_p01_uv": np.percentile(samples, 1, axis=0).tolist(),
        "raw_p99_uv": np.percentile(samples, 99, axis=0).tolist(),
        "near_device_limit_fraction": clipping_fraction.tolist(),
        "raw_50hz_ratio": raw_line_50.tolist(),
        "raw_harmonic_ratio": raw_harmonics.tolist(),
        "filtered_50hz_ratio": filtered_line_50.tolist(),
        "filtered_harmonic_ratio": filtered_harmonics.tolist(),
        "nominal_hold_rest_rms_ratio": nominal_hold_rest_ratio(processed, config.sampling_rate_hz).tolist(),
    }
