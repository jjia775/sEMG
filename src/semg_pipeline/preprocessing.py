from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal


@dataclass(frozen=True)
class PreprocessingConfig:
    sampling_rate_hz: float
    bandpass_low_hz: float
    bandpass_high_hz: float
    bandpass_order: int
    notch_harmonics_hz: tuple[float, ...]
    notch_bandwidth_hz: float


def remove_offset(samples: np.ndarray) -> np.ndarray:
    return samples - np.median(samples, axis=0, keepdims=True)


def bandpass_filter(samples: np.ndarray, config: PreprocessingConfig) -> np.ndarray:
    sos = signal.butter(
        config.bandpass_order,
        [config.bandpass_low_hz, config.bandpass_high_hz],
        btype="bandpass",
        fs=config.sampling_rate_hz,
        output="sos",
    )
    return signal.sosfiltfilt(sos, samples, axis=0)


def notch_filter(samples: np.ndarray, config: PreprocessingConfig) -> np.ndarray:
    nyquist = config.sampling_rate_hz / 2.0
    sections: list[np.ndarray] = []
    for frequency in config.notch_harmonics_hz:
        if frequency >= nyquist:
            continue
        quality_factor = frequency / config.notch_bandwidth_hz
        b, a = signal.iirnotch(frequency, quality_factor, fs=config.sampling_rate_hz)
        sections.append(signal.tf2sos(b, a))
    if not sections:
        return samples
    return signal.sosfiltfilt(np.vstack(sections), samples, axis=0)


def preprocess(samples: np.ndarray, config: PreprocessingConfig, apply_notch: bool = True) -> np.ndarray:
    filtered = bandpass_filter(remove_offset(samples), config)
    return notch_filter(filtered, config) if apply_notch else filtered
