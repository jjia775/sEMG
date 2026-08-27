from __future__ import annotations

import unittest

import numpy as np
from scipy import signal

from src.semg_pipeline.preprocessing import PreprocessingConfig, preprocess


class PreprocessingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fs = 1200.0
        self.config = PreprocessingConfig(
            sampling_rate_hz=self.fs,
            bandpass_low_hz=20.0,
            bandpass_high_hz=450.0,
            bandpass_order=4,
            notch_harmonics_hz=(50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 350.0, 400.0),
            notch_bandwidth_hz=4.0,
        )

    def _power_at(self, samples: np.ndarray, frequency: float) -> float:
        frequencies, psd = signal.welch(samples, fs=self.fs, nperseg=4096)
        index = int(np.argmin(np.abs(frequencies - frequency)))
        return float(psd[index])

    def test_notch_suppresses_50hz_while_preserving_80hz(self) -> None:
        time = np.arange(0, 10.0, 1.0 / self.fs)
        source = (
            3.0 * np.sin(2 * np.pi * 50.0 * time)
            + np.sin(2 * np.pi * 80.0 * time)
            + 0.5 * np.sin(2 * np.pi * 10.0 * time)
        )
        samples = np.column_stack([source] * 4)
        filtered = preprocess(samples, self.config, apply_notch=True)[:, 0]
        self.assertLess(self._power_at(filtered, 50.0), self._power_at(source, 50.0) * 1e-3)
        self.assertGreater(self._power_at(filtered, 80.0), self._power_at(source, 80.0) * 0.8)

    def test_output_shape_and_finiteness(self) -> None:
        generator = np.random.default_rng(42)
        samples = generator.normal(size=(12000, 4))
        filtered = preprocess(samples, self.config, apply_notch=True)
        self.assertEqual(filtered.shape, samples.shape)
        self.assertTrue(np.isfinite(filtered).all())


if __name__ == "__main__":
    unittest.main()
