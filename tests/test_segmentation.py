from __future__ import annotations

import unittest

import numpy as np

from src.semg_pipeline.segmentation import SegmentationConfig, rms_envelope, segment_recording


class SegmentationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fs = 1200.0
        self.config = SegmentationConfig(
            sampling_rate_hz=self.fs,
            cycle_count=5,
            cycle_duration_s=10.0,
            nominal_rest_duration_s=5.0,
            nominal_hold_duration_s=5.0,
            rms_window_s=0.10,
            smoothing_window_s=0.10,
            onset_search_before_s=1.5,
            onset_search_after_s=2.0,
            offset_search_before_s=1.5,
            offset_search_after_s=1.5,
            activation_threshold_fraction=0.30,
            minimum_sustain_s=0.15,
            minimum_channel_hold_rest_ratio=1.10,
            margin_after_onset_s=0.50,
            margin_before_offset_s=0.50,
            minimum_median_hold_rest_ratio=1.20,
            minimum_active_channels=1,
            maximum_boundary_deviation_s=1.50,
            minimum_stable_duration_s=2.50,
            maximum_stable_duration_s=5.00,
        )

    def test_rms_envelope_shape_and_finiteness(self) -> None:
        samples = np.ones((1200, 4))
        envelope = rms_envelope(samples, self.fs, 0.1, 0.1)
        self.assertEqual(envelope.shape, samples.shape)
        self.assertTrue(np.isfinite(envelope).all())

    def test_detects_shifted_synthetic_holds(self) -> None:
        rng = np.random.default_rng(12)
        duration = 51.0
        samples = rng.normal(0.0, 1.0, (int(duration * self.fs), 4))
        expected_onsets: list[float] = []
        expected_offsets: list[float] = []
        for cycle in range(5):
            onset = cycle * 10.0 + 5.2
            offset = cycle * 10.0 + 9.8
            expected_onsets.append(onset)
            expected_offsets.append(offset)
            start = int(onset * self.fs)
            end = int(offset * self.fs)
            samples[start:end] *= np.array([5.0, 3.0, 4.0, 2.0])
        segments = segment_recording(samples, self.config)
        self.assertEqual(len(segments), 5)
        for segment, expected_onset, expected_offset in zip(
            segments, expected_onsets, expected_offsets, strict=True
        ):
            self.assertAlmostEqual(float(segment["detected_onset_s"]), expected_onset, delta=0.20)
            self.assertAlmostEqual(float(segment["detected_offset_s"]), expected_offset, delta=0.20)
            self.assertGreater(float(segment["stable_duration_s"]), 3.0)
            self.assertLessEqual(float(segment["stable_duration_s"]), 4.0)


if __name__ == "__main__":
    unittest.main()
