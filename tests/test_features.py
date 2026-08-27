from __future__ import annotations

import unittest

import numpy as np

from src.semg_pipeline.features import extract_window_features, iter_window_bounds


class FeatureTests(unittest.TestCase):
    def test_window_boundaries_do_not_cross_segment_end(self) -> None:
        bounds = list(iter_window_bounds(100, 1300, 600, 300))
        self.assertEqual(bounds, [(100, 700), (400, 1000), (700, 1300)])

    def test_feature_schema_and_finiteness(self) -> None:
        fs = 1200.0
        time = np.arange(600) / fs
        window = np.column_stack(
            [np.sin(2 * np.pi * frequency * time) for frequency in (80.0, 90.0, 100.0, 110.0)]
        )
        features = extract_window_features(
            window,
            fs,
            ("EDC", "FCR", "FDS", "FCU"),
            ((20.0, 60.0), (60.0, 150.0), (150.0, 250.0), (250.0, 450.0)),
            0.01,
        )
        self.assertEqual(len(features), 80)
        self.assertTrue(np.isfinite(list(features.values())).all())
        self.assertAlmostEqual(sum(features[f"{channel}__rms_share"] for channel in ("EDC", "FCR", "FDS", "FCU")), 1.0)
        self.assertAlmostEqual(features["EDC__mean_frequency_hz"], 80.0, delta=2.0)


if __name__ == "__main__":
    unittest.main()
