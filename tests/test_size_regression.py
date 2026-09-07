from __future__ import annotations

import unittest

import numpy as np
import torch

from semg_pipeline.run_size_classification_cnn_grouped import OrderedCumulativeHead, _coral_probabilities
from semg_pipeline.run_size_three_level_cnn_grouped import ThreeLevelSizeCNN
from semg_pipeline.size_regression import aggregate_predictions, nearest_size, regression_metrics


class SizeRegressionTests(unittest.TestCase):
    def test_nearest_size_maps_to_six_physical_sizes(self) -> None:
        values = np.asarray([29.0, 36.0, 54.0, 66.0, 90.0])
        np.testing.assert_array_equal(nearest_size(values), [30.0, 40.0, 50.0, 70.0, 80.0])

    def test_file_aggregation_averages_window_predictions(self) -> None:
        truth, predicted, rows = aggregate_predictions(
            np.asarray(["a", "a", "b"]),
            np.asarray([30.0, 30.0, 80.0]),
            np.asarray([35.0, 45.0, 70.0]),
        )
        np.testing.assert_array_equal(truth, [30.0, 80.0])
        np.testing.assert_array_equal(predicted, [40.0, 70.0])
        self.assertEqual(rows[0]["window_count"], 2)

    def test_metrics_report_millimetre_error_and_rounded_accuracy(self) -> None:
        result = regression_metrics(
            np.asarray([30.0, 40.0, 80.0]),
            np.asarray([30.0, 50.0, 70.0]),
        )
        self.assertAlmostEqual(result["mae_mm"], 20.0 / 3.0)
        self.assertAlmostEqual(result["within_10mm"], 1.0)
        self.assertAlmostEqual(result["rounded_accuracy"], 1.0 / 3.0)

    def test_file_aggregation_rejects_conflicting_targets(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_predictions(
                np.asarray(["a", "a"]), np.asarray([30.0, 40.0]), np.asarray([30.0, 40.0])
            )

    def test_ordered_head_produces_monotonic_cumulative_logits(self) -> None:
        logits = OrderedCumulativeHead(4)(torch.randn(8, 4))
        self.assertTrue(bool(torch.all(logits[:, :-1] >= logits[:, 1:])))

    def test_coral_category_probabilities_are_valid(self) -> None:
        cumulative_logits = torch.tensor([[2.0, 1.0, 0.0, -1.0, -2.0]])
        probability = _coral_probabilities(cumulative_logits)
        self.assertTrue(bool(torch.all(probability >= 0.0)))
        torch.testing.assert_close(probability.sum(dim=1), torch.ones(1))

    def test_three_level_model_has_expected_output_shapes(self) -> None:
        class_logits, ordinal_logits, regression = ThreeLevelSizeCNN()(torch.randn(3, 4, 600))
        self.assertEqual(tuple(class_logits.shape), (3, 3))
        self.assertEqual(tuple(ordinal_logits.shape), (3, 2))
        self.assertEqual(tuple(regression.shape), (3,))


if __name__ == "__main__":
    unittest.main()
