from __future__ import annotations

import unittest

import numpy as np

from src.semg_pipeline.modeling import (
    aggregate_binary_scores,
    deterministic_group_subsample,
    outer_loso_splits,
)


class ModelingTests(unittest.TestCase):
    def test_outer_loso_has_no_participant_overlap(self) -> None:
        participants = np.asarray(["P01", "P01", "P02", "P02", "P03", "P03"], dtype=object)
        splits = outer_loso_splits(participants)
        self.assertEqual(len(splits), 3)
        for test_participant, train_index, test_index in splits:
            self.assertEqual(set(participants[test_index]), {test_participant})
            self.assertNotIn(test_participant, set(participants[train_index]))

    def test_aggregation_uses_mean_positive_score(self) -> None:
        rows = aggregate_binary_scores(
            ["file_a", "file_a", "file_b", "file_b"],
            np.asarray([0, 0, 1, 1]),
            np.asarray([0.2, 0.4, 0.6, 0.8]),
            0.5,
        )
        by_id = {row["group_id"]: row for row in rows}
        self.assertAlmostEqual(by_id["file_a"]["positive_score"], 0.3)
        self.assertEqual(by_id["file_a"]["y_pred"], 0)
        self.assertAlmostEqual(by_id["file_b"]["positive_score"], 0.7)
        self.assertEqual(by_id["file_b"]["y_pred"], 1)

    def test_aggregation_rejects_conflicting_labels(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_binary_scores(
                ["file_a", "file_a"], np.asarray([0, 1]), np.asarray([0.2, 0.8]), 0.5
            )

    def test_group_subsample_caps_each_participant_class(self) -> None:
        participants = np.asarray(["P01"] * 10 + ["P02"] * 10, dtype=object)
        labels = np.asarray([0] * 5 + [1] * 5 + [0] * 5 + [1] * 5)
        indices = np.arange(20)
        selected = deterministic_group_subsample(indices, participants, labels, 3)
        self.assertEqual(len(selected), 12)
        for participant in ("P01", "P02"):
            for label in (0, 1):
                count = np.sum((participants[selected] == participant) & (labels[selected] == label))
                self.assertEqual(count, 3)


if __name__ == "__main__":
    unittest.main()
