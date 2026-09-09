from __future__ import annotations

import unittest

import numpy as np
import torch

from src.semg_pipeline.run_shape_cross_session_hand import (
    _cross_session_supcon_loss,
    _SessionShiftDataset,
    _coral_loss,
    _early_stopping_state,
    _loader,
)


class CrossSessionEarlyStoppingTests(unittest.TestCase):
    def test_cross_session_supcon_prefers_matched_embeddings(self) -> None:
        shapes = torch.tensor([0, 0, 1, 1])
        sizes = torch.tensor([0, 0, 0, 0])
        domains = torch.tensor([0, 1, 0, 1])
        matched = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        mismatched = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
        self.assertLess(
            float(_cross_session_supcon_loss(matched, shapes, sizes, domains)),
            float(_cross_session_supcon_loss(mismatched, shapes, sizes, domains)),
        )

    def test_selects_best_epoch_and_stops_after_patience(self) -> None:
        scores = [0.9, 0.8, 0.30, 0.40, 0.39, 0.38, 0.37]
        epoch, score, should_stop = _early_stopping_state(
            scores, minimum_epoch=3, patience=3, minimum_delta=1e-4
        )
        self.assertEqual(epoch, 4)
        self.assertAlmostEqual(score, 0.40)
        self.assertTrue(should_stop)

    def test_ignores_preminimum_epochs_and_resets_patience(self) -> None:
        scores = [0.99, 0.98, 0.30, 0.29, 0.35, 0.34]
        epoch, score, should_stop = _early_stopping_state(
            scores, minimum_epoch=3, patience=2, minimum_delta=1e-4
        )
        self.assertEqual(epoch, 5)
        self.assertAlmostEqual(score, 0.35)
        self.assertFalse(should_stop)

    def test_rejects_invalid_controls(self) -> None:
        with self.assertRaises(ValueError):
            _early_stopping_state([0.5], minimum_epoch=0, patience=2, minimum_delta=0.0)
        with self.assertRaises(ValueError):
            _early_stopping_state([0.5], minimum_epoch=1, patience=0, minimum_delta=0.0)

    def test_session_shift_augmentation_preserves_shapes(self) -> None:
        dataset = _SessionShiftDataset(
            np.ones((2, 4, 20), dtype=np.float32),
            np.asarray([0, 1], dtype=np.int64),
            np.asarray([1, 2], dtype=np.int64),
        )
        raw, size, shape = dataset[0]
        self.assertEqual(tuple(raw.shape), (4, 20))
        self.assertTrue(torch.isfinite(raw).all())
        self.assertEqual(int(size), 0)
        self.assertEqual(int(shape), 1)

    def test_balanced_loader_uses_weighted_sampler(self) -> None:
        raw = np.ones((4, 4, 20), dtype=np.float32)
        selected = np.arange(4, dtype=np.int64)
        keys = np.asarray([("P16", 0), ("P16", 0), ("P16", 0), ("P17", 1)], dtype=object)
        loader = _loader(
            raw, selected, np.zeros(4, dtype=np.float32), np.ones(4, dtype=np.float32),
            np.zeros(4, dtype=np.int64), np.zeros(4, dtype=np.int64), True,
            balance_keys=keys,
        )
        self.assertIsInstance(loader.sampler, torch.utils.data.WeightedRandomSampler)

    def test_coral_is_zero_for_equal_domain_distributions(self) -> None:
        values = torch.tensor([[0.0, 1.0], [2.0, 3.0]], dtype=torch.float32)
        embedding = torch.cat([values, values], dim=0)
        domains = torch.tensor([0, 0, 1, 1])
        self.assertAlmostEqual(float(_coral_loss(embedding, domains)), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
