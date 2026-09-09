from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.semg_pipeline.cnn_data import (
    WindowRecord,
    apply_channel_normalization,
    apply_window_channel_rms_normalization,
    apply_window_channel_robust_normalization,
    apply_window_joint_rms_normalization,
    choose_validation_participants,
    fit_channel_normalization,
    load_shape_phase_window_index,
    load_shape_window_index,
    participant_inner_folds,
    participant_loso,
    participant_group_folds,
)
from src.semg_pipeline.run_shape_within_participant_cv import _condition_balanced_test_folds
from src.semg_pipeline.run_shape_within_participant_hand_cv import _balanced_shape_test_folds


class CNNDataTests(unittest.TestCase):
    def test_phase_index_builds_expected_bounds(self) -> None:
        header = (
            "segment_id,file_id,relative_path,participant_id,hand,shape,size_mm,grip,cycle_index,"
            "segmentation_status,detected_onset_s,nominal_onset_s,stable_start_sample,stable_end_sample\n"
        )
        row = "s1,f1,data.hdf5,P00,L,cuboid,30,SPH,1,pass,5.0,5.0,6600,11400\n"
        with tempfile.TemporaryDirectory() as directory:
            segments = Path(directory) / "segments.csv"
            segments.write_text(header + row, encoding="utf-8")
            expected = {
                "onset": (5880, 6480),
                "transition": (6000, 7200),
                "early_hold": (6600, 7200),
                "late_hold": (10800, 11400),
            }
            for phase, bounds in expected.items():
                record = load_shape_phase_window_index(
                    segments, 1200.0, phase, "SPH", ("cuboid",), {"pass"}
                )[0]
                self.assertEqual((record.start_sample, record.end_sample), bounds)
                self.assertEqual((record.reference_start_sample, record.reference_end_sample), (4200, 5400))

    def test_participant_hand_folds_cover_files_and_retain_shapes(self) -> None:
        shapes = np.repeat(np.arange(3), 6)
        sizes = np.tile(np.arange(6), 3)
        folds = _balanced_shape_test_folds(shapes, sizes, seed=17, fold_count=5)
        combined = np.concatenate(folds)
        self.assertEqual(sorted(combined.tolist()), list(range(18)))
        self.assertEqual(len(np.unique(combined)), 18)
        all_positions = np.arange(18)
        for test_positions in folds:
            fit_positions = np.setdiff1d(all_positions, test_positions)
            self.assertEqual(set(np.unique(shapes[fit_positions])), {0, 1, 2})

    def test_grouped_outer_folds_cover_participants_once(self) -> None:
        records = [
            WindowRecord(str(index), str(index), str(index), "", f"P{index:02d}", "L", "cuboid", 30, "SPH", 1, 0, 1)
            for index in range(1, 7)
        ]
        splits = participant_group_folds(records, [["P01", "P02"], ["P03", "P04"], ["P05", "P06"]])
        self.assertEqual(len(splits), 3)
        tested = []
        for _, train, test in splits:
            train_participants = {records[int(index)].participant_id for index in train}
            test_participants = {records[int(index)].participant_id for index in test}
            self.assertFalse(train_participants & test_participants)
            tested.extend(test_participants)
        self.assertEqual(sorted(tested), [f"P{index:02d}" for index in range(1, 7)])

    def test_condition_balanced_folds_cover_files_and_separate_pairs(self) -> None:
        labels = np.repeat(np.arange(18), 2)
        folds = _condition_balanced_test_folds(labels, seed=20260829)
        flattened = np.concatenate(folds)
        self.assertEqual(sorted(flattened.tolist()), list(range(36)))
        self.assertLessEqual(max(map(len, folds)) - min(map(len, folds)), 1)
        assignment = {int(index): fold for fold, values in enumerate(folds) for index in values}
        for condition in range(18):
            members = np.where(labels == condition)[0]
            self.assertNotEqual(assignment[int(members[0])], assignment[int(members[1])])

    def _records(self) -> list[WindowRecord]:
        return [
            WindowRecord(str(i), f"s{i}", f"f{i}", "x.h5", participant, "L", "cuboid", 30, "SPH", 1, 0, 600)
            for i, participant in enumerate(("P01", "P01", "P02", "P02", "P03", "P03"))
        ]

    def test_shape_index_filters_grip_and_builds_expected_windows(self) -> None:
        header = (
            "segment_id,file_id,relative_path,participant_id,hand,shape,size_mm,grip,cycle_index,"
            "segmentation_status,stable_start_sample,stable_end_sample\n"
        )
        rows = (
            "s1,f1,a.h5,P01,L,cuboid,30,SPH,1,pass,0,1200\n"
            "s2,f2,b.h5,P01,L,cylinder,30,CYL,1,pass,0,1200\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "segments.csv"
            path.write_text(header + rows, encoding="utf-8")
            records = load_shape_window_index(path, 1200.0, 0.5, 0.25, "SPH", ("cuboid", "cylinder", "sphere"), {"pass"})
        self.assertEqual(len(records), 3)
        self.assertTrue(all(record.grip == "SPH" for record in records))
        self.assertTrue(all(record.end_sample - record.start_sample == 600 for record in records))

    def test_shape_index_can_filter_size(self) -> None:
        header = (
            "segment_id,file_id,relative_path,participant_id,hand,shape,size_mm,grip,cycle_index,"
            "segmentation_status,stable_start_sample,stable_end_sample\n"
        )
        rows = (
            "s1,f1,a.h5,P01,L,cuboid,40,SPH,1,pass,0,600\n"
            "s2,f2,b.h5,P01,L,cuboid,50,SPH,1,pass,0,600\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "segments.csv"
            path.write_text(header + rows, encoding="utf-8")
            records = load_shape_window_index(
                path, 1200.0, 0.5, 0.25, "SPH", ("cuboid", "cylinder", "sphere"), {"pass"}, {50}
            )
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].size_mm, 50)

    def test_outer_and_validation_splits_are_participant_independent(self) -> None:
        records = self._records()
        for participant, train, test in participant_loso(records):
            self.assertEqual({records[int(i)].participant_id for i in test}, {participant})
            fit, validation, selected = choose_validation_participants(records, train, 1, 42)
            self.assertEqual({records[int(i)].participant_id for i in validation}, set(selected))
            self.assertFalse(
                {records[int(i)].participant_id for i in fit}
                & {records[int(i)].participant_id for i in validation}
            )

    def test_inner_folds_cover_outer_training_participants_once(self) -> None:
        records = [
            WindowRecord(str(i), f"s{i}", f"f{i}", "x.h5", f"P{i:02d}", "L", "cuboid", 30, "SPH", 1, 0, 600)
            for i in range(1, 13)
        ]
        outer_train = np.arange(len(records), dtype=np.int64)
        folds = participant_inner_folds(records, outer_train, 3, 20260831)
        self.assertEqual([len(selected) for _, _, selected in folds], [4, 4, 4])
        covered = []
        for fit, validation, selected in folds:
            fit_participants = {records[int(i)].participant_id for i in fit}
            validation_participants = {records[int(i)].participant_id for i in validation}
            self.assertEqual(validation_participants, set(selected))
            self.assertFalse(fit_participants & validation_participants)
            covered.extend(selected)
        self.assertEqual(sorted(covered), [f"P{i:02d}" for i in range(1, 13)])

    def test_normalization_uses_supplied_training_statistics(self) -> None:
        x = np.asarray([[[1.0, 3.0]], [[5.0, 7.0]]], dtype=np.float32)
        mean, std = fit_channel_normalization(x)
        normalized = apply_channel_normalization(x, mean, std)
        self.assertAlmostEqual(float(normalized.mean()), 0.0, places=6)
        self.assertAlmostEqual(float(normalized.std()), 1.0, places=6)

    def test_joint_rms_normalization_preserves_channel_ratios(self) -> None:
        x = np.asarray([[[1.0, -1.0], [2.0, -2.0]]], dtype=np.float32)
        normalized = apply_window_joint_rms_normalization(x)
        self.assertAlmostEqual(float(np.sqrt(np.mean(normalized**2))), 1.0, places=6)
        self.assertAlmostEqual(float(normalized[0, 1, 0] / normalized[0, 0, 0]), 2.0)

    def test_channel_rms_normalization_scales_every_channel(self) -> None:
        x = np.asarray([[[1.0, -1.0], [2.0, -2.0]]], dtype=np.float32)
        normalized = apply_window_channel_rms_normalization(x)
        channel_rms = np.sqrt(np.mean(normalized**2, axis=2))
        np.testing.assert_allclose(channel_rms, np.ones((1, 2)), atol=1e-6)

    def test_channel_robust_normalization_centers_and_scales_iqr(self) -> None:
        x = np.asarray([[[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]]], dtype=np.float32)
        normalized = apply_window_channel_robust_normalization(x)
        np.testing.assert_allclose(np.median(normalized, axis=2), 0.0, atol=1e-6)
        iqr = np.quantile(normalized, 0.75, axis=2) - np.quantile(normalized, 0.25, axis=2)
        np.testing.assert_allclose(iqr, 1.0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
