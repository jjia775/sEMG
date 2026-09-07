from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from src.semg_pipeline.prepare_participant_manifest import (
    prepare_participant_manifest,
    prepare_participants_manifest,
)


class PrepareParticipantManifestTests(unittest.TestCase):
    def test_selects_requested_usable_participant_and_enables_experiment(self) -> None:
        fields = (
            "participant_corrected",
            "hdf5_readable",
            "quality_status",
            "hand_corrected",
            "grip",
            "relative_path",
        )
        rows = (
            ("P00", "True", "pass", "L", "SPH", "p00_l.hdf5"),
            ("P00", "True", "exclude", "R", "SPH", "bad.hdf5"),
            ("P01", "True", "pass", "L", "SPH", "p01_l.hdf5"),
        )
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.csv"
            output = Path(directory) / "p00.csv"
            with source.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(fields)
                writer.writerows(rows)
            summary = prepare_participant_manifest(source, output, "p00")
            with output.open(encoding="utf-8-sig", newline="") as handle:
                selected = list(csv.DictReader(handle))
        self.assertEqual(summary["file_count"], 1)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["participant_corrected"], "P00")
        self.assertEqual(selected[0]["include_main"], "true")
        self.assertEqual(selected[0]["decision_status"], "participant_experiment")

    def test_selects_multiple_requested_participants(self) -> None:
        fields = (
            "participant_corrected",
            "hdf5_readable",
            "quality_status",
            "hand_corrected",
            "grip",
            "relative_path",
        )
        rows = (
            ("P00", "True", "pass", "L", "SPH", "p00_l.hdf5"),
            ("P16", "True", "pass", "L", "SPH", "p16_l.hdf5"),
            ("P17", "True", "pass", "R", "SPH", "p17_r.hdf5"),
            ("P18", "True", "pass", "R", "SPH", "p18_r.hdf5"),
        )
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.csv"
            output = Path(directory) / "sessions.csv"
            with source.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(fields)
                writer.writerows(rows)
            summary = prepare_participants_manifest(source, output, ("p17", "P16", "P00"))
            with output.open(encoding="utf-8-sig", newline="") as handle:
                selected = list(csv.DictReader(handle))
        self.assertEqual(summary["participants"], ["P00", "P16", "P17"])
        self.assertEqual(summary["file_count"], 3)
        self.assertEqual(
            {row["participant_corrected"] for row in selected},
            {"P00", "P16", "P17"},
        )
        self.assertTrue(all(row["include_main"] == "true" for row in selected))


if __name__ == "__main__":
    unittest.main()
