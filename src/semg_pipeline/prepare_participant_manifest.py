from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


DECISION_COLUMNS = (
    "include_main",
    "include_sensitivity",
    "decision_status",
    "decision_reason",
)


def prepare_participants_manifest(
    source: Path, output: Path, participants: tuple[str, ...]
) -> dict[str, object]:
    selected_participants = tuple(sorted({participant.upper() for participant in participants}))
    if not selected_participants:
        raise ValueError("At least one participant must be requested")
    with source.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        source_fields = list(reader.fieldnames or ())
        rows = [
            row
            for row in reader
            if row["participant_corrected"].upper() in selected_participants
            and row["hdf5_readable"].lower() == "true"
            and row["quality_status"].lower() != "exclude"
        ]
    if not rows:
        raise ValueError(f"No usable audited files found for {selected_participants}")

    for row in rows:
        row.update({
            "include_main": "true",
            "include_sensitivity": "true",
            "decision_status": "participant_experiment",
            "decision_reason": f"isolated_{'_'.join(value.lower() for value in selected_participants)}_experiment",
        })

    output.parent.mkdir(parents=True, exist_ok=True)
    fields = source_fields + [field for field in DECISION_COLUMNS if field not in source_fields]
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "participants": list(selected_participants),
        "source_manifest": str(source),
        "output_manifest": str(output),
        "file_count": len(rows),
        "hands": sorted({row["hand_corrected"] for row in rows}),
        "grip_counts": {
            grip: sum(row["grip"] == grip for row in rows)
            for grip in sorted({row["grip"] for row in rows})
        },
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    summary_path = output.with_name(f"{output.stem}_summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def prepare_participant_manifest(source: Path, output: Path, participant: str) -> dict[str, object]:
    summary = prepare_participants_manifest(source, output, (participant,))
    summary["participant"] = summary["participants"][0]
    output.with_name(f"{output.stem}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Create an isolated manifest for one audited participant.")
    parser.add_argument("--source", type=Path, default=Path("artifacts/data_audit/manifest.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--participant", action="append", required=True)
    args = parser.parse_args()
    print(json.dumps(
        prepare_participants_manifest(args.source, args.output, tuple(args.participant)),
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
