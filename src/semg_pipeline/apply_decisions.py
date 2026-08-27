from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


DECISION_COLUMNS = [
    "include_main",
    "include_sensitivity",
    "decision_status",
    "decision_reason",
]


def boolean_text(value: bool) -> str:
    return "true" if value else "false"


def apply_decisions(manifest: Path, decisions_path: Path, output: Path) -> None:
    decision_config = json.loads(decisions_path.read_text(encoding="utf-8"))
    decisions = decision_config["file_decisions"]
    path_confirmations = decision_config.get("path_label_confirmations", {})
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])

    unknown = sorted(set(decisions) - {row["relative_path"] for row in rows})
    if unknown:
        raise ValueError(f"Decision paths not found in manifest: {unknown}")

    for row in rows:
        is_pilot = row.get("is_pilot", "False").lower() == "true"
        readable = row.get("hdf5_readable", "False").lower() == "true"
        row.update(
            {
                "include_main": boolean_text(not is_pilot and readable),
                "include_sensitivity": boolean_text(not is_pilot and readable),
                "decision_status": "default",
                "decision_reason": "pilot_excluded" if is_pilot else "",
            }
        )
        if row["relative_path"] in decisions:
            decision = decisions[row["relative_path"]]
            row.update(
                {
                    "include_main": boolean_text(bool(decision["include_main"])),
                    "include_sensitivity": boolean_text(bool(decision["include_sensitivity"])),
                    "decision_status": decision["decision_status"],
                    "decision_reason": decision["decision_reason"],
                }
            )
        for path_prefix, confirmation in path_confirmations.items():
            if row["relative_path"].startswith(path_prefix):
                expected_participant = confirmation["participant_corrected"]
                expected_hand = confirmation["hand_corrected"]
                if row["participant_corrected"] != expected_participant:
                    raise ValueError(
                        f"Confirmed participant mismatch for {row['relative_path']}: "
                        f"{row['participant_corrected']} != {expected_participant}"
                    )
                if row["hand_corrected"] != expected_hand:
                    raise ValueError(
                        f"Confirmed hand mismatch for {row['relative_path']}: "
                        f"{row['hand_corrected']} != {expected_hand}"
                    )
                row["decision_status"] = confirmation["decision_status"]
                row["decision_reason"] = confirmation["decision_reason"]

    output.parent.mkdir(parents=True, exist_ok=True)
    final_fields = fieldnames + [column for column in DECISION_COLUMNS if column not in fieldnames]
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=final_fields)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "rows": len(rows),
        "include_main_true": sum(row["include_main"] == "true" for row in rows),
        "include_main_false": sum(row["include_main"] == "false" for row in rows),
        "explicit_decisions": len(decisions),
        "path_label_confirmations": len(path_confirmations),
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply traceable inclusion decisions to an audit manifest.")
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/data_audit/manifest.csv"))
    parser.add_argument("--decisions", type=Path, default=Path("configs/data_decisions.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/data_audit/manifest_reviewed.csv"))
    args = parser.parse_args()
    apply_decisions(args.manifest, args.decisions, args.output)


if __name__ == "__main__":
    main()
