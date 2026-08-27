from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np


FILENAME_RE = re.compile(
    r"^(?P<participant>P\d{2})_(?P<gender>[MF])_(?P<hand>[LR])_"
    r"(?P<shape>cuboid|cubiod|cylinder|sphere)_"
    r"(?P<size>30|40|50|60|70|80)_(?P<grip>CYL|SPH)"
    r"(?P<timestamp>\d{4}\.\d{2}\.\d{2}_\d{2}\.\d{2}\.\d{2})\.hdf5$",
    re.IGNORECASE,
)

EXPECTED_CONDITIONS = {
    (shape, size, grip)
    for shape in ("cuboid", "cylinder")
    for size in (30, 40, 50, 60, 70, 80)
    for grip in ("CYL", "SPH")
} | {("sphere", size, "SPH") for size in (30, 40, 50, 60, 70, 80)}


@dataclass
class ManifestRow:
    file_id: str
    relative_path: str
    filename: str
    participant_original: str
    participant_path: str
    participant_corrected: str
    hand_original: str
    hand_path: str
    hand_corrected: str
    gender: str
    shape_original: str
    shape_corrected: str
    size_mm: int
    grip: str
    timestamp: str
    condition_key: str
    file_size_bytes: int
    is_pilot: bool
    label_conflict: bool
    correction_rule: str
    hdf5_readable: bool
    dataset_count: int
    signal_dataset: str
    sample_count: int | None
    channel_count: int | None
    dtype: str
    duration_s: float | None
    nan_count: int | None
    inf_count: int | None
    constant_channel_count: int | None
    root_attributes_json: str
    quality_status: str
    exclusion_reason: str
    duplicate_count: int = 1
    duplicate_rank: int = 1


def jsonable(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def inspect_hdf5(path: Path, sampling_rate: float) -> dict[str, Any]:
    result: dict[str, Any] = {
        "hdf5_readable": False,
        "dataset_count": 0,
        "signal_dataset": "",
        "sample_count": None,
        "channel_count": None,
        "dtype": "",
        "duration_s": None,
        "nan_count": None,
        "inf_count": None,
        "constant_channel_count": None,
        "root_attributes_json": "{}",
        "exclusion_reason": "",
    }
    try:
        with h5py.File(path, "r") as handle:
            datasets: list[tuple[str, h5py.Dataset]] = []
            handle.visititems(
                lambda name, obj: datasets.append((name, obj))
                if isinstance(obj, h5py.Dataset)
                else None
            )
            result["hdf5_readable"] = True
            result["dataset_count"] = len(datasets)
            result["root_attributes_json"] = json.dumps(
                {key: jsonable(value) for key, value in handle.attrs.items()},
                ensure_ascii=False,
                sort_keys=True,
            )
            numeric = [
                (name, ds)
                for name, ds in datasets
                if ds.ndim in (1, 2) and np.issubdtype(ds.dtype, np.number)
            ]
            if not numeric:
                result["exclusion_reason"] = "no_numeric_1d_or_2d_dataset"
                return result

            name, ds = max(numeric, key=lambda item: int(np.prod(item[1].shape)))
            result["signal_dataset"] = name
            result["dtype"] = str(ds.dtype)
            shape = ds.shape
            if ds.ndim == 1:
                sample_count, channel_count = shape[0], 1
                data = np.asarray(ds[:])[:, None]
            elif shape[1] <= 32:
                sample_count, channel_count = shape[0], shape[1]
                data = np.asarray(ds[:])
            elif shape[0] <= 32:
                sample_count, channel_count = shape[1], shape[0]
                data = np.asarray(ds[:]).T
            else:
                sample_count, channel_count = shape[0], shape[1]
                data = np.asarray(ds[:])

            result["sample_count"] = int(sample_count)
            result["channel_count"] = int(channel_count)
            result["duration_s"] = round(float(sample_count) / sampling_rate, 6)
            result["nan_count"] = int(np.isnan(data).sum())
            result["inf_count"] = int(np.isinf(data).sum())
            finite = np.where(np.isfinite(data), data, np.nan)
            spans = np.nanmax(finite, axis=0) - np.nanmin(finite, axis=0)
            result["constant_channel_count"] = int(np.nansum(spans == 0))
    except Exception as exc:  # audit must continue across corrupt files
        result["exclusion_reason"] = f"hdf5_error:{type(exc).__name__}:{exc}"
    return result


def parse_file(path: Path, data_root: Path, sampling_rate: float) -> ManifestRow:
    match = FILENAME_RE.match(path.name)
    if not match:
        raise ValueError(f"Unparseable filename: {path.name}")
    values = match.groupdict()
    participant_path = path.parent.parent.name.upper()
    hand_path = path.parent.name[-1].upper()
    participant_original = values["participant"].upper()
    hand_original = values["hand"].upper()
    shape_original = values["shape"].lower()
    shape_corrected = "cuboid" if shape_original == "cubiod" else shape_original
    correction_rule = []
    participant_corrected = participant_original
    hand_corrected = hand_original
    if participant_original != participant_path:
        participant_corrected = participant_path
        correction_rule.append("participant_from_folder")
    if hand_original != hand_path:
        hand_corrected = hand_path
        correction_rule.append("hand_from_folder")
    if shape_original != shape_corrected:
        correction_rule.append("cubiod_to_cuboid")
    label_conflict = bool(correction_rule)
    h5 = inspect_hdf5(path, sampling_rate)
    quality_status = "pass"
    reasons: list[str] = []
    if not h5["hdf5_readable"] or h5["exclusion_reason"]:
        quality_status = "exclude"
        reasons.append(h5["exclusion_reason"] or "unreadable_hdf5")
    if h5["channel_count"] not in (None, 4):
        quality_status = "exclude"
        reasons.append(f"unexpected_channel_count:{h5['channel_count']}")
    if h5["nan_count"]:
        quality_status = "exclude"
        reasons.append(f"nan_values:{h5['nan_count']}")
    if h5["inf_count"]:
        quality_status = "exclude"
        reasons.append(f"inf_values:{h5['inf_count']}")
    if h5["constant_channel_count"]:
        quality_status = "exclude"
        reasons.append(f"constant_channels:{h5['constant_channel_count']}")
    duration = h5["duration_s"]
    if quality_status == "pass" and duration is not None and not 49 <= duration <= 52:
        quality_status = "warning"
        reasons.append(f"duration_outside_49_52s:{duration}")
    if label_conflict and quality_status == "pass":
        quality_status = "warning"
        reasons.append("label_conflict_needs_confirmation")

    size = int(values["size"])
    grip = values["grip"].upper()
    condition_key = f"{shape_corrected}_{size}_{grip}"
    relative_path = path.relative_to(data_root.parent.parent).as_posix()
    file_id = hashlib.sha256(relative_path.encode("utf-8")).hexdigest()[:16]
    h5_manifest = {key: value for key, value in h5.items() if key != "exclusion_reason"}
    return ManifestRow(
        file_id=file_id,
        relative_path=relative_path,
        filename=path.name,
        participant_original=participant_original,
        participant_path=participant_path,
        participant_corrected=participant_corrected,
        hand_original=hand_original,
        hand_path=hand_path,
        hand_corrected=hand_corrected,
        gender=values["gender"].upper(),
        shape_original=shape_original,
        shape_corrected=shape_corrected,
        size_mm=size,
        grip=grip,
        timestamp=values["timestamp"],
        condition_key=condition_key,
        file_size_bytes=path.stat().st_size,
        is_pilot=participant_corrected == "P00",
        label_conflict=label_conflict,
        correction_rule=";".join(correction_rule),
        quality_status=quality_status,
        exclusion_reason=";".join(filter(None, reasons)),
        **h5_manifest,
    )


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def audit(data_root: Path, output_dir: Path, sampling_rate: float) -> None:
    files = sorted(data_root.glob("P*/P*/*.hdf5"))
    rows: list[ManifestRow] = []
    parse_errors: list[dict[str, str]] = []
    for path in files:
        try:
            rows.append(parse_file(path, data_root, sampling_rate))
        except ValueError as exc:
            parse_errors.append({"relative_path": path.relative_to(data_root).as_posix(), "issue": str(exc)})

    grouped: dict[tuple[str, str, str], list[ManifestRow]] = defaultdict(list)
    for row in rows:
        grouped[(row.participant_corrected, row.hand_corrected, row.condition_key)].append(row)
    for duplicates in grouped.values():
        for rank, row in enumerate(sorted(duplicates, key=lambda item: item.timestamp), start=1):
            row.duplicate_count = len(duplicates)
            row.duplicate_rank = rank
            if len(duplicates) > 1 and row.quality_status == "pass":
                row.quality_status = "warning"
                row.exclusion_reason = "duplicate_condition_needs_resolution"

    issues: list[dict[str, Any]] = list(parse_errors)
    participant_hands = sorted({(row.participant_corrected, row.hand_corrected) for row in rows})
    for participant, hand in participant_hands:
        current = {
            (row.shape_corrected, row.size_mm, row.grip)
            for row in rows
            if row.participant_corrected == participant and row.hand_corrected == hand
        }
        for shape, size, grip in sorted(EXPECTED_CONDITIONS - current):
            issues.append(
                {
                    "participant": participant,
                    "hand": hand,
                    "condition_key": f"{shape}_{size}_{grip}",
                    "issue": "missing_condition",
                }
            )
    for (participant, hand, condition), duplicates in sorted(grouped.items()):
        if len(duplicates) > 1:
            issues.append(
                {
                    "participant": participant,
                    "hand": hand,
                    "condition_key": condition,
                    "issue": "duplicate_condition",
                    "count": len(duplicates),
                    "files": "|".join(row.relative_path for row in duplicates),
                }
            )
    for row in rows:
        if row.label_conflict:
            issues.append(
                {
                    "participant": row.participant_corrected,
                    "hand": row.hand_corrected,
                    "condition_key": row.condition_key,
                    "issue": "label_conflict",
                    "files": row.relative_path,
                    "detail": row.correction_rule,
                }
            )

    manifest_dicts = [asdict(row) for row in rows]
    manifest_path = output_dir / "manifest.csv"
    write_csv(manifest_path, manifest_dicts, list(ManifestRow.__dataclass_fields__))
    issue_fields = sorted({key for issue in issues for key in issue}) if issues else ["issue"]
    write_csv(output_dir / "condition_issues.csv", issues, issue_fields)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_root": str(data_root.resolve()),
        "sampling_rate_hz": sampling_rate,
        "hdf5_files_found": len(files),
        "manifest_rows": len(rows),
        "parse_errors": len(parse_errors),
        "participants_corrected": sorted({row.participant_corrected for row in rows}),
        "formal_participants": sorted({row.participant_corrected for row in rows if not row.is_pilot}),
        "pilot_files": sum(row.is_pilot for row in rows),
        "label_conflicts": sum(row.label_conflict for row in rows),
        "quality_status_counts": dict(Counter(row.quality_status for row in rows)),
        "missing_condition_count": sum(issue.get("issue") == "missing_condition" for issue in issues),
        "duplicate_condition_count": sum(issue.get("issue") == "duplicate_condition" for issue in issues),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the sEMG HDF5 dataset without modifying raw files.")
    parser.add_argument("--data-root", type=Path, default=Path("Data/Bipolar"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/data_audit"))
    parser.add_argument("--sampling-rate", type=float, default=1200.0)
    args = parser.parse_args()
    audit(args.data_root, args.output_dir, args.sampling_rate)


if __name__ == "__main__":
    main()
