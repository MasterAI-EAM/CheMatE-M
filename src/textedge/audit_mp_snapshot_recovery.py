"""Audit whether a pinned MP structure snapshot can repair TextEdge test CIFs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-csv", required=True)
    parser.add_argument("--mp-snapshot", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    with Path(args.test_csv).open(newline="") as handle:
        raw_rows = list(csv.DictReader(handle))
    by_id = {}
    inconsistent_metadata = []
    for row in raw_rows:
        material_id = str(row["material_id"])
        metadata = (str(row["formula"]), str(row["description"]))
        if material_id in by_id and by_id[material_id] != metadata:
            inconsistent_metadata.append(material_id)
        by_id.setdefault(material_id, metadata)

    frame = pd.read_json(args.mp_snapshot)
    required = {"material_id", "entry"}
    missing_columns = sorted(required - set(frame.columns))
    if missing_columns:
        raise ValueError(f"MP snapshot lacks columns: {missing_columns}")

    source_counts = Counter(map(str, frame["material_id"]))
    source_rows = {}
    for _, row in frame.iterrows():
        material_id = str(row["material_id"])
        if material_id in by_id and material_id not in source_rows:
            source_rows[material_id] = row

    missing_ids = sorted(set(by_id) - set(source_rows))
    formula_matches = 0
    formula_mismatches = []
    last_updated_after_cutoff = []
    cutoff = pd.Timestamp("2022-11-01", tz="UTC")
    from pymatgen.core import Composition, Structure

    for material_id, row in source_rows.items():
        entry = row["entry"]
        structure_payload = entry["structure"]
        structure = (structure_payload if isinstance(structure_payload, Structure)
                     else Structure.from_dict(structure_payload))
        observed = structure.composition.reduced_formula
        expected = by_id[material_id][0]
        if Composition(observed).reduced_composition == Composition(expected).reduced_composition:
            formula_matches += 1
        else:
            formula_mismatches.append({
                "material_id": material_id,
                "textedge_formula": expected,
                "snapshot_formula": observed,
            })
        last_updated = entry.get("data", {}).get("last_updated")
        if isinstance(last_updated, dict):
            last_updated = last_updated.get("string")
        if last_updated:
            updated = pd.Timestamp(last_updated)
            if updated.tzinfo is None:
                updated = updated.tz_localize("UTC")
            else:
                updated = updated.tz_convert("UTC")
            if updated > cutoff:
                last_updated_after_cutoff.append({
                    "material_id": material_id, "last_updated": updated.isoformat()
                })

    report = {
        "schema_version": 1,
        "textedge_test_csv": str(Path(args.test_csv).resolve()),
        "textedge_test_csv_sha256": sha256(args.test_csv),
        "mp_snapshot": str(Path(args.mp_snapshot).resolve()),
        "mp_snapshot_sha256": sha256(args.mp_snapshot),
        "raw_test_rows": len(raw_rows),
        "unique_test_material_ids": len(by_id),
        "inconsistent_metadata_ids": sorted(set(inconsistent_metadata)),
        "snapshot_rows": len(frame),
        "snapshot_duplicate_material_ids": sum(v - 1 for v in source_counts.values() if v > 1),
        "covered_test_ids": len(source_rows),
        "coverage": len(source_rows) / len(by_id),
        "missing_test_ids": missing_ids,
        "formula_matches": formula_matches,
        "formula_mismatch_count": len(formula_mismatches),
        "formula_mismatches": formula_mismatches,
        "last_updated_after_2022_11_01_count": len(last_updated_after_cutoff),
        "last_updated_after_2022_11_01": last_updated_after_cutoff,
        "recovery_ready": (
            not missing_ids and not formula_mismatches and not inconsistent_metadata
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        key: report[key] for key in (
            "unique_test_material_ids", "covered_test_ids", "coverage",
            "formula_mismatch_count", "last_updated_after_2022_11_01_count",
            "recovery_ready"
        )
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
