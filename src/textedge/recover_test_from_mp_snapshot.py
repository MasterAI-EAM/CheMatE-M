"""Reconstruct the malformed TextEdge-v1 test CIF column from a pinned MP snapshot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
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
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--expected-test-sha256", required=True)
    parser.add_argument("--expected-mp-sha256", required=True)
    args = parser.parse_args()

    if sha256(args.test_csv) != args.expected_test_sha256:
        raise ValueError("TextEdge test CSV checksum mismatch")
    if sha256(args.mp_snapshot) != args.expected_mp_sha256:
        raise ValueError("MP snapshot checksum mismatch")

    with Path(args.test_csv).open(newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        raw_rows = list(reader)
    if not fieldnames or "cif_structure" not in fieldnames:
        raise ValueError("TextEdge test CSV lacks cif_structure")

    unique_rows = {}
    for row in raw_rows:
        material_id = str(row["material_id"])
        metadata = {k: v for k, v in row.items() if k != "cif_structure"}
        if material_id in unique_rows:
            previous = {k: v for k, v in unique_rows[material_id].items()
                        if k != "cif_structure"}
            if metadata != previous:
                raise ValueError(f"inconsistent duplicate metadata for {material_id}")
        else:
            unique_rows[material_id] = dict(row)

    frame = pd.read_json(args.mp_snapshot)
    source = {}
    for material_id, entry in zip(frame["material_id"], frame["entry"]):
        material_id = str(material_id)
        if material_id in unique_rows:
            if material_id in source:
                raise ValueError(f"duplicate MP snapshot ID {material_id}")
            source[material_id] = entry
    missing = sorted(set(unique_rows) - set(source))
    if missing:
        raise ValueError(f"MP snapshot misses {len(missing)} test IDs: {missing[:10]}")

    from pymatgen.core import Composition, Structure
    from pymatgen.io.cif import CifWriter

    output_rows = []
    for material_id, row in unique_rows.items():
        structure = Structure.from_dict(source[material_id]["structure"])
        expected = Composition(row["formula"]).reduced_composition
        observed = structure.composition.reduced_composition
        if observed != expected:
            raise ValueError(
                f"composition mismatch for {material_id}: {observed} != {expected}"
            )
        cif = str(CifWriter(structure))
        lines = cif.splitlines()
        title_index = next((i for i, line in enumerate(lines)
                            if line.startswith("data_")), None)
        if title_index is None:
            raise ValueError(f"generated CIF has no data_ title for {material_id}")
        lines[title_index] = "data_" + row["formula"]
        row = dict(row)
        row["cif_structure"] = "\n".join(lines) + "\n"
        output_rows.append(row)

    output = Path(args.output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    report = {
        "schema_version": 1,
        "source_test_csv": str(Path(args.test_csv).resolve()),
        "source_test_sha256": sha256(args.test_csv),
        "mp_snapshot": str(Path(args.mp_snapshot).resolve()),
        "mp_snapshot_sha256": sha256(args.mp_snapshot),
        "raw_rows": len(raw_rows),
        "recovered_unique_rows": len(output_rows),
        "removed_duplicate_rows": len(raw_rows) - len(output_rows),
        "missing_material_ids": missing,
        "composition_mismatches": 0,
        "output_csv": str(output.resolve()),
        "output_csv_sha256": sha256(output),
    }
    manifest = Path(args.manifest)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
