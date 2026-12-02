"""Audit the pinned official MatBind parquet files and reproduce its split.

This mirrors MatBindDataModule.setup and explicitly audits both possible parquet
iteration orders.  Upstream uses ``Path.iterdir()`` without sorting, so the
published counts are used to identify the order that generated the paper split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def norm(value: object) -> str:
    return " ".join(str(value).split()).casefold()


def duplicate_excess(values: pd.Series) -> int:
    counts = Counter(norm(value) for value in values.dropna())
    return sum(count - 1 for count in counts.values() if count > 1)


def read_textedge_ids(path: Path | None) -> tuple[set[str], set[str]]:
    if path is None or not path.exists():
        return set(), set()
    ids: set[str] = set()
    descriptions: set[str] = set()
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            ids.add(str(row["material_id"]))
            descriptions.add(norm(row["description"]))
    return ids, descriptions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--textedge-records", type=Path)
    parser.add_argument("--central-modality", default="crystal_structure")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frac-train", type=float, default=.95)
    args = parser.parse_args()

    files = sorted(args.data_dir.glob("*.parquet"))
    if not files:
        raise SystemExit("no parquet files found")
    frames = []
    file_schemas = {}
    for path in files:
        file_schemas[path.name] = pq.ParquetFile(path).schema_arrow.names
        if path.name == "crystal_structure.parquet":
            frame = pd.read_parquet(path, columns=["material_id"])
            frame["has_crystal_structure"] = True
        elif path.name == "text.parquet":
            frame = pd.read_parquet(path, columns=["material_id", "text"])
        else:
            frame = pd.read_parquet(path)
        frames.append((path, frame))
    central_column = (
        "has_crystal_structure"
        if args.central_modality == "crystal_structure"
        else args.central_modality
    )
    def split_for_order(ordered_frames):
        merged = ordered_frames[0][1]
        for _, frame in ordered_frames[1:]:
            merged = merged.merge(frame, on="material_id", how="outer")
        eligible = merged.dropna(subset=[central_column])
        shuffled = eligible.sample(frac=1.0, random_state=args.seed)
        train, validation = train_test_split(
            shuffled, train_size=args.frac_train, random_state=args.seed
        )
        paired_train = train.dropna(subset=["has_crystal_structure", "text"])
        paired_validation = validation.dropna(subset=["has_crystal_structure", "text"])
        return merged, eligible, train, validation, paired_train, paired_validation

    orders = [frames, list(reversed(frames))] if len(frames) == 2 else [frames]
    candidates = []
    for order in orders:
        values = split_for_order(order)
        candidates.append((order, values))
    expected = (147592, 7769, 146990, 7659)
    matches = [
        item for item in candidates
        if tuple(len(value) for value in item[1][2:]) == expected
    ]
    if len(matches) == 1:
        selected_order, values = matches[0]
    else:
        # Preserve the structure parquet's order: this is the logical order for
        # the paper's structure-anchored split. The mismatch remains explicit
        # in the report and blocks downstream formal evaluation.
        selected_order, values = next(
            item for item in candidates
            if item[0][0][0].name == "crystal_structure.parquet"
        )
    merged, eligible, train, validation, paired_train, paired_validation = values
    merge_order = [path.name for path, _ in selected_order]

    textedge_ids, textedge_descriptions = read_textedge_ids(args.textedge_records)
    val_ids = set(paired_validation.material_id.astype(str))
    val_descriptions = set(map(norm, paired_validation.text))
    report = {
        "schema_version": 1,
        "protocol": {
            "source": "MatBindDataModule.setup",
            "central_modality": args.central_modality,
            "central_availability_column": central_column,
            "seed": args.seed,
            "frac_train": args.frac_train,
            "merge_how": "outer",
            "merge_order": merge_order,
        },
        "files": {
            path.name: {
                "sha256": sha256(path),
                "rows": len(frame),
                "columns": file_schemas[path.name],
                "unique_material_ids": int(frame.material_id.nunique()),
                "duplicate_material_ids": int(frame.material_id.duplicated().sum()),
            }
            for path, frame in frames
        },
        "counts": {
            "outer_merged": len(merged),
            "central_eligible": len(eligible),
            "train_central": len(train),
            "validation_central": len(validation),
            "train_crystal_text_pairs": len(paired_train),
            "validation_crystal_text_pairs": len(paired_validation),
        },
        "duplicates": {
            "paired_train_text_excess": duplicate_excess(paired_train.text),
            "paired_validation_text_excess": duplicate_excess(paired_validation.text),
        },
        "textedge_overlap": {
            "reference_rows": len(textedge_ids),
            "validation_id_overlap": len(val_ids & textedge_ids),
            "validation_id_fraction": len(val_ids & textedge_ids) / len(val_ids) if val_ids else 0,
            "validation_exact_normalized_description_overlap": len(val_descriptions & textedge_descriptions),
            "validation_description_fraction": (
                len(val_descriptions & textedge_descriptions) / len(val_descriptions)
                if val_descriptions else 0
            ),
        },
        "paper_expected": {
            "central_train": 147592,
            "central_validation": 7769,
            "paired_text_train": 146990,
            "paired_text_validation": 7659,
        },
        "merge_order_candidates": [
            {
                "order": [path.name for path, _ in order],
                "counts": {
                    "outer_merged": len(values[0]),
                    "central_eligible": len(values[1]),
                    "train_central": len(values[2]),
                    "validation_central": len(values[3]),
                    "train_crystal_text_pairs": len(values[4]),
                    "validation_crystal_text_pairs": len(values[5]),
                },
            }
            for order, values in candidates
        ],
    }
    report["paper_counts_match"] = {
        "central_train": len(train) == 147592,
        "central_validation": len(validation) == 7769,
        "paired_text_train": len(paired_train) == 146990,
        "paired_text_validation": len(paired_validation) == 7659,
    }
    report["paper_merge_order_uniquely_identified"] = len(matches) == 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
