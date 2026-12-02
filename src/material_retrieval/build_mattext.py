"""Build four fixed MatText representation-retrieval tasks."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

from mat2seq_integration.official_adapter import OfficialMat2SeqAdapter, UPSTREAM_COMMIT


MATText_REVISION = "1b31583fd9198f73d2fbd5287d2048205f4a3a03"
REPRESENTATIONS = {
    "slices": "slices",
    "cif_p1": "cif_p1",
    "local_env": "local_env",
    "zmatrix": "zmatrix",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized(value: object) -> str:
    return " ".join(str(value).split()).casefold()


def token_count(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])


def validation_split(material_id: str, seed: int, fraction: float) -> str:
    value = int(hashlib.sha256(f"{seed}:{material_id}".encode()).hexdigest(), 16)
    return "validation" if value / (1 << 256) < fraction else "train"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", required=True, type=Path)
    parser.add_argument("--expected-parquet-sha256", default=None)
    parser.add_argument("--train-parquet", type=Path)
    parser.add_argument("--expected-train-parquet-sha256", default=None)
    parser.add_argument("--validation-fraction", type=float, default=.1)
    parser.add_argument("--split-seed", type=int, default=3407)
    parser.add_argument(
        "--representations", default=",".join(REPRESENTATIONS),
        help="comma-separated subset of slices,cif_p1,local_env,zmatrix",
    )
    parser.add_argument("--mat2seq-repository", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    selected = tuple(value.strip() for value in args.representations.split(",") if value.strip())
    if not selected or len(selected) != len(set(selected)) or not set(selected) <= set(REPRESENTATIONS):
        parser.error("--representations must be a unique non-empty subset of known MatText views")

    parquet_hash = sha256(args.parquet)
    if args.expected_parquet_sha256 and parquet_hash != args.expected_parquet_sha256:
        raise ValueError("MatText parquet checksum mismatch")
    checkout = subprocess.check_output(
        ["git", "-C", str(args.mat2seq_repository), "rev-parse", "HEAD"], text=True
    ).strip()
    if checkout != UPSTREAM_COMMIT:
        raise ValueError(f"Mat2Seq checkout {checkout} != pinned {UPSTREAM_COMMIT}")
    if not 0 < args.validation_fraction < 1:
        parser.error("--validation-fraction must be strictly between zero and one")
    test_frame = pd.read_parquet(args.parquet)
    required = {"material_id", "composition", "cif_p1",
                *(REPRESENTATIONS[name] for name in selected)}
    missing_columns = sorted(required - set(test_frame.columns))
    if missing_columns:
        raise ValueError(f"MatText parquet lacks columns: {missing_columns}")
    test_frame = test_frame.sort_values("material_id", kind="stable").copy()
    if args.limit is not None:
        test_frame = test_frame.iloc[:args.limit]
    if test_frame.material_id.astype(str).duplicated().any():
        raise ValueError("MatText test material IDs are not unique")
    test_frame["benchmark_split"] = "test"
    test_frame["source_sha256"] = parquet_hash
    train_hash = None
    if args.train_parquet:
        train_hash = sha256(args.train_parquet)
        if args.expected_train_parquet_sha256 and train_hash != args.expected_train_parquet_sha256:
            raise ValueError("MatText train parquet checksum mismatch")
        train_frame = pd.read_parquet(args.train_parquet)
        train_missing = sorted(required - set(train_frame.columns))
        if train_missing:
            raise ValueError(f"MatText train parquet lacks columns: {train_missing}")
        train_frame = train_frame.sort_values("material_id", kind="stable").copy()
        if args.limit is not None:
            train_frame = train_frame.iloc[:args.limit]
        train_ids = train_frame.material_id.astype(str)
        test_ids = set(test_frame.material_id.astype(str))
        if train_ids.duplicated().any() or set(train_ids) & test_ids:
            raise ValueError("MatText official train/test material IDs must be unique and disjoint")
        train_frame["benchmark_split"] = train_ids.map(
            lambda value: validation_split(value, args.split_seed, args.validation_fraction)
        )
        train_frame["source_sha256"] = train_hash
        frame = pd.concat((train_frame, test_frame), ignore_index=True)
    else:
        frame = test_frame

    from pymatgen.core import Structure

    adapter = OfficialMat2SeqAdapter(args.mat2seq_repository)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    tasks = {name: [] for name in selected}
    failures = []
    for row in frame.itertuples(index=False):
        material_id = str(row.material_id).strip()
        try:
            structure = Structure.from_str(str(row.cif_p1), fmt="cif")
            mat2seq = adapter.structure_to_text(structure)
        except Exception as exc:
            failures.append({"material_id": material_id,
                             "error": f"{type(exc).__name__}: {exc}"})
            continue
        formula = str(row.composition).strip() or structure.composition.reduced_formula
        left_tokens = token_count(tokenizer, mat2seq)
        for task in selected:
            column = REPRESENTATIONS[task]
            description = str(getattr(row, column)).strip()
            if not description or description.casefold() in {"nan", "none"}:
                continue
            tasks[task].append({
                "material_id": material_id,
                "split": str(row.benchmark_split),
                "mat2seq": mat2seq,
                "description": description,
                "formula": formula,
                "mat2seq_tokens": left_tokens,
                "description_tokens": token_count(tokenizer, description),
                "provenance": {
                    "benchmark": "n0w0f/MatText representation retrieval",
                    "dataset_revision": MATText_REVISION,
                    "source_file_sha256": str(row.source_sha256),
                    "right_representation": task,
                    "mat2seq_upstream_commit": checkout,
                    "mat2seq_adapter_sha256": adapter.adapter_sha256(),
                },
            })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for task, rows in tasks.items():
        task_dir = args.output_dir / task
        task_dir.mkdir(parents=True, exist_ok=True)
        records = task_dir / "records.jsonl"
        with records.open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
        text_counts = Counter(normalized(row["description"]) for row in rows)
        formula_counts = Counter(row["formula"] for row in rows if row["formula"])
        split_counts = Counter(row["split"] for row in rows)
        source_split_counts = Counter(frame["benchmark_split"].astype(str))
        split_retention = {
            split: split_counts.get(split, 0) / max(count, 1)
            for split, count in source_split_counts.items()
        }
        audit = {
            "schema_version": 1,
            "training_ready": bool(rows) and min(split_retention.values()) >= .95,
            "join_success_rate": len(rows) / max(len(frame), 1),
            "minimum_cache_join_success_rate": .95,
            "split_counts": {key: split_counts.get(key, 0)
                             for key in ("train", "validation", "test")},
            "source_split_counts": dict(source_split_counts),
            "split_retention": split_retention,
            "source_rows": len(frame),
            "unique_material_ids": len({row["material_id"] for row in rows}),
            "normalized_duplicate_right_rows": sum(value - 1 for value in text_counts.values()),
            "same_composition_eligible_rows": sum(value for value in formula_counts.values()
                                                    if value >= 2),
            "conversion_failures_shared_across_tasks": failures,
            "protocol": {
                "split": (
                    "official pretrain30k train with deterministic SHA256 train/validation split; "
                    "official test remains protected"
                    if args.train_parquet else "official MatText test parquet only"
                ),
                "left": "official Mat2Seq conversion of MatText cif_p1",
                "right": task,
                "positive_definition": "same unique material_id",
                "task_training_or_selection": bool(args.train_parquet),
            },
        }
        (task_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        manifest = {
            "schema_version": 1,
            "dataset_id": "n0w0f/MatText",
            "dataset_revision": MATText_REVISION,
            "source_file": str(args.parquet.resolve()),
            "source_file_sha256": parquet_hash,
            "official_train_source_file": str(args.train_parquet.resolve()) if args.train_parquet else None,
            "official_train_source_file_sha256": train_hash,
            "official_config": "pretrain30k" if args.train_parquet else "test-only",
            "validation_fraction": args.validation_fraction if args.train_parquet else None,
            "split_seed": args.split_seed if args.train_parquet else None,
            "records_sha256": sha256(records),
            "representation": task,
            "mat2seq_upstream_commit": checkout,
        }
        (task_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        summary[task] = audit
    (args.output_dir / "suite_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not all(value["training_ready"] for value in summary.values()):
        raise SystemExit("one or more MatText tasks retained fewer than 95% of source rows")


if __name__ == "__main__":
    main()
