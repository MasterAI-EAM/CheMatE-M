#!/usr/bin/env python3
"""Prepare released Mat2Seq sequences for mixed MLM.

This script deliberately accepts only author-released Mat2Seq artifacts.  It
decodes released token ids when an aligned id manifest exists and otherwise
regenerates text from the released preprocessed CIF records through the pinned
official adapter.  Dataset construction is run on a compute node.
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import random
import sys
from pathlib import Path

from datasets import Dataset
from mat2seq_payload import iter_records

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from mat2seq_integration.official_adapter import OfficialMat2SeqAdapter, UPSTREAM_COMMIT


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-repo", required=True)
    parser.add_argument("--released-cifs", required=True)
    parser.add_argument("--excluded-ids", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--modernbert-tokenizer", required=True)
    parser.add_argument("--target-token-budget", type=int, default=0)
    parser.add_argument("--clean-dataset")
    parser.add_argument("--mat2seq-token-fraction", type=float, default=0.15)
    return parser.parse_args()


def load_pickle(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as handle:
        return pickle.load(handle)


def main():
    args = arguments()
    excluded = {
        line.strip() for line in Path(args.excluded_ids).read_text().splitlines()
        if line.strip()
    }
    adapter = OfficialMat2SeqAdapter(args.official_repo)
    payload = load_pickle(Path(args.released_cifs))
    target_token_budget = args.target_token_budget
    if args.split == "train" and args.clean_dataset and not target_token_budget:
        from datasets import load_from_disk
        clean = load_from_disk(args.clean_dataset)
        clean_tokens = sum(int(value) for value in clean["token_count"])
        target_token_budget = round(
            clean_tokens * args.mat2seq_token_fraction / (1.0 - args.mat2seq_token_fraction)
        )
    from transformers import AutoTokenizer
    from pymatgen.core import Structure
    tokenizer = AutoTokenizer.from_pretrained(args.modernbert_tokenizer)
    source_rows = list(iter_records(payload))
    random.Random(args.seed).shuffle(source_rows)
    rows = []
    token_total = 0
    for record_id, value in source_rows:
        if target_token_budget and token_total >= target_token_budget:
            break
        if record_id in excluded:
            continue
        structure = Structure.from_str(value, fmt="cif") if isinstance(value, str) else value
        text = adapter.structure_to_text(structure)
        row = {
            "record_id": record_id,
            "text": text,
            "token_count": len(tokenizer(text, add_special_tokens=True)["input_ids"]),
        }
        rows.append(row)
        token_total += row["token_count"]
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(rows).save_to_disk(str(output / args.split))
    manifest = {
        "schema_version": 1,
        "source": "official Mat2Seq released CIF data; official-code regenerated",
        "upstream_commit": UPSTREAM_COMMIT,
        "adapter_sha256": adapter.adapter_sha256(),
        "split": args.split,
        "rows": len(rows),
        "modernbert_tokens": token_total,
        "target_token_budget": target_token_budget,
        "excluded_ids": len(excluded),
    }
    (output / f"{args.split}_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
