#!/usr/bin/env python3
"""Validate all ORB cache shards and write one consolidated audit manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from orb_clip_alignment.train import read_arrow  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--expected-pairs", type=int, required=True)
    parser.add_argument("--allow-failures", action="store_true")
    args = parser.parse_args()
    root = Path(args.cache_dir)
    manifests = sorted(root.glob("teacher.shard*-of-*.manifest.json"))
    if not manifests:
        raise SystemExit("No shard manifests found")
    provenance = [json.loads(path.read_text()) for path in manifests]
    fixed_fields = (
        "teacher_name",
        "orb_models_version",
        "orb_models_revision",
        "model_state_sha256",
        "graph_construction_parameters",
        "teacher_hidden_dim",
        "released_cifs_sha256",
    )
    for field in fixed_fields:
        if len({json.dumps(row[field], sort_keys=True) for row in provenance}) != 1:
            raise SystemExit(f"Provenance mismatch across shards: {field}")
    keys: set[tuple[str, str]] = set()
    cached = 0
    for arrow in sorted(root.glob("teacher.shard*-of-*.arrow")):
        rows = read_arrow(arrow)
        with safe_open(str(arrow.with_suffix(".safetensors")), framework="pt") as handle:
            values = handle.get_tensor("mean_node_features")
        if values.ndim != 2 or len(rows) != values.shape[0] or not torch.isfinite(values).all():
            raise SystemExit(f"Invalid tensor shard: {arrow}")
        for row in rows:
            key = (str(row["record_id"]), str(row["structure_hash"]))
            if key in keys:
                raise SystemExit(f"Duplicate record/hash join key: {key}")
            keys.add(key)
        cached += len(rows)
    failures = sum(int(row["failures"]) for row in provenance)
    attempted = sum(int(row["attempted"]) for row in provenance)
    if attempted != args.expected_pairs or cached + failures != attempted:
        raise SystemExit(
            f"Coverage mismatch: expected={args.expected_pairs} attempted={attempted} cached={cached} failures={failures}"
        )
    if failures and not args.allow_failures:
        raise SystemExit(f"Cache contains {failures} audited failures; inspect *.failures.jsonl")
    report = {
        "schema_version": 1,
        "setting": "unrestricted pretrained-teacher",
        "expected_pairs": args.expected_pairs,
        "attempted": attempted,
        "cached": cached,
        "failures": failures,
        "unique_record_structure_keys": len(keys),
        "provenance": {field: provenance[0][field] for field in fixed_fields},
        "status": "valid_with_audited_failures" if failures else "valid_complete",
    }
    (root / "cache_manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (root / "CACHE_STAGE_REPORT.md").write_text(
        "# ORB teacher cache stage\n\n"
        f"Status: **{report['status']}**. The four shards attempted {attempted:,} "
        f"Mat2Seq–CIF pairs, cached {cached:,} unnormalized mean-pooled ORB vectors, "
        f"and recorded {failures:,} failures in the audit JSONL files. "
        "This is an unrestricted pretrained-teacher artifact.\n"
    )
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
