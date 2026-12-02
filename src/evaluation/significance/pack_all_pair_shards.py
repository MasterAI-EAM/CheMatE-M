"""Validate and combine all-pair significance shards with global Holm families."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .all_pairs import all_pairs, registry_names
from .analysis import write_results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-root", required=True, type=Path)
    parser.add_argument("--registry", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    pairs = all_pairs(registry_names(args.registry))
    output = []
    observed = set()
    for index, pair in enumerate(pairs):
        path = args.shard_root / f"pair_{index:03d}" / "pairwise_results.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        payload = json.loads(path.read_text())
        if payload.get("status") != "SIGNIFICANCE_ANALYSIS_COMPLETE":
            raise ValueError(f"incomplete significance shard: {path}")
        expected = f"{pair[0]} vs {pair[1]}"
        comparisons = {row.get("comparison") for row in payload.get("rows", [])}
        if comparisons != {expected}:
            raise ValueError(f"unexpected comparison in {path}: {comparisons}")
        if expected in observed or not payload.get("rows"):
            raise ValueError(f"duplicate or empty comparison shard: {expected}")
        observed.add(expected)
        output.extend(payload["rows"])
    if len(observed) != len(pairs):
        raise ValueError("all-pair comparison coverage is incomplete")
    write_results(output, args.output_dir, status="ALL_MODEL_PAIRWISE_SIGNIFICANCE_COMPLETE")
    status = {
        "status": "ALL_MODEL_PAIRWISE_SIGNIFICANCE_COMPLETE",
        "models": registry_names(args.registry),
        "model_count": len(registry_names(args.registry)),
        "comparison_count": len(pairs),
        "result_rows": len(output),
    }
    (args.output_dir / "coverage.json").write_text(json.dumps(status, indent=2) + "\n")


if __name__ == "__main__":
    main()
