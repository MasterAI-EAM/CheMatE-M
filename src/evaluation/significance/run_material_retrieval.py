"""Paired significance analysis for the expanded head-free retrieval suite."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .analysis import analyze_retrieval, read_jsonl, write_results
from .core import paired_mean_test


COMPARISONS = (
    ("Mat2Seq-MLM-final2158", "ModernBERT-base"),
    ("Mat2Seq-MLM-final2158-ORBCLIP-align3", "Mat2Seq-MLM-final2158"),
    ("Mat2Seq-MLM-final2158-ORBCLIP-align3-TextEdge-PFCL",
     "Mat2Seq-MLM-final2158-ORBCLIP-align3"),
)


def tasks(path: Path) -> list[dict]:
    fields = ("key", "records_rel", "benchmark", "task", "left_label",
              "right_label", "paper_pools")
    with path.open(newline="") as handle:
        reader = csv.reader((line for line in handle if not line.startswith("#")),
                            delimiter="\t")
        return [dict(zip(fields, row)) for row in reader if row]


def mattext_macro(root: Path, task_rows: list[dict], models: list[str],
                  bootstrap: int, permutations: int, seed: int,
                  comparisons=COMPARISONS) -> list[dict]:
    """Equal-weight selected views, then directions, within each material block."""
    mattext = [task for task in task_rows if task["benchmark"] == "MatText"]
    if len(mattext) not in (3, 4):
        raise ValueError("MatText macro requires the three primary views or legacy four views")
    view_count = len(mattext)
    loaded = {}
    for model in models:
        loaded[model] = {}
        for task in mattext:
            rows = read_jsonl(root / task["key"] / model / "test_query_metrics.jsonl")
            loaded[model][task["key"]] = rows
    output = []
    for comparison_index, (model_a, model_b) in enumerate(comparisons):
        conditions = set.intersection(*(
            {row["condition"] for row in loaded[model][task["key"]]}
            for model in (model_a, model_b) for task in mattext
        ))
        for condition in sorted(conditions):
            indices = {}
            material_sets = []
            for model in (model_a, model_b):
                indices[model] = {}
                for task in mattext:
                    grouped = defaultdict(list)
                    for row in loaded[model][task["key"]]:
                        if row["condition"] == condition:
                            grouped[str(row["material_id"])].append(row)
                    indices[model][task["key"]] = grouped
                    material_sets.append(set(grouped))
            materials = sorted(set.intersection(*material_sets))
            if not materials:
                continue
            for field, metric in (
                ("reciprocal_rank@10", "mrr@10"), ("ndcg@10", "ndcg@10"),
                ("hit@1", "recall@1"), ("hit@5", "recall@5"),
                ("hit@10", "recall@10"),
            ):
                values = {}
                for model in (model_a, model_b):
                    values[model] = [float(np.mean([
                        row[field]
                        for task in mattext
                        for row in indices[model][task["key"]][material]
                    ])) for material in materials]
                result = paired_mean_test(
                    values[model_a], values[model_b], bootstrap, permutations,
                    seed + comparison_index,
                )
                output.append({
                    "benchmark": "MatText", "protocol": f"{view_count}_view_equal_weight_macro",
                    "task": "MatText-macro", "condition": condition,
                    "comparison": f"{model_a} vs {model_b}", "metric": metric,
                    "direction": f"{view_count}_view_bidirectional_mean",
                    "effect_a_minus_b": result.effect,
                    "ci95_low": result.ci95_low, "ci95_high": result.ci95_high,
                    "p_value": result.p_value, "n_blocks": result.n_blocks,
                    "test": "paired_randomization",
                })
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--tasks", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--permutation-resamples", type=int, default=100_000)
    parser.add_argument("--randomization-seed", type=int, default=20260815)
    args = parser.parse_args()
    required_models = sorted({name for pair in COMPARISONS for name in pair})
    task_rows = tasks(args.tasks)
    output = []
    for task_index, task in enumerate(task_rows):
        model_paths = {
            model: str(args.root / task["key"] / model)
            for model in required_models
        }
        experiment = {
            "kind": "retrieval",
            "benchmark": task["benchmark"],
            "protocol": "frozen_backbone_head_free_full_pool",
            "task": task["task"],
            "block_field": "material_id",
            "summary_direction": "bidirectional_mean",
            "identity_fields": ["positive_id", "candidate_count"],
            "query_file": "test_query_metrics.jsonl",
            "models": model_paths,
            "comparisons": [list(pair) for pair in COMPARISONS],
        }
        output += analyze_retrieval(
            experiment, args.bootstrap_resamples, args.permutation_resamples,
            args.randomization_seed + task_index * 100,
        )
    output += mattext_macro(
        args.root, task_rows, required_models, args.bootstrap_resamples,
        args.permutation_resamples, args.randomization_seed + 10_000,
    )
    write_results(output, args.output_dir)


if __name__ == "__main__":
    main()
