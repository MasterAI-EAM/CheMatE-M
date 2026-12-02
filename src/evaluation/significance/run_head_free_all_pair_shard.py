"""Run one all-model comparison shard for a head-free retrieval suite."""

from __future__ import annotations

import argparse
from pathlib import Path

from .all_pairs import all_pairs, registry_names
from .analysis import analyze_retrieval, write_results
from .run_material_retrieval import mattext_macro, tasks


def chemrxiv(args, pair):
    model_paths = {model: str(args.root / model) for model in pair}
    missing = [model for model, path in model_paths.items()
               if not (Path(path) / "test_query_metrics.jsonl").is_file()]
    if missing:
        raise SystemExit(f"missing ChemRxiv query exports: {missing}")
    experiment = {
        "kind": "retrieval",
        "benchmark": "chemrxiv",
        "protocol": "mteb_test_full_corpus_frozen_backbone_head_free_all_models",
        "task": "ChemRxivRetrieval",
        "block_field": "query_id",
        "summary_direction": "query_to_document_mean",
        "identity_fields": ["relevant_doc_id"],
        "query_file": "test_query_metrics.jsonl",
        "models": model_paths,
        "comparisons": [list(pair)],
    }
    return analyze_retrieval(
        experiment, args.bootstrap_resamples, args.permutation_resamples,
        args.randomization_seed + args.comparison_index,
    )


def material(args, pair):
    task_rows = tasks(args.tasks)
    output = []
    for task_index, task in enumerate(task_rows):
        experiment = {
            "kind": "retrieval",
            "benchmark": task["benchmark"],
            "protocol": "frozen_backbone_head_free_full_pool_all_models",
            "task": task["task"],
            "block_field": "material_id",
            "summary_direction": "bidirectional_mean",
            "identity_fields": ["positive_id", "candidate_count"],
            "query_file": "test_query_metrics.jsonl",
            "models": {
                model: str(args.root / task["key"] / model) for model in pair
            },
            "comparisons": [list(pair)],
        }
        output += analyze_retrieval(
            experiment, args.bootstrap_resamples, args.permutation_resamples,
            args.randomization_seed + args.comparison_index * 100 + task_index,
        )
    mattext_rows = [task for task in task_rows if task["benchmark"].casefold() == "mattext"]
    if mattext_rows:
        if len(mattext_rows) not in (3, 4):
            raise SystemExit("MatText macro requires three primary or four legacy views")
        output += mattext_macro(
            args.root, task_rows, list(pair), args.bootstrap_resamples,
            args.permutation_resamples,
            args.randomization_seed + args.comparison_index * 100 + 10_000,
            comparisons=[pair],
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True, choices=("chemrxiv", "material"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--registry", required=True, type=Path)
    parser.add_argument("--tasks", type=Path)
    parser.add_argument("--comparison-index", required=True, type=int)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--permutation-resamples", type=int, default=100_000)
    parser.add_argument("--randomization-seed", type=int, default=20260816)
    args = parser.parse_args()
    names = registry_names(args.registry)
    pairs = all_pairs(names)
    if not 0 <= args.comparison_index < len(pairs):
        raise SystemExit(
            f"comparison index {args.comparison_index} outside 0..{len(pairs)-1}"
        )
    pair = pairs[args.comparison_index]
    if args.suite == "material":
        if args.tasks is None:
            raise SystemExit("--tasks is required for the material suite")
        rows = material(args, pair)
    else:
        rows = chemrxiv(args, pair)
    write_results(rows, args.output_dir)


if __name__ == "__main__":
    main()
