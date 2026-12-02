"""Friedman/Nemenyi mean-rank analysis over the formal retrieval matrix."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pandas as pd

from .matbench_r2_significance import nemenyi_matrix, write_cd_plot


PROBE_ENDPOINTS = {
    "textedge": ("textedge", "textedge"),
    "matbind_disjoint": ("textedge", "matbind_disjoint"),
    "matbind_full": ("textedge", "matbind_full"),
    "matbind_trained": ("matbind", "matbind_probe_test"),
}
HEAD_FREE_ENDPOINTS = {
    "clac_mp": ("clac_mp", "paper_candidate_pool"),
    "clac_jarvis": ("clac_jarvis", "paper_candidate_pool"),
    "mattext_slices": ("mattext_slices", "full_pool"),
    "mattext_cif_p1": ("mattext_cif_p1", "full_pool"),
    "mattext_local_env": ("mattext_local_env", "full_pool"),
}
PROFILES = {
    "primary7": (
        "textedge", "matbind_trained", "clac_mp", "clac_jarvis",
        "mattext_slices", "mattext_cif_p1", "mattext_local_env",
    ),
    "sensitivity9": (
        "textedge", "matbind_trained", "matbind_disjoint", "matbind_full",
        "clac_mp", "clac_jarvis", "mattext_slices", "mattext_cif_p1",
        "mattext_local_env",
    ),
}


def registry_models(path: Path) -> list[str]:
    with path.open(newline="") as handle:
        rows = csv.reader((line for line in handle if not line.startswith("#")), delimiter="\t")
        return [row[0] for row in rows]


def exclude_models(models: list[str], exclusions: tuple[str, ...]) -> list[str]:
    unknown = sorted(set(exclusions) - set(models))
    if unknown:
        raise ValueError(f"mean-rank exclusions are absent from registry: {unknown}")
    selected = [model for model in models if model not in exclusions]
    if len(selected) < 3:
        raise ValueError("Friedman/Nemenyi analysis requires at least three included models")
    return selected


def bidirectional_mrr(metrics: dict, condition: str) -> float:
    block = metrics[condition]
    directions = list(block.values())
    if len(directions) != 2 or not all("mrr@10" in row for row in directions):
        raise ValueError(f"expected exactly two retrieval directions under {condition}")
    return sum(float(row["mrr@10"]) for row in directions) / 2.0


def collect_probe(path: Path, dataset: str, models: list[str]) -> dict[str, float]:
    frame = pd.read_csv(path)
    selected = frame[
        (frame["dataset"] == dataset)
        & (frame["condition"] == "standard")
        & (frame["metric"] == "mrr@10")
        & (frame["model"].isin(models))
    ]
    counts = selected.groupby("model")["seed"].nunique()
    if set(counts.index) != set(models) or not (counts == 20).all():
        raise ValueError(f"{dataset} does not contain 20 seeds for every registry model")
    return selected.groupby("model")["value"].mean().to_dict()


def collect_scores(args, models: list[str]) -> pd.DataFrame:
    rows = []
    for endpoint, (source, dataset) in PROBE_ENDPOINTS.items():
        path = args.textedge_seed_scores if source == "textedge" else args.matbind_seed_scores
        values = collect_probe(path, dataset, models)
        rows.extend({"endpoint": endpoint, "model": model, "mrr@10": values[model]}
                    for model in models)
    for endpoint, (task, condition) in HEAD_FREE_ENDPOINTS.items():
        root = args.material_root
        if endpoint == "clac_mp" and args.clac_mp_root is not None:
            root = args.clac_mp_root
            task = args.clac_mp_task
        for model in models:
            path = root / task / model / "test_metrics.json"
            if not path.is_file():
                raise FileNotFoundError(path)
            value = bidirectional_mrr(json.loads(path.read_text()), condition)
            rows.append({"endpoint": endpoint, "model": model, "mrr@10": value})
    frame = pd.DataFrame(rows)
    expected = set(PROBE_ENDPOINTS) | set(HEAD_FREE_ENDPOINTS)
    observed = set(frame["endpoint"])
    if observed != expected or len(frame) != len(expected) * len(models):
        raise ValueError("retrieval endpoint/model matrix is incomplete")
    return frame


def analyze_profile(frame: pd.DataFrame, models: list[str], name: str, output: Path) -> dict:
    endpoints = PROFILES[name]
    selected = frame[frame["endpoint"].isin(endpoints)]
    pivot = selected.pivot(index="endpoint", columns="model", values="mrr@10")
    pivot = pivot.loc[list(endpoints), models]
    if pivot.isna().any().any() or pivot.shape != (len(endpoints), len(models)):
        raise ValueError(f"incomplete pivot for {name}: {pivot.shape}")
    mean_ranks, nemenyi, friedman_p = nemenyi_matrix(pivot)
    task_ranks = pivot.rank(axis=1, ascending=False, method="average")
    pivot.to_csv(output / f"{name}_scores.csv")
    task_ranks.to_csv(output / f"{name}_task_ranks.csv")
    mean_ranks.rename("mean_rank").to_csv(output / f"{name}_mean_ranks.csv")
    nemenyi.to_csv(output / f"{name}_nemenyi_pvalues.csv")
    status = {
        "profile": name,
        "metric": "mrr@10",
        "rank_direction": "higher_score_is_better; rank_1_is_best",
        "models": len(models),
        "blocks": len(endpoints),
        "endpoints": list(endpoints),
        "friedman_p_value": friedman_p,
        "mean_ranks": {str(key): float(value) for key, value in mean_ranks.items()},
        "method": "Demsar Friedman omnibus plus all-pairs Nemenyi post-hoc",
    }
    (output / f"{name}_friedman.json").write_text(json.dumps(status, indent=2) + "\n")
    write_cd_plot(
        mean_ranks, nemenyi, {}, output,
        title=f"Retrieval {name}: MRR@10 mean ranks across {len(endpoints)} endpoints",
        filename_stem=f"{name}_critical_difference",
    )
    return status


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", required=True, type=Path)
    parser.add_argument("--textedge-seed-scores", required=True, type=Path)
    parser.add_argument("--matbind-seed-scores", required=True, type=Path)
    parser.add_argument("--material-root", required=True, type=Path)
    parser.add_argument(
        "--clac-mp-root",
        type=Path,
        help=(
            "Optional separate root for the formal full-query CLaC-MP results. "
            "When omitted, CLaC-MP is read from --material-root for backward compatibility."
        ),
    )
    parser.add_argument(
        "--clac-mp-task",
        default="clac_mp_full",
        help="Task directory beneath --clac-mp-root (default: clac_mp_full).",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--exclude-models", default="",
        help="comma-separated registry model names excluded only from mean-rank analysis",
    )
    args = parser.parse_args()
    registry = registry_models(args.registry)
    exclusions = tuple(value.strip() for value in args.exclude_models.split(",") if value.strip())
    models = exclude_models(registry, exclusions)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = collect_scores(args, models)
    frame.to_csv(args.output_dir / "all_endpoint_scores.csv", index=False)
    statuses = [analyze_profile(frame, models, name, args.output_dir) for name in PROFILES]
    completion = {
        "status": "RETRIEVAL_FRIEDMAN_NEMENYI_COMPLETE",
        "model_count": len(models),
        "registry_model_count": len(registry),
        "mean_rank_excluded_models": list(exclusions),
        "profiles": statuses,
        "scope": {
            "primary7": "seven primary endpoints after excluding Z-matrix; MatBind uses its independently trained probe on the protected test split",
            "sensitivity9": "primary7 plus TextEdge-head transfer to MatBind-disjoint and MatBind-full",
            "cLaC_pool": "fixed paper_candidate_pool of 1024 candidates",
            "mattext_pool": "complete full_pool; SLICES, CIF-P1 and local-env only; Z-matrix excluded by protocol",
            "probe_aggregation": "mean over 20 independent head-training seeds before ranking",
            "model_filter_scope": "exclusions apply only to mean-rank/Friedman/Nemenyi; source evaluations and significance matrices remain unchanged",
            "clac_mp_root": str(args.clac_mp_root or args.material_root),
            "clac_mp_task": args.clac_mp_task if args.clac_mp_root else "clac_mp",
        },
    }
    (args.output_dir / "status.json").write_text(json.dumps(completion, indent=2) + "\n")
    print(json.dumps(completion, indent=2))


if __name__ == "__main__":
    main()
