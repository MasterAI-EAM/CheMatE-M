"""Seed-level CheMatE-style ANOVA/Tukey and Friedman/Nemenyi analysis."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import f_oneway
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from statsmodels.stats.anova import AnovaRM
from statsmodels.stats.multicomp import pairwise_tukeyhsd

from .cd_diagrams import run_cd


REGRESSION_TASKS = (
    "gvrh", "kvrh", "dielectric", "phonons", "perovskites", "jdft2d",
    "form_energy", "bandgap",
)
RETRIEVAL_METRICS = ("mrr@10", "ndcg@10", "recall@1", "recall@5", "recall@10")
CONDITIONS = ("standard", "formula_masked", "same_composition_hard_negatives")


def parse_seeds(value: str) -> list[int]:
    seeds = [int(item) for item in value.split(",") if item.strip()]
    if len(seeds) != len(set(seeds)) or not seeds:
        raise ValueError("seeds must be a non-empty unique list")
    return seeds


def read_prediction_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def collect_matbench(root: Path, config: Path, seeds: list[int]) -> tuple[pd.DataFrame, list[str]]:
    cfg = yaml.safe_load(config.read_text())
    models = list(cfg["models"])
    output = []
    for seed in seeds:
        for model in models:
            for task, task_spec in cfg["tasks"].items():
                rows = []
                ids = set()
                truths: dict[str, float] = {}
                for fold in range(5):
                    path = root / f"seed_{seed}" / model / task / f"fold_{fold}" / "predictions.csv"
                    fold_rows = read_prediction_rows(path)
                    if not fold_rows:
                        raise ValueError(f"empty predictions: {path}")
                    for row in fold_rows:
                        mbid = row["mbid"]
                        if mbid in ids:
                            raise ValueError(f"duplicate OOF mbid: {seed}/{model}/{task}/{mbid}")
                        ids.add(mbid)
                        truths[mbid] = float(row["true"])
                        rows.append(row)
                if task_spec["task_type"] == "regression":
                    truth = np.asarray([float(row["true"]) for row in rows])
                    prediction = np.asarray([float(row["prediction"]) for row in rows])
                    metrics = {
                        "r2": r2_score(truth, prediction),
                        "mae": mean_absolute_error(truth, prediction),
                        "rmse": np.sqrt(mean_squared_error(truth, prediction)),
                    }
                else:
                    truth = np.asarray([int(row["true"]) for row in rows])
                    prediction = np.asarray([int(row["pred_label"]) for row in rows])
                    probability = np.asarray([float(row["prob_1"]) for row in rows])
                    metrics = {
                        "balanced_accuracy": balanced_accuracy_score(truth, prediction),
                        "f1": f1_score(truth, prediction, average="weighted"),
                        "roc_auc": roc_auc_score(truth, probability),
                    }
                for metric, value in metrics.items():
                    output.append({
                        "benchmark": "matbench", "dataset": task, "condition": "standard",
                        "model": model, "seed": seed, "metric": metric,
                        "value": float(value), "n_examples": len(rows),
                    })
    return pd.DataFrame(output), models


def retrieval_value(condition_data: dict, metric: str) -> float:
    if "query_to_document" in condition_data:
        return float(condition_data["query_to_document"][metric])
    directions = ("mat2seq_to_description", "description_to_mat2seq")
    return float(np.mean([condition_data[direction][metric] for direction in directions]))


def registry_models(path: Path) -> list[str]:
    with path.open(newline="") as handle:
        lines = (line for line in handle if not line.startswith("#"))
        reader = csv.reader(lines, delimiter="\t")
        return [row[0] for row in reader]


def collect_retrieval(root: Path, registry: Path, seeds: list[int],
                      benchmarks: tuple[str, ...] = ("textedge", "matbind_disjoint", "matbind_full")) -> tuple[pd.DataFrame, list[str]]:
    models = registry_models(registry)
    output = []
    expected_examples = {}
    for seed in seeds:
        for benchmark in benchmarks:
            for model in models:
                path = root / f"seed_{seed}" / benchmark / model / "test_metrics.json"
                if not path.is_file():
                    raise FileNotFoundError(path)
                metrics = json.loads(path.read_text())
                for condition in CONDITIONS:
                    data = metrics if condition == "standard" else metrics.get(condition)
                    if not data:
                        continue
                    n_examples = int(data.get("rows", data.get("eligible_queries", 0)))
                    key = (benchmark, condition)
                    if key in expected_examples and expected_examples[key] != n_examples:
                        raise ValueError(
                            f"retrieval population mismatch {key}: {n_examples} != {expected_examples[key]}"
                        )
                    expected_examples[key] = n_examples
                    for metric in RETRIEVAL_METRICS:
                        output.append({
                            "benchmark": benchmark, "dataset": benchmark,
                            "condition": condition, "model": model, "seed": seed,
                            "metric": metric, "value": retrieval_value(data, metric),
                            "n_examples": n_examples,
                        })
    return pd.DataFrame(output), models


def validate_complete(frame: pd.DataFrame, models: list[str], seeds: list[int]) -> None:
    expected = {(model, seed) for model in models for seed in seeds}
    for keys, group in frame.groupby(["benchmark", "dataset", "condition", "metric"]):
        observed = set(zip(group["model"], group["seed"]))
        if observed != expected:
            missing = sorted(expected - observed)
            extra = sorted(observed - expected)
            raise ValueError(f"incomplete seeded grid {keys}: missing={missing[:5]} extra={extra[:5]}")


def tukey_tables(frame: pd.DataFrame, models: list[str], alpha: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    anova_rows, tukey_rows, best_rows = [], [], []
    group_columns = ["benchmark", "dataset", "condition", "metric"]
    for keys, group in frame.groupby(group_columns, sort=True):
        grouped = [group.loc[group["model"] == model, "value"].to_numpy() for model in models]
        statistic, p_value = f_oneway(*grouped)
        rm = AnovaRM(group, depvar="value", subject="seed", within=["model"]).fit()
        rm_row = rm.anova_table.iloc[0]
        anova_rows.append(dict(zip(group_columns, keys)) | {
            "one_way_f": float(statistic), "one_way_p": float(p_value),
            "repeated_measures_f": float(rm_row["F Value"]),
            "repeated_measures_p": float(rm_row["Pr > F"]),
            "n_models": len(models), "n_seeds": int(group["seed"].nunique()),
        })
        result = pairwise_tukeyhsd(group["value"], group["model"], alpha=alpha)
        table = result.summary().data
        headers = [str(value).replace("p-adj", "p_adj") for value in table[0]]
        pair_rows = []
        for values in table[1:]:
            row = dict(zip(headers, values))
            row.update(dict(zip(group_columns, keys)))
            pair_rows.append(row)
            tukey_rows.append(row)
        means = group.groupby("model")["value"].mean().sort_values(ascending=False)
        best = str(means.index[0])
        indistinguishable = {best}
        for row in pair_rows:
            pair = {str(row["group1"]), str(row["group2"])}
            if best in pair and not bool(row["reject"]):
                indistinguishable |= pair
        for model, mean in means.items():
            best_rows.append(dict(zip(group_columns, keys)) | {
                "model": model, "mean": float(mean), "best_model": best,
                "in_best_group": model in indistinguishable,
            })
    return pd.DataFrame(anova_rows), pd.DataFrame(tukey_rows), pd.DataFrame(best_rows)


def write_cd(frame: pd.DataFrame, output: Path) -> None:
    regression = frame[
        (frame["benchmark"] == "matbench")
        & (frame["dataset"].isin(REGRESSION_TASKS))
        & (frame["metric"] == "r2")
    ]
    if regression.empty:
        return
    summary = regression.groupby(["dataset", "model"])["value"].mean().reset_index()
    pivot = summary.pivot(index="dataset", columns="model", values="value").dropna(axis=1)
    if pivot.shape[0] != len(REGRESSION_TASKS):
        raise ValueError(f"CD input requires all {len(REGRESSION_TASKS)} regression tasks")
    fig, axis = plt.subplots(figsize=(12, 6))
    ranks, nemenyi, friedman_p = run_cd(
        pivot, f"Matbench regression R2 ({pivot.shape[0]} tasks)", axis
    )
    fig.tight_layout()
    fig.savefig(output / "matbench_r2_critical_difference.png", dpi=180, bbox_inches="tight")
    fig.savefig(output / "matbench_r2_critical_difference.pdf", bbox_inches="tight")
    plt.close(fig)
    ranks.rename("mean_rank").to_csv(output / "matbench_r2_mean_ranks.csv")
    nemenyi.to_csv(output / "matbench_r2_nemenyi.csv")
    (output / "matbench_r2_friedman.json").write_text(
        json.dumps({"p_value": float(friedman_p), "tasks": list(pivot.index)}, indent=2) + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", required=True, choices=("matbench", "retrieval"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--retrieval-benchmarks", default="textedge,matbind_disjoint,matbind_full")
    args = parser.parse_args()
    seeds = parse_seeds(args.seeds)
    if args.kind == "matbench":
        if not args.config:
            raise SystemExit("--config is required for matbench")
        frame, models = collect_matbench(args.root, args.config, seeds)
    else:
        if not args.registry:
            raise SystemExit("--registry is required for retrieval")
        benchmarks = tuple(value for value in args.retrieval_benchmarks.split(",") if value)
        frame, models = collect_retrieval(args.root, args.registry, seeds, benchmarks)
    validate_complete(frame, models, seeds)
    anova, tukey, best = tukey_tables(frame, models, args.alpha)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / "seed_scores.csv", index=False)
    anova.to_csv(args.output_dir / "anova.csv", index=False)
    tukey.to_csv(args.output_dir / "tukey_hsd.csv", index=False)
    best.to_csv(args.output_dir / "best_groups.csv", index=False)
    write_cd(frame, args.output_dir)
    status = {
        "status": "SEEDED_TUKEY_COMPLETE", "kind": args.kind,
        "models": models, "seeds": seeds, "score_rows": len(frame),
        "anova_families": len(anova), "tukey_rows": len(tukey),
    }
    (args.output_dir / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
