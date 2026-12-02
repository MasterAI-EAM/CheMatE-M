"""Matbench R2 significance using CheMatE ranks and paired OOF predictions.

The suite-level Friedman/Nemenyi analysis and critical-difference presentation
are adapted from CheMatE's ``post_processing/cd_diagrams.py`` (main commit
71bb315cdc743616e48c0aa45071fb186bcce35c, audited 2026-08-12).  The task-level
tests use aligned out-of-fold predictions instead of treating five overlapping
CV training folds as independent observations.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import friedmanchisquare, studentized_range
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

from evaluation.significance.core import exact_mcnemar, holm_adjust


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--permutation-resamples", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20260812)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--models", help="optional comma-separated smoke subset")
    parser.add_argument("--tasks", help="optional comma-separated smoke subset")
    parser.add_argument("--skip-suite", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"empty prediction file: {path}")
    return rows


def resolve_task_dir(spec: dict, task: str, folds: list[int]) -> Path:
    candidates = []
    source_name = spec.get("source_name")
    for raw_root in spec["roots"]:
        candidate = Path(raw_root) / source_name / task
        if all((candidate / f"fold_{fold}" / "predictions.csv").is_file() for fold in folds):
            candidates.append(candidate)
    if len(candidates) != 1:
        raise ValueError(
            f"expected exactly one complete source for {source_name}/{task}; got {candidates}"
        )
    return candidates[0]


def load_task(spec: dict, task: str, task_type: str, folds: list[int]) -> pd.DataFrame:
    task_dir = resolve_task_dir(spec, task, folds)
    records = []
    for fold in folds:
        path = task_dir / f"fold_{fold}" / "predictions.csv"
        for row in _read_csv(path):
            record = {
                "fold": fold,
                "mbid": str(row["mbid"]),
                "truth": float(row["true"]),
                "source_file": str(path),
            }
            if task_type == "regression":
                record["prediction"] = float(row["prediction"])
            else:
                record["prediction"] = int(row["pred_label"])
                record["probability"] = float(row["prob_1"])
            records.append(record)
    frame = pd.DataFrame(records).sort_values(["fold", "mbid"]).reset_index(drop=True)
    if frame.duplicated(["fold", "mbid"]).any():
        raise ValueError(f"duplicate prediction keys under {task_dir}")
    return frame


def validate_alignment(task: str, frames: dict[str, pd.DataFrame]) -> None:
    reference_name = next(iter(frames))
    reference = frames[reference_name]
    keys = list(zip(reference["fold"], reference["mbid"]))
    truth = reference["truth"].to_numpy()
    for model, frame in frames.items():
        observed = list(zip(frame["fold"], frame["mbid"]))
        if observed != keys:
            raise ValueError(f"OOF key mismatch for {task}: {reference_name} vs {model}")
        if not np.allclose(frame["truth"].to_numpy(), truth, rtol=1e-6, atol=1e-7):
            raise ValueError(f"OOF truth mismatch for {task}: {reference_name} vs {model}")


def model_metrics(frame: pd.DataFrame, task_type: str) -> dict[str, float]:
    truth = frame["truth"].to_numpy()
    prediction = frame["prediction"].to_numpy()
    if task_type == "regression":
        return {
            "r2": float(r2_score(truth, prediction)),
            "mae": float(mean_absolute_error(truth, prediction)),
            "rmse": float(np.sqrt(mean_squared_error(truth, prediction))),
        }
    probability = frame["probability"].to_numpy()
    return {
        "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
        "f1_weighted": float(f1_score(truth, prediction, average="weighted")),
        "roc_auc": float(roc_auc_score(truth, probability)),
        "accuracy": float(np.mean(truth == prediction)),
    }


def gpu_mean_test(
    differences: np.ndarray,
    bootstrap_resamples: int,
    permutation_resamples: int,
    seed: int,
    device: str,
) -> tuple[float, float, float, float]:
    """Paired percentile bootstrap CI and two-sided sign randomization test."""
    values = np.asarray(differences, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("differences must be a finite non-empty vector")
    effect = float(values.mean())
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    tensor = torch.as_tensor(values, dtype=torch.float32, device=target)
    n = len(values)
    max_elements = 12_000_000 if target.type == "cuda" else 1_000_000
    generator = torch.Generator(device=target)
    generator.manual_seed(seed)

    boot = np.empty(bootstrap_resamples, dtype=np.float64)
    done = 0
    while done < bootstrap_resamples:
        size = min(max(1, max_elements // n), bootstrap_resamples - done)
        indices = torch.randint(0, n, (size, n), generator=generator, device=target)
        boot[done : done + size] = tensor[indices].mean(dim=1).cpu().numpy()
        done += size
    low, high = np.quantile(boot, [0.025, 0.975])

    observed = abs(effect)
    exceed = 0
    done = 0
    generator.manual_seed(seed + 1)
    while done < permutation_resamples:
        size = min(max(1, max_elements // n), permutation_resamples - done)
        signs = torch.randint(
            0, 2, (size, n), generator=generator, device=target, dtype=torch.int8
        ).to(torch.float32)
        randomized = ((signs.mul_(2).sub_(1)) @ tensor) / n
        exceed += int(torch.count_nonzero(torch.abs(randomized) >= observed - 1e-15).item())
        done += size
    p_value = float((exceed + 1) / (permutation_resamples + 1))
    return effect, float(low), float(high), p_value


def regression_r2_contributions(left: pd.DataFrame, right: pd.DataFrame) -> np.ndarray:
    truth = left["truth"].to_numpy(dtype=float)
    pred_a = left["prediction"].to_numpy(dtype=float)
    pred_b = right["prediction"].to_numpy(dtype=float)
    tss = float(np.square(truth - truth.mean()).sum())
    if tss <= 0:
        raise ValueError("R2 is undefined because target variance is zero")
    # The mean of these contributions equals R2(A) - R2(B) exactly.
    return len(truth) * (np.square(truth - pred_b) - np.square(truth - pred_a)) / tss


def balanced_accuracy_contributions(left: pd.DataFrame, right: pd.DataFrame) -> np.ndarray:
    truth = left["truth"].to_numpy(dtype=int)
    pred_a = left["prediction"].to_numpy(dtype=int)
    pred_b = right["prediction"].to_numpy(dtype=int)
    labels, counts = np.unique(truth, return_counts=True)
    weights = {label: len(truth) / (len(labels) * count) for label, count in zip(labels, counts)}
    return np.asarray([
        weights[label] * (int(a == label) - int(b == label))
        for label, a, b in zip(truth, pred_a, pred_b)
    ], dtype=float)


def apply_primary_holm(rows: list[dict]) -> None:
    regression = [i for i, row in enumerate(rows) if row["task_type"] == "regression"]
    if regression:
        adjusted = holm_adjust([rows[i]["p_value"] for i in regression])
        for index, value in zip(regression, adjusted):
            rows[index]["holm_p_all_regression_r2"] = float(value)
        by_comparison: dict[str, list[int]] = {}
        for index in regression:
            by_comparison.setdefault(rows[index]["comparison"], []).append(index)
        for indices in by_comparison.values():
            adjusted = holm_adjust([rows[i]["p_value"] for i in indices])
            for index, value in zip(indices, adjusted):
                rows[index]["holm_p_within_comparison"] = float(value)
    classification = [i for i, row in enumerate(rows) if row["task_type"] == "classification"]
    if classification:
        adjusted = holm_adjust([rows[i]["p_value"] for i in classification])
        for index, value in zip(classification, adjusted):
            rows[index]["holm_p_classification"] = float(value)


def nemenyi_matrix(pivot: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame, float]:
    ranks = pivot.rank(axis=1, ascending=False, method="average")
    mean_ranks = ranks.mean().sort_values()
    statistic, friedman_p = friedmanchisquare(*[pivot[column].to_numpy() for column in pivot])
    k, n = pivot.shape[1], pivot.shape[0]
    standard_error = math.sqrt(k * (k + 1) / (6.0 * n))
    matrix = pd.DataFrame(np.ones((k, k)), index=pivot.columns, columns=pivot.columns)
    for left, right in combinations(pivot.columns, 2):
        q_value = abs(mean_ranks[left] - mean_ranks[right]) / standard_error
        p_value = float(studentized_range.sf(q_value * math.sqrt(2.0), k, np.inf))
        matrix.loc[left, right] = matrix.loc[right, left] = p_value
    return mean_ranks, matrix, float(friedman_p)


def _maximal_cliques(nemenyi: pd.DataFrame, alpha: float = 0.05) -> list[set[str]]:
    """Maximal non-significant groups via deterministic Bron-Kerbosch.

    The previous powerset enumeration was acceptable for seven Matbench models
    but scales poorly for the 22-model retrieval matrix.
    """
    nodes = list(nemenyi.index)
    neighbours = {
        node: {
            other for other in nodes
            if other != node and float(nemenyi.loc[node, other]) > alpha
        }
        for node in nodes
    }
    cliques: list[set[str]] = []

    def visit(current: set[str], candidates: set[str], excluded: set[str]) -> None:
        if not candidates and not excluded:
            if len(current) >= 2:
                cliques.append(set(current))
            return
        pivot_pool = candidates | excluded
        pivot = max(
            pivot_pool,
            key=lambda node: (len(candidates & neighbours[node]), node),
            default=None,
        )
        extension = candidates - (neighbours[pivot] if pivot is not None else set())
        for node in sorted(extension):
            visit(
                current | {node},
                candidates & neighbours[node],
                excluded & neighbours[node],
            )
            candidates.remove(node)
            excluded.add(node)

    visit(set(), set(nodes), set())
    return sorted(cliques, key=lambda clique: (-len(clique), sorted(clique)))


def write_cd_plot(
    mean_ranks: pd.Series,
    nemenyi: pd.DataFrame,
    display: dict[str, str],
    output: Path,
    title: str = "Matbench regression: pooled-OOF R2 across eight tasks",
    filename_stem: str = "matbench_r2_critical_difference",
) -> None:
    """CheMatE-style rank bars with non-significant Nemenyi cliques."""
    models = list(mean_ranks.index)
    y_positions = np.arange(len(models))[::-1]
    y_by_model = dict(zip(models, y_positions))
    figure, axis = plt.subplots(figsize=(12, max(5.5, 0.65 * len(models))))
    colors = [plt.cm.plasma(value) for value in np.linspace(0.08, 0.72, len(models))]
    axis.barh(y_positions, mean_ranks.values - 1.0, left=1.0, color=colors, height=0.72)
    axis.set_yticks(y_positions)
    axis.set_yticklabels([display.get(model, model) for model in models], fontsize=11)
    axis.set_xlabel("Mean rank (lower is better)")
    axis.set_title(title)
    axis.grid(axis="x", linestyle=":", alpha=0.35)
    max_rank = float(mean_ranks.max())
    axis.set_xlim(0.65, max(2.0, max_rank * 1.08))
    for y, value in zip(y_positions, mean_ranks.values):
        axis.text(value + 0.03, y, f"{value:.2f}", va="center", fontsize=9)
    cliques = _maximal_cliques(nemenyi)
    for slot, clique in enumerate(cliques):
        ys = [y_by_model[model] for model in clique]
        x = 0.92 - slot * 0.055
        axis.plot([x, x], [min(ys), max(ys)], color="0.2", linewidth=1.2)
        for y in ys:
            axis.plot([x, 0.98], [y, y], color="0.2", linewidth=1.0)
    figure.tight_layout()
    figure.savefig(output / f"{filename_stem}.png", dpi=180, bbox_inches="tight")
    figure.savefig(output / f"{filename_stem}.pdf", bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text())
    selected_models = list(config["models"])
    selected_tasks = list(config["tasks"])
    if args.models:
        requested = [value for value in args.models.split(",") if value]
        selected_models = [model for model in selected_models if model in requested]
    if args.tasks:
        requested = [value for value in args.tasks.split(",") if value]
        selected_tasks = [task for task in selected_tasks if task in requested]
    if len(selected_models) < 2 or not selected_tasks:
        raise ValueError("analysis requires at least two models and one task")

    folds = [int(value) for value in config["folds"]]
    loaded: dict[str, dict[str, pd.DataFrame]] = {}
    score_rows, provenance = [], []
    for task in selected_tasks:
        task_type = config["tasks"][task]
        loaded[task] = {}
        for model in selected_models:
            frame = load_task(config["models"][model], task, task_type, folds)
            loaded[task][model] = frame
            metrics = model_metrics(frame, task_type)
            for metric, value in metrics.items():
                score_rows.append({
                    "task": task, "task_type": task_type, "model": model,
                    "metric": metric, "value": value, "n_examples": len(frame),
                })
            for path in sorted(set(frame["source_file"])):
                file_path = Path(path)
                provenance.append({
                    "task": task, "model": model, "path": path,
                    "size": file_path.stat().st_size, "sha256": sha256_file(file_path),
                })
        validate_alignment(task, loaded[task])

    comparisons = [tuple(pair) for pair in config["comparisons"]]
    comparisons = [pair for pair in comparisons if pair[0] in selected_models and pair[1] in selected_models]
    if not comparisons:
        comparisons = [(selected_models[0], selected_models[1])]
    paired_rows = []
    for task_index, task in enumerate(selected_tasks):
        task_type = config["tasks"][task]
        for comparison_index, (model_a, model_b) in enumerate(comparisons):
            left, right = loaded[task][model_a], loaded[task][model_b]
            if task_type == "regression":
                differences = regression_r2_contributions(left, right)
                primary_metric = "r2"
            else:
                differences = balanced_accuracy_contributions(left, right)
                primary_metric = "balanced_accuracy"
            effect, low, high, p_value = gpu_mean_test(
                differences, args.bootstrap_resamples, args.permutation_resamples,
                args.seed + task_index * 100 + comparison_index, args.device,
            )
            metrics_a = model_metrics(left, task_type)
            metrics_b = model_metrics(right, task_type)
            row = {
                "task": task, "task_type": task_type,
                "comparison": f"{model_a} vs {model_b}",
                "model_a": model_a, "model_b": model_b,
                "primary_metric": primary_metric,
                "effect_a_minus_b": effect,
                "ci95_low": low, "ci95_high": high, "p_value": p_value,
                "n_examples": len(left), "test": "paired_sign_randomization",
                "ci": "paired_percentile_bootstrap",
            }
            for metric in metrics_a:
                row[f"{metric}_a"] = metrics_a[metric]
                row[f"{metric}_b"] = metrics_b[metric]
                row[f"delta_{metric}"] = metrics_a[metric] - metrics_b[metric]
            if task_type == "classification":
                correct_a = (left["truth"].to_numpy() == left["prediction"].to_numpy()).astype(int)
                correct_b = (right["truth"].to_numpy() == right["prediction"].to_numpy()).astype(int)
                mcnemar_p, a_wrong_b_right, a_right_b_wrong = exact_mcnemar(correct_a, correct_b)
                row.update({
                    "mcnemar_accuracy_p": mcnemar_p,
                    "a_wrong_b_right": a_wrong_b_right,
                    "a_right_b_wrong": a_right_b_wrong,
                })
            paired_rows.append(row)
    apply_primary_holm(paired_rows)

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    scores = pd.DataFrame(score_rows)
    scores.to_csv(output / "oof_scores.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(output / "paired_primary_results.csv", index=False)
    pd.DataFrame(provenance).to_csv(output / "input_provenance.csv", index=False)

    suite_status = None
    regression_tasks = [task for task in selected_tasks if config["tasks"][task] == "regression"]
    if not args.skip_suite:
        if len(regression_tasks) != 8:
            raise ValueError("formal suite analysis requires all eight regression tasks")
        r2_scores = scores[(scores["task_type"] == "regression") & (scores["metric"] == "r2")]
        pivot = r2_scores.pivot(index="task", columns="model", values="value")
        if pivot.shape != (8, len(selected_models)) or pivot.isna().any().any():
            raise ValueError(f"incomplete suite matrix: shape={pivot.shape}")
        mean_ranks, nemenyi, friedman_p = nemenyi_matrix(pivot)
        pivot.to_csv(output / "matbench_r2_task_model_matrix.csv")
        mean_ranks.rename("mean_rank").to_csv(output / "matbench_r2_mean_ranks.csv")
        nemenyi.to_csv(output / "matbench_r2_nemenyi_pvalues.csv")
        display = {model: config["models"][model]["display_name"] for model in selected_models}
        write_cd_plot(mean_ranks, nemenyi, display, output)
        suite_status = {
            "friedman_p_value": friedman_p,
            "n_tasks": 8,
            "n_models": len(selected_models),
            "mean_ranks": {str(key): float(value) for key, value in mean_ranks.items()},
            "method": "CheMatE/Demsar Friedman omnibus plus Nemenyi post-hoc",
        }
        (output / "matbench_r2_friedman.json").write_text(json.dumps(suite_status, indent=2) + "\n")

    status = {
        "status": "MATBENCH_R2_SIGNIFICANCE_COMPLETE",
        "analysis_name": config["analysis_name"],
        "evaluation_protocol": config["evaluation_protocol"],
        "models": selected_models, "tasks": selected_tasks,
        "comparisons": [list(pair) for pair in comparisons],
        "bootstrap_resamples": args.bootstrap_resamples,
        "permutation_resamples": args.permutation_resamples,
        "seed": args.seed, "suite": suite_status,
        "chemate_reference_commit": "71bb315cdc743616e48c0aa45071fb186bcce35c",
    }
    (output / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
