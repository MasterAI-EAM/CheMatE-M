"""Adapters for retrieval, grouped NER, and MatSci-NLP Table-2 predictions."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .core import (
    PairedResult,
    exact_mcnemar,
    grouped_f1_test,
    holm_adjust,
    paired_bootstrap_mean,
    paired_mean_test,
)


def read_jsonl(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _validate_retrieval_aggregate(model_dir, rows, split="test"):
    """Require exported query contributions to reconstruct the saved metrics."""
    aggregate = json.loads((Path(model_dir) / f"{split}_metrics.json").read_text())
    condition_paths = {
        "standard": aggregate,
        "formula_masked": aggregate.get("formula_masked", {}),
        "same_composition_hard_negatives": aggregate.get("same_composition_hard_negatives", {}),
    }
    # New head-free benchmark suites serialize every condition at the top
    # level, while the historical TextEdge file stores the standard directions
    # directly at the top level. Accept both layouts without weakening metric
    # reconstruction.
    for condition, value in aggregate.items():
        if isinstance(value, dict) and any(
            isinstance(direction, dict) and "mrr@10" in direction
            for direction in value.values()
        ):
            condition_paths[condition] = value
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["condition"], row["direction"])].append(row)
    metric_fields = {
        "recall@1": "hit@1", "recall@5": "hit@5", "recall@10": "hit@10",
        "mrr@10": "reciprocal_rank@10", "ndcg@10": "ndcg@10",
    }
    for (condition, direction), values in grouped.items():
        saved = condition_paths[condition][direction]
        for aggregate_name, detail_name in metric_fields.items():
            reconstructed = float(np.mean([row[detail_name] for row in values]))
            if not np.isclose(reconstructed, saved[aggregate_name], atol=1e-12, rtol=1e-10):
                raise ValueError(
                    f"query export does not reconstruct {condition}/{direction}/{aggregate_name}: "
                    f"{reconstructed} != {saved[aggregate_name]}"
                )


def _result_row(benchmark, protocol, task, condition, comparison, metric, direction, result,
                test="paired_randomization"):
    return {
        "benchmark": benchmark, "protocol": protocol, "task": task,
        "condition": condition, "comparison": comparison, "metric": metric,
        "direction": direction, "effect_a_minus_b": result.effect,
        "ci95_low": result.ci95_low, "ci95_high": result.ci95_high,
        "p_value": result.p_value, "n_blocks": result.n_blocks, "test": test,
    }


def analyze_retrieval(experiment, bootstrap_resamples, permutation_resamples, seed):
    models = experiment["models"]
    loaded = {model: read_jsonl(Path(path) / experiment.get("query_file", "test_query_metrics.jsonl"))
              for model, path in models.items()}
    for model, rows in loaded.items():
        _validate_retrieval_aggregate(models[model], rows)
    indexed = {}
    block_field = experiment.get("block_field", "material_id")
    for model, rows in loaded.items():
        index = {}
        for row in rows:
            if block_field not in row:
                raise ValueError(f"retrieval row for {model} is missing block field {block_field!r}")
            key = (str(row[block_field]), row["direction"], row["condition"])
            if key in index:
                raise ValueError(f"duplicate retrieval query key for {model}: {key}")
            index[key] = row
        indexed[model] = index
    output = []
    for comparison_index, (model_a, model_b) in enumerate(experiment["comparisons"]):
        keys_a, keys_b = set(indexed[model_a]), set(indexed[model_b])
        if keys_a != keys_b:
            raise ValueError(f"retrieval candidate/query mismatch: {model_a} vs {model_b}")
        for key in keys_a:
            left_row, right_row = indexed[model_a][key], indexed[model_b][key]
            for identity_field in experiment.get("identity_fields", []):
                if left_row.get(identity_field) != right_row.get(identity_field):
                    raise ValueError(
                        f"retrieval identity mismatch for {identity_field}/{key}: "
                        f"{model_a} vs {model_b}"
                    )
        by_condition = defaultdict(list)
        for key in sorted(keys_a):
            by_condition[key[2]].append(key)
        for condition, keys in by_condition.items():
            materials = sorted({key[0] for key in keys})
            directions = sorted({key[1] for key in keys})
            expected = {(material, direction, condition) for material in materials for direction in directions}
            if set(keys) != expected:
                raise ValueError(f"incomplete bidirectional retrieval grid for {condition}")
            for metric in ("reciprocal_rank@10", "ndcg@10", "hit@1", "hit@5", "hit@10"):
                values_a, values_b = [], []
                for material in materials:
                    values_a.append(np.mean([indexed[model_a][(material, direction, condition)][metric] for direction in directions]))
                    values_b.append(np.mean([indexed[model_b][(material, direction, condition)][metric] for direction in directions]))
                metric_name = {"reciprocal_rank@10": "mrr@10", "hit@1": "recall@1",
                               "hit@5": "recall@5", "hit@10": "recall@10"}.get(metric, metric)
                differences = np.asarray(values_a) - np.asarray(values_b)
                if metric.startswith("hit@"):
                    low, high = paired_bootstrap_mean(
                        differences, bootstrap_resamples, seed + comparison_index,
                    )
                    result = PairedResult(
                        float(differences.mean()), low, high, None, len(differences),
                    )
                    test_name = "paired_percentile_bootstrap"
                else:
                    result = paired_mean_test(
                        values_a, values_b, bootstrap_resamples,
                        permutation_resamples, seed + comparison_index,
                    )
                    test_name = "paired_randomization"
                output.append(_result_row(
                    experiment["benchmark"], experiment["protocol"],
                    experiment.get("task", "retrieval"), condition,
                    f"{model_a} vs {model_b}", metric_name,
                    experiment.get(
                        "summary_direction",
                        directions[0] if len(directions) == 1 else "bidirectional_mean",
                    ), result,
                    test_name,
                ))
                if metric.startswith("hit@"):
                    for direction in directions:
                        left = [indexed[model_a][(material, direction, condition)][metric] for material in materials]
                        right = [indexed[model_b][(material, direction, condition)][metric] for material in materials]
                        p_value, a_wrong_b_right, a_right_b_wrong = exact_mcnemar(left, right)
                        output.append({
                            "benchmark": experiment["benchmark"], "protocol": experiment["protocol"],
                            "task": experiment.get("task", "retrieval"), "condition": condition,
                            "comparison": f"{model_a} vs {model_b}", "metric": metric_name,
                            "direction": direction, "effect_a_minus_b": float(np.mean(left) - np.mean(right)),
                            "ci95_low": None, "ci95_high": None, "p_value": p_value,
                            "n_blocks": len(materials), "test": "exact_mcnemar",
                            "a_wrong_b_right": a_wrong_b_right,
                            "a_right_b_wrong": a_right_b_wrong,
                        })
    return output


def _load_ner_model(path):
    root = Path(path)
    files = sorted(root.glob("fold_*/oof_predictions.jsonl"))
    if not files:
        files = sorted(root.glob("fold_*/test_predictions.jsonl"))
    if len(files) != 5:
        raise ValueError(f"expected five NER fold prediction files under {root}, got {len(files)}")
    rows = [row for file in files for row in read_jsonl(file)]
    index = {}
    for row in rows:
        key = str(row["sample_id"])
        if key in index:
            raise ValueError(f"duplicate NER OOF sample: {key}")
        index[key] = row
    return index


def analyze_ner(experiment, bootstrap_resamples, permutation_resamples, seed):
    models = {name: _load_ner_model(path) for name, path in experiment["models"].items()}
    output = []
    for comparison_index, (model_a, model_b) in enumerate(experiment["comparisons"]):
        left, right = models[model_a], models[model_b]
        if set(left) != set(right):
            raise ValueError(f"NER OOF sample mismatch: {model_a} vs {model_b}")
        keys = sorted(left)
        truth_a, truth_b = [str(left[key]["label"]) for key in keys], [str(right[key]["label"]) for key in keys]
        if truth_a != truth_b:
            raise ValueError(f"NER truths mismatch: {model_a} vs {model_b}")
        groups = [f"{left[key]['source']}:{left[key]['source_document_id']}" for key in keys]
        labels = sorted(set(truth_a) | {str(left[key]["prediction"]) for key in keys} |
                        {str(right[key]["prediction"]) for key in keys})
        entity_labels = [label for label in labels if label != experiment.get("none_label", "O")]
        for metric, average, scoring_labels in (
            ("entity_macro_f1", "macro", entity_labels),
            ("entity_micro_f1", "micro", entity_labels),
            ("overall_macro_f1", "macro", labels),
            ("overall_micro_f1", "micro", labels),
        ):
            result = grouped_f1_test(
                truth_a, [left[key]["prediction"] for key in keys],
                [right[key]["prediction"] for key in keys], groups, labels,
                average=average, scoring_labels=scoring_labels,
                bootstrap_resamples=bootstrap_resamples,
                permutation_resamples=permutation_resamples,
                seed=seed + comparison_index,
            )
            output.append(_result_row(
                "matsci_nlp", "grouped_oof_ner", "named_entity_recognition", "standard",
                f"{model_a} vs {model_b}", metric, "document_blocked", result,
                "document_blocked_approximate_randomization",
            ))
    return output


def _canonical_table2_truth(official_repository):
    """Load gold answers from the pinned source, never a tokenizer decode."""
    from matsci_nlp.table2_data import load_official_table2_dataframe, normalized_answer
    frame, _ = load_official_table2_dataframe(official_repository)
    canonical = {}
    answers = defaultdict(set)
    for row in frame.itertuples(index=False):
        row_id, task = str(row.row_id), int(row.qtypes)
        truth = str(row.answers)
        canonical[row_id] = (task, truth)
        normalized = normalized_answer(truth)
        if task == 3:
            for item in normalized.split(","):
                if ":" in item:
                    answers[task].add(normalized_answer(item.split(":", 1)[1]))
        else:
            answers[task].add(normalized)
    return canonical, {task: sorted(values) for task, values in answers.items()}


def _decode_table2(rows, task, answer_set, canonical_truth):
    from matsci_nlp.table2_data import normalized_answer
    from matsci_nlp.table2_metrics import nearest_answer
    truth_labels, prediction_labels, groups = [], [], []
    for row in rows:
        row_id = str(row["row_id"])
        if row_id not in canonical_truth or canonical_truth[row_id][0] != task:
            raise ValueError(f"prediction row is absent or task-mismatched in canonical source: {row_id}")
        truth = normalized_answer(canonical_truth[row_id][1])
        prediction = normalized_answer(row["prediction_text"])
        if task == 3:
            true_items = truth.split(",") if truth else []
            predicted_items = prediction.split(",") if prediction else []
            predicted_items = predicted_items[:len(true_items)] + [":"] * max(0, len(true_items) - len(predicted_items))
            for true_item, predicted_item in zip(true_items, predicted_items):
                if ":" not in true_item:
                    continue
                true_role = normalized_answer(true_item.split(":", 1)[1])
                predicted_role = normalized_answer(predicted_item.split(":", 1)[1]) if ":" in predicted_item else ""
                truth_labels.append(true_role)
                prediction_labels.append(nearest_answer(predicted_role, answer_set))
                groups.append(str(row["row_id"]))
        else:
            truth_labels.append(truth)
            prediction_labels.append(nearest_answer(prediction, answer_set))
            groups.append(str(row["row_id"]))
    return truth_labels, prediction_labels, groups


def align_table2_rows(rows_a, rows_b, split_seed, task, model_a="A", model_b="B"):
    """Join prediction rows by stable ID; serialized batch order is irrelevant."""
    index_a = {str(row["row_id"]): row for row in rows_a}
    index_b = {str(row["row_id"]): row for row in rows_b}
    if len(index_a) != len(rows_a) or len(index_b) != len(rows_b):
        raise ValueError(f"duplicate Table-2 row ID seed={split_seed} task={task}")
    if set(index_a) != set(index_b):
        raise ValueError(f"Table-2 row mismatch seed={split_seed} task={task}: {model_a} vs {model_b}")
    row_ids = sorted(index_a)
    aligned_a = [index_a[row_id] for row_id in row_ids]
    aligned_b = [index_b[row_id] for row_id in row_ids]
    return aligned_a, aligned_b


def analyze_table2(experiment, bootstrap_resamples, permutation_resamples, seed_value,
                   selected_seed=None, selected_task=None):
    from matsci_nlp.table2_data import TASK_NAMES
    seeds = [selected_seed] if selected_seed is not None else experiment["seeds"]
    tasks = [selected_task] if selected_task is not None else sorted(TASK_NAMES)
    if "official_repository" not in experiment:
        raise ValueError("Table-2 significance requires a pinned official_repository")
    canonical_truth, resources = _canonical_table2_truth(experiment["official_repository"])
    loaded = {}
    for model, root in experiment["models"].items():
        loaded[model] = {}
        for split_seed in seeds:
            rows = read_jsonl(Path(root) / f"seed_{split_seed}" / "test_predictions.jsonl")
            loaded[model][split_seed] = {int(task): [row for row in rows if int(row["task"]) == int(task)] for task in tasks}
    output = []
    for split_seed in seeds:
        for task in tasks:
            for comparison_index, (model_a, model_b) in enumerate(experiment["comparisons"]):
                rows_a, rows_b = loaded[model_a][split_seed][task], loaded[model_b][split_seed][task]
                rows_a, rows_b = align_table2_rows(
                    rows_a, rows_b, split_seed, task, model_a, model_b,
                )
                truth_a, prediction_a, groups_a = _decode_table2(
                    rows_a, task, resources[task], canonical_truth,
                )
                truth_b, prediction_b, groups_b = _decode_table2(
                    rows_b, task, resources[task], canonical_truth,
                )
                if truth_a != truth_b or groups_a != groups_b:
                    raise ValueError("decoded Table-2 labels/groups do not align")
                labels = resources[task]
                for metric, average in (("micro_f1", "micro"), ("macro_f1", "macro")):
                    result = grouped_f1_test(
                        truth_a, prediction_a, prediction_b, groups_a, labels, average=average,
                        bootstrap_resamples=bootstrap_resamples,
                        permutation_resamples=permutation_resamples,
                        seed=seed_value + split_seed * 100 + task * 10 + comparison_index,
                    )
                    row = _result_row(
                        "matsci_nlp", "table2_task_schema", TASK_NAMES[task], "standard",
                        f"{model_a} vs {model_b}", metric, "row_blocked", result,
                        "row_blocked_approximate_randomization",
                    )
                    row.update({"seed": split_seed, "task_id": task})
                    output.append(row)
    return output


def apply_holm_families(rows):
    families = defaultdict(list)
    for index, row in enumerate(rows):
        if row.get("p_value") is None:
            row["holm_p_value"] = None
            row["holm_family"] = None
            continue
        family = (row["benchmark"], row["protocol"], row["condition"],
                  row["metric"], row["direction"], row.get("seed"))
        families[family].append(index)
    for family, indices in families.items():
        adjusted = holm_adjust([rows[index]["p_value"] for index in indices])
        for index, value in zip(indices, adjusted):
            rows[index]["holm_p_value"] = float(value)
            rows[index]["holm_family"] = "|".join(map(str, family))
    return rows


def write_results(rows, output_dir, status="SIGNIFICANCE_ANALYSIS_COMPLETE"):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = apply_holm_families(rows)
    (output / "pairwise_results.json").write_text(json.dumps({"status": status, "rows": rows}, indent=2) + "\n")
    fields = sorted({key for row in rows for key in row})
    with (output / "pairwise_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    lines = ["# Paired significance analysis", "", f"Status: `{status}`", "",
             "Two-sided tests; 95% paired percentile-bootstrap intervals; Holm-adjusted p-values.", "",
             "| Benchmark | Protocol | Task | Comparison | Metric | Effect A-B | 95% CI | Holm p |", "| --- | --- | --- | --- | --- | ---: | ---: | ---: |"]
    for row in rows:
        if row["test"] == "exact_mcnemar":
            continue
        ci = f"[{row['ci95_low']:.6f}, {row['ci95_high']:.6f}]"
        holm = "—" if row["holm_p_value"] is None else f"{row['holm_p_value']:.6g}"
        lines.append(f"| {row['benchmark']} | {row['protocol']} | {row['task']} | {row['comparison']} | {row['metric']} | {row['effect_a_minus_b']:.6f} | {ci} | {holm} |")
    (output / "pairwise_results.md").write_text("\n".join(lines) + "\n")
    return rows
