import json

import numpy as np
import pytest

from evaluation.significance.core import (exact_mcnemar, grouped_f1_test, holm_adjust,
                                           paired_bootstrap_mean, paired_randomization_mean)
from evaluation.significance.analysis import (_validate_retrieval_aggregate, align_table2_rows,
                                               analyze_retrieval)
from evaluation.significance.all_pairs import all_pairs
from textedge.retrieval import bidirectional_query_details


def test_exact_paired_randomization_known_case():
    assert paired_randomization_mean([1.0, 1.0, 1.0]) == pytest.approx(0.25)
    assert paired_randomization_mean([0.0, 0.0]) == 1.0


def test_all_model_pairs_are_complete_and_stably_ordered():
    assert all_pairs(["a", "b", "c", "d"]) == [
        ("a", "b"), ("a", "c"), ("a", "d"),
        ("b", "c"), ("b", "d"), ("c", "d"),
    ]


def test_bootstrap_is_deterministic_and_ordered():
    first = paired_bootstrap_mean([1, 2, 3, 4], 500, seed=7)
    second = paired_bootstrap_mean([1, 2, 3, 4], 500, seed=7)
    assert first == second
    assert first[0] <= 2.5 <= first[1]


def test_exact_mcnemar_and_holm():
    p_value, a_wrong_b_right, a_right_b_wrong = exact_mcnemar([1, 1, 1, 1], [0, 0, 0, 0])
    assert p_value == pytest.approx(0.125)
    assert (a_wrong_b_right, a_right_b_wrong) == (0, 4)
    assert holm_adjust([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])


def test_grouped_f1_keeps_blocks_and_detects_direction():
    truth = ["A", "B", "A", "B"]
    prediction_a = ["A", "B", "A", "B"]
    prediction_b = ["B", "A", "B", "A"]
    groups = ["doc1", "doc1", "doc2", "doc2"]
    result = grouped_f1_test(truth, prediction_a, prediction_b, groups, ["A", "B"],
                             bootstrap_resamples=200, permutation_resamples=200, seed=3)
    assert result.effect == pytest.approx(1.0)
    assert result.n_blocks == 2
    assert result.ci95_low == pytest.approx(1.0)


def test_retrieval_details_are_exactly_paired_by_material_and_direction():
    details = bidirectional_query_details(np.eye(2), np.eye(2), ["m1", "m2"])
    assert len(details) == 4
    assert {(row["material_id"], row["direction"]) for row in details} == {
        ("m1", "mat2seq_to_description"), ("m1", "description_to_mat2seq"),
        ("m2", "mat2seq_to_description"), ("m2", "description_to_mat2seq"),
    }
    assert all(row["reciprocal_rank@10"] == 1 for row in details)


def test_table2_predictions_are_joined_by_id_not_serialized_batch_order():
    left = [
        {"row_id": "2", "truth_text": "b", "prediction_text": "left-b"},
        {"row_id": "1", "truth_text": "a", "prediction_text": "left-a"},
    ]
    right = [
        {"row_id": "1", "truth_text": " a ", "prediction_text": "right-a"},
        {"row_id": "2", "truth_text": " b ", "prediction_text": "right-b"},
    ]
    aligned_left, aligned_right = align_table2_rows(left, right, 13, 0)
    assert [row["row_id"] for row in aligned_left] == ["1", "2"]
    assert [row["row_id"] for row in aligned_right] == ["1", "2"]


def test_retrieval_query_export_reconstructs_saved_aggregate(tmp_path):
    metrics = {
        "mat2seq_to_description": {
            "recall@1": .5, "recall@5": 1., "recall@10": 1.,
            "mrr@10": .75, "ndcg@10": .8,
        }
    }
    (tmp_path / "test_metrics.json").write_text(json.dumps(metrics))
    rows = [
        {"condition": "standard", "direction": "mat2seq_to_description",
         "hit@1": 1, "hit@5": 1, "hit@10": 1,
         "reciprocal_rank@10": 1., "ndcg@10": 1.},
        {"condition": "standard", "direction": "mat2seq_to_description",
         "hit@1": 0, "hit@5": 1, "hit@10": 1,
         "reciprocal_rank@10": .5, "ndcg@10": .6},
    ]
    _validate_retrieval_aggregate(tmp_path, rows)
    rows[0]["hit@1"] = 0
    with pytest.raises(ValueError, match="does not reconstruct"):
        _validate_retrieval_aggregate(tmp_path, rows)


def test_retrieval_query_export_accepts_condition_first_aggregate(tmp_path):
    metrics = {"full_pool": {"structure_to_text": {
        "recall@1": 1., "recall@5": 1., "recall@10": 1.,
        "mrr@10": 1., "ndcg@10": 1.,
    }}}
    (tmp_path / "test_metrics.json").write_text(json.dumps(metrics))
    rows = [{
        "condition": "full_pool", "direction": "structure_to_text",
        "hit@1": 1, "hit@5": 1, "hit@10": 1,
        "reciprocal_rank@10": 1., "ndcg@10": 1.,
    }]
    _validate_retrieval_aggregate(tmp_path, rows)


def test_single_direction_chemrxiv_queries_use_generic_block_field(tmp_path):
    model_paths = {}
    for model, ranks in {"a": [1, 2], "b": [2, 3]}.items():
        root = tmp_path / model
        root.mkdir()
        details = []
        for index, rank in enumerate(ranks):
            details.append({
                "query_id": f"q{index}", "relevant_doc_id": f"d{index}",
                "condition": "standard", "direction": "query_to_document",
                "rank": rank, "hit@1": int(rank <= 1), "hit@5": 1, "hit@10": 1,
                "reciprocal_rank@10": 1 / rank,
                "ndcg@10": 1 / np.log2(rank + 1),
            })
        with (root / "test_query_metrics.jsonl").open("w") as handle:
            for row in details:
                handle.write(json.dumps(row) + "\n")
        (root / "test_metrics.json").write_text(json.dumps({
            "query_to_document": {
                "recall@1": float(np.mean([row["hit@1"] for row in details])),
                "recall@5": 1., "recall@10": 1.,
                "mrr@10": float(np.mean([row["reciprocal_rank@10"] for row in details])),
                "ndcg@10": float(np.mean([row["ndcg@10"] for row in details])),
            }, "rows": 2,
        }))
        model_paths[model] = str(root)
    rows = analyze_retrieval({
        "benchmark": "chemrxiv", "protocol": "test", "block_field": "query_id",
        "identity_fields": ["relevant_doc_id"], "summary_direction": "query_mean",
        "models": model_paths, "comparisons": [["a", "b"]],
    }, bootstrap_resamples=20, permutation_resamples=20, seed=7)
    assert len(rows) == 8
    assert {row["direction"] for row in rows} == {"query_mean", "query_to_document"}
