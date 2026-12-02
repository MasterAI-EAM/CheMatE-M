from __future__ import annotations

import pandas as pd
import pytest

from evaluation.post_processing.seeded_tukey import (
    parse_seeds,
    retrieval_value,
    tukey_tables,
    validate_complete,
)


def test_seed_parser_rejects_duplicates():
    assert parse_seeds("13,21,42") == [13, 21, 42]
    with pytest.raises(ValueError):
        parse_seeds("13,13")


def test_retrieval_value_is_bidirectional_mean():
    data = {
        "mat2seq_to_description": {"mrr@10": 0.4},
        "description_to_mat2seq": {"mrr@10": 0.8},
    }
    assert retrieval_value(data, "mrr@10") == pytest.approx(0.6)


def test_retrieval_value_supports_single_direction_mteb_benchmark():
    data = {"query_to_document": {"mrr@10": 0.7}}
    assert retrieval_value(data, "mrr@10") == pytest.approx(0.7)


def test_tukey_compares_models_on_complete_seed_grid():
    rows = []
    models = ["base", "aligned", "retrieval"]
    seeds = list(range(10))
    offsets = {"base": 0.0, "aligned": 0.1, "retrieval": 0.2}
    for model in models:
        for seed in seeds:
            rows.append({
                "benchmark": "textedge", "dataset": "textedge",
                "condition": "standard", "metric": "mrr@10",
                "model": model, "seed": seed,
                "value": offsets[model] + seed * 0.001,
            })
    frame = pd.DataFrame(rows)
    validate_complete(frame, models, seeds)
    anova, tukey, best = tukey_tables(frame, models, alpha=0.05)
    assert len(anova) == 1
    assert len(tukey) == 3
    selected = best.loc[best["in_best_group"], "model"].tolist()
    assert selected == ["retrieval"]


def test_grid_validation_fails_on_missing_seed():
    frame = pd.DataFrame([
        {"benchmark": "x", "dataset": "x", "condition": "standard",
         "metric": "mrr@10", "model": "a", "seed": 1, "value": 0.1},
    ])
    with pytest.raises(ValueError, match="incomplete seeded grid"):
        validate_complete(frame, ["a", "b"], [1])
