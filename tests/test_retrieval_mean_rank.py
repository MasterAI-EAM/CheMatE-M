import argparse
import json
from pathlib import Path

import pytest

from evaluation.post_processing.retrieval_mean_rank import (
    PROFILES, bidirectional_mrr, collect_scores, exclude_models,
)


def test_bidirectional_mrr_uses_equal_direction_weight():
    metrics = {"full_pool": {"left_to_right": {"mrr@10": 0.2},
                              "right_to_left": {"mrr@10": 0.6}}}
    assert bidirectional_mrr(metrics, "full_pool") == pytest.approx(0.4)


def test_bidirectional_mrr_fails_on_wrong_direction_count():
    metrics = {"full_pool": {"left_to_right": {"mrr@10": 0.2}}}
    with pytest.raises(ValueError, match="exactly two"):
        bidirectional_mrr(metrics, "full_pool")


def test_primary_profile_uses_matbind_trained_not_textedge_transfer():
    assert "matbind_trained" in PROFILES["primary7"]
    assert "matbind_disjoint" not in PROFILES["primary7"]
    assert "matbind_full" not in PROFILES["primary7"]
    assert {"matbind_disjoint", "matbind_full"}.issubset(PROFILES["sensitivity9"])


def test_zmatrix_is_excluded_from_all_profiles():
    assert all("mattext_zmatrix" not in endpoints for endpoints in PROFILES.values())


def test_mean_rank_model_exclusion_preserves_registry_order():
    models = ["base", "poly-e1", "poly-e2", "both-e1", "pfcl"]
    assert exclude_models(models, ("poly-e1", "both-e1")) == ["base", "poly-e2", "pfcl"]


def test_mean_rank_model_exclusion_rejects_unknown_names():
    with pytest.raises(ValueError, match="absent from registry"):
        exclude_models(["a", "b", "c"], ("missing",))


def _write_metrics(path: Path, condition: str, value: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({condition: {
        "left_to_right": {"mrr@10": value},
        "right_to_left": {"mrr@10": value},
    }}))


def test_collect_scores_can_read_full_clac_from_a_separate_root(tmp_path, monkeypatch):
    material = tmp_path / "material"
    full_clac = tmp_path / "full_clac"
    model = "model-a"
    for task, condition in (
        ("clac_jarvis", "paper_candidate_pool"),
        ("mattext_slices", "full_pool"),
        ("mattext_cif_p1", "full_pool"),
        ("mattext_local_env", "full_pool"),
    ):
        _write_metrics(material / task / model / "test_metrics.json", condition, 0.2)
    _write_metrics(
        full_clac / "clac_mp_full" / model / "test_metrics.json",
        "paper_candidate_pool",
        0.9,
    )
    monkeypatch.setattr(
        "evaluation.post_processing.retrieval_mean_rank.collect_probe",
        lambda _path, _dataset, models: {name: 0.5 for name in models},
    )
    args = argparse.Namespace(
        textedge_seed_scores=tmp_path / "textedge.csv",
        matbind_seed_scores=tmp_path / "matbind.csv",
        material_root=material,
        clac_mp_root=full_clac,
        clac_mp_task="clac_mp_full",
    )
    frame = collect_scores(args, [model])
    value = frame.loc[frame["endpoint"] == "clac_mp", "mrr@10"].item()
    assert value == pytest.approx(0.9)
