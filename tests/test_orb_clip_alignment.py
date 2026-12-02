import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from orb_clip_alignment.core import (
    freeze_teacher,
    global_clip_labels,
    l2_normalize,
    masked_mean_pool,
    mean_pool_node_features,
    strict_structure_join,
    symmetric_clip_loss,
    unique_structure_batches,
)


def test_orb_teacher_is_frozen_and_inference_has_no_gradient():
    teacher = freeze_teacher(torch.nn.Linear(3, 2))
    assert not teacher.training
    assert all(not parameter.requires_grad for parameter in teacher.parameters())
    with torch.inference_mode():
        output = teacher(torch.ones(1, 3))
    assert output.grad_fn is None


def test_orb_mean_pooling_and_shape_validation():
    nodes = torch.tensor([[1.0, 2.0], [3.0, 6.0]])
    assert torch.equal(mean_pool_node_features(nodes, 2), torch.tensor([2.0, 4.0]))
    with pytest.raises(ValueError, match="n_atoms"):
        mean_pool_node_features(nodes, 3)


def test_masked_mean_includes_all_valid_tokens_and_l2_norm():
    hidden = torch.tensor([[[1.0, 0.0], [3.0, 2.0], [99.0, 99.0]]])
    pooled = masked_mean_pool(hidden, torch.tensor([[1, 1, 0]]))
    assert torch.equal(pooled, torch.tensor([[2.0, 1.0]]))
    assert torch.allclose(l2_normalize(pooled).norm(dim=1), torch.ones(1))


def test_symmetric_clip_matches_direct_reference():
    student = torch.tensor([[1.0, 0.0], [0.5, 0.5]], requires_grad=True)
    teacher = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    loss, _ = symmetric_clip_loss(student, teacher, temperature=0.2)
    s, t = F.normalize(student, dim=1), F.normalize(teacher, dim=1)
    logits = s @ t.T / 0.2
    labels = torch.arange(2)
    reference = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    assert torch.allclose(loss, reference)
    loss.backward()
    assert torch.isfinite(student.grad).all()


def test_ddp_global_labels_include_rank_offset():
    assert torch.equal(global_clip_labels(3, "cpu", rank=2), torch.tensor([6, 7, 8]))


def test_structure_hash_join_fails_closed():
    strict_structure_join(
        {"record_id": "a", "structure_hash": "sha"},
        {"record_id": "a", "structure_hash": "sha"},
    )
    with pytest.raises(ValueError, match="structure_hash"):
        strict_structure_join(
            {"record_id": "a", "structure_hash": "sha"},
            {"record_id": "a", "structure_hash": "different"},
        )


def test_duplicate_structures_never_share_a_clip_batch():
    hashes = ["same", "same", "b", "c", "d", "e"]
    batches, remainder = unique_structure_batches(range(6), hashes, batch_size=3)
    assert batches
    for batch in batches:
        keys = [hashes[index] for index in batch]
        assert len(keys) == len(set(keys))
    assert sorted([index for batch in batches for index in batch] + remainder) == list(range(6))
