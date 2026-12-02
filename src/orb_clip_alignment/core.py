"""Small, testable primitives shared by cache, training, and evaluation."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Sequence
from typing import Any

import torch
import torch.nn.functional as F


def stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def structure_payload(atoms: Any, decimals: int = 8) -> dict[str, Any]:
    """Return a deterministic ASE-atoms payload used by ORB and cache joins."""
    return {
        "atomic_numbers": [int(x) for x in atoms.numbers.tolist()],
        "positions_cartesian_angstrom": [
            [round(float(x), decimals) for x in row] for row in atoms.positions.tolist()
        ],
        "cell_angstrom": [
            [round(float(x), decimals) for x in row] for row in atoms.cell.array.tolist()
        ],
        "pbc": [bool(x) for x in atoms.pbc.tolist()],
    }


def structure_hash(atoms: Any, decimals: int = 8) -> str:
    return hashlib.sha256(stable_json(structure_payload(atoms, decimals)).encode()).hexdigest()


def mean_pool_node_features(node_features: torch.Tensor, n_atoms: int) -> torch.Tensor:
    if node_features.ndim != 2:
        raise ValueError(f"Expected [N_i,d_G] node_features, got {tuple(node_features.shape)}")
    if node_features.shape[0] != n_atoms or n_atoms < 1:
        raise ValueError(
            f"node_features first dimension {node_features.shape[0]} != n_atoms {n_atoms}"
        )
    pooled = node_features.float().mean(dim=0)
    if not torch.isfinite(pooled).all():
        raise ValueError("ORB mean-pooled representation contains non-finite values")
    return pooled


def freeze_teacher(model: torch.nn.Module) -> torch.nn.Module:
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def masked_mean_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean over all non-padding tokens, intentionally including BOS and EOS."""
    if hidden.ndim != 3 or attention_mask.ndim != 2:
        raise ValueError("hidden must be [B,L,D] and attention_mask must be [B,L]")
    if hidden.shape[:2] != attention_mask.shape:
        raise ValueError("hidden and attention_mask batch/sequence shapes differ")
    mask = attention_mask.to(dtype=hidden.dtype).unsqueeze(-1)
    denominator = mask.sum(dim=1).clamp_min(1.0)
    return (hidden * mask).sum(dim=1) / denominator


def l2_normalize(value: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return F.normalize(value.float(), p=2, dim=-1, eps=eps)


def differentiable_all_gather(value: torch.Tensor) -> torch.Tensor:
    """Gather equal local batches while retaining backward across DDP ranks."""
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return value
    from torch.distributed.nn.functional import all_gather

    return torch.cat(tuple(all_gather(value)), dim=0)


def global_clip_labels(
    local_batch: int, device: torch.device | str, rank: int | None = None
) -> torch.Tensor:
    if rank is None:
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    return torch.arange(local_batch, device=device, dtype=torch.long) + rank * local_batch


def strict_structure_join(record: dict[str, Any], cached: dict[str, Any]) -> None:
    """Fail closed when a record/cache join does not identify the same structure."""
    for field in ("record_id", "structure_hash"):
        if str(record.get(field)) != str(cached.get(field)):
            raise ValueError(
                f"{field} join mismatch: record={record.get(field)!r}, cache={cached.get(field)!r}"
            )


def symmetric_clip_loss(
    student_local: torch.Tensor,
    teacher_local: torch.Tensor,
    temperature: float = 0.2,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if student_local.shape != teacher_local.shape or student_local.ndim != 2:
        raise ValueError("student and teacher must have equal [local_batch,dim] shapes")
    student_global = differentiable_all_gather(l2_normalize(student_local))
    teacher_global = differentiable_all_gather(l2_normalize(teacher_local))
    labels = global_clip_labels(student_local.shape[0], student_local.device)
    text_logits = l2_normalize(student_local) @ teacher_global.T / temperature
    orb_logits = l2_normalize(teacher_local) @ student_global.T / temperature
    text_loss = F.cross_entropy(text_logits, labels)
    orb_loss = F.cross_entropy(orb_logits, labels)
    return 0.5 * (text_loss + orb_loss), {
        "text_to_orb": text_loss.detach(),
        "orb_to_text": orb_loss.detach(),
        "labels": labels.detach(),
    }


def retrieval_recall(student: torch.Tensor, teacher: torch.Tensor, ks: Sequence[int] = (1, 5)) -> dict[str, float]:
    if student.shape != teacher.shape:
        raise ValueError("retrieval inputs must have equal shapes")
    similarities = l2_normalize(student) @ l2_normalize(teacher).T
    target = torch.arange(similarities.shape[0], device=similarities.device)
    result: dict[str, float] = {}
    for k in ks:
        width = min(int(k), similarities.shape[1])
        hits = (similarities.topk(width, dim=1).indices == target[:, None]).any(dim=1)
        result[f"recall_at_{k}"] = float(hits.float().mean().item())
    return result


def effective_rank(embeddings: torch.Tensor) -> float:
    """Entropy effective rank of centered embeddings."""
    value = embeddings.float() - embeddings.float().mean(dim=0, keepdim=True)
    singular_values = torch.linalg.svdvals(value)
    weights = singular_values.square()
    if float(weights.sum()) == 0.0:
        return 0.0
    probabilities = weights / weights.sum()
    entropy = -(probabilities * probabilities.clamp_min(1e-30).log()).sum()
    return float(torch.exp(entropy).item())


def unique_structure_batches(
    indices: Iterable[int], structure_hashes: Sequence[str], batch_size: int
) -> tuple[list[list[int]], list[int]]:
    """Greedily build full batches with no repeated structure hash."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    pending = list(indices)
    batches: list[list[int]] = []
    while len(pending) >= batch_size:
        batch: list[int] = []
        used: set[str] = set()
        deferred: list[int] = []
        for index in pending:
            key = structure_hashes[index]
            if len(batch) < batch_size and key not in used:
                batch.append(index)
                used.add(key)
            else:
                deferred.append(index)
        if len(batch) < batch_size:
            pending = batch + deferred
            break
        batches.append(batch)
        pending = deferred
    return batches, pending
