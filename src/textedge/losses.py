from __future__ import annotations
import torch
import torch.distributed as dist
import torch.nn.functional as F


def differentiable_all_gather(tensor: torch.Tensor) -> torch.Tensor:
    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
        return tensor
    from torch.distributed.nn.functional import all_gather
    return torch.cat(tuple(all_gather(tensor)), dim=0)


def symmetric_clip_loss(left: torch.Tensor, right: torch.Tensor, temperature: float = .07, gather: bool = True):
    """Symmetric CLIP cross entropy; both global matrices retain gradients."""
    if temperature <= 0: raise ValueError("temperature must be positive")
    # Keep reciprocal norms and the complete similarity matrix in float32.
    # The encoders already normalize, but the second normalization makes this
    # primitive safe for independently supplied embeddings as well.
    left = F.normalize(left.float(), dim=-1)
    right = F.normalize(right.float(), dim=-1)
    if gather: left, right = differentiable_all_gather(left), differentiable_all_gather(right)
    logits = left @ right.T / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)
    return .5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
