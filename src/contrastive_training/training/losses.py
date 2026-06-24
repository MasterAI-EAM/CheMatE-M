# Contrastive losses: NT-Xent and MNRL (sentence_transformers style) plus a Matryoshka wrapper, all DDP-aware.
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from typing import List, Optional


# Gather embeddings across DDP ranks. If not in DDP, returns the input as is.
def all_gather_embeddings(emb: torch.Tensor):
    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
        return emb
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    gathered = [torch.zeros_like(emb) for _ in range(world_size)]
    dist.all_gather(gathered, emb)
    gathered[rank] = emb # keep grad on local slice (all_gather detaches the rest)
    return torch.cat(gathered, dim=0)


class NTXentLoss(nn.Module):
    """In-batch negatives InfoNCE, all-gathered across ranks for a large effective batch"""
    def __init__(self, temperature: float = 0.07, use_all_gather: bool = True):
        super().__init__()
        self.temperature = temperature
        self.use_all_gather = use_all_gather

    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: Optional[torch.Tensor] = None,
        ):
        if self.use_all_gather:
            anchor_all = all_gather_embeddings(anchor)
            positive_all = all_gather_embeddings(positive)
        else:
            anchor_all = anchor
            positive_all = positive

        sim = torch.mm(anchor_all, positive_all.T) / self.temperature
        if negative is not None:
            negative_scores = torch.sum(anchor_all * negative, dim=1, keepdim=True) / self.temperature
            sim = torch.cat([sim, negative_scores], dim=1)
        labels = torch.arange(sim.size(0), device=sim.device) # positives sit on the diagonal
        return F.cross_entropy(sim, labels)


class MultipleNegativesRankingLoss(nn.Module):
    """Cosine-similarity in-batch negatives with cross-entropy, matching the
    sentence_transformers MNRL. All-gathers positives across ranks."""
    def __init__(self, scale: float = 20.0, use_all_gather: bool = True):
        super().__init__()
        self.scale = scale
        self.use_all_gather = use_all_gather

    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: Optional[torch.Tensor] = None,
        ):
        if self.use_all_gather:
            positive_all = all_gather_embeddings(positive)
        else:
            positive_all = positive

        scores = torch.mm(anchor, positive_all.T) * self.scale # only positives gathered, unlike NTXent
        if negative is not None:
            negative_scores = torch.sum(anchor * negative, dim=1, keepdim=True) * self.scale
            scores = torch.cat([scores, negative_scores], dim=1)

        if self.use_all_gather and dist.is_initialized():
            # this rank's positives live in its own slice of the gathered matrix, so offset the labels
            rank = dist.get_rank()
            batch_size = anchor.size(0)
            labels = torch.arange(rank * batch_size, (rank + 1) * batch_size, device=anchor.device)
        else:
            labels = torch.arange(scores.size(0), device=anchor.device)

        return F.cross_entropy(scores, labels)


class MatryoshkaLoss(nn.Module):
    """Wraps any contrastive loss to apply it at several embedding dims at once.
    Inspired by Matryoshka Representation Learning (MRL)."""
    def __init__(
        self,
        base_loss: nn.Module,
        matryoshka_dims: List[int],
        weights: Optional[List[float]] = None,
        ):
        super().__init__()
        self.base_loss = base_loss
        self.matryoshka_dims = sorted(matryoshka_dims)
        if weights is None:
            weights = [1.0] * len(matryoshka_dims)
        assert len(weights) == len(matryoshka_dims), "[MatryoshkaLoss.__init__] need exactly one weight per matryoshka dim"
        self.weights = weights

    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: Optional[torch.Tensor] = None,
        ):
        total_loss = torch.tensor(0.0, device=anchor.device)
        for dim, w in zip(self.matryoshka_dims, self.weights):
            # truncate to the first `dim` features and renormalise, then apply the base loss
            a = F.normalize(anchor[:, :dim], dim=-1)
            p = F.normalize(positive[:, :dim], dim=-1)
            n = F.normalize(negative[:, :dim], dim=-1) if negative is not None else None
            total_loss = total_loss + w * self.base_loss(a, p, n)
        return total_loss / sum(self.weights)
