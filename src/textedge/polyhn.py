"""Training helpers for explicit TextEdge polymorph hard negatives."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .long_sequence import EarlierBatchCollator


KINDS_BY_MODE = {
    "polymorph": {"same_formula_polymorph"},
    "counterfactual": {"spacegroup_counterfactual"},
    "both": {"same_formula_polymorph", "spacegroup_counterfactual"},
}


def select_hard_negatives(row: dict, mode: str) -> list[dict]:
    allowed = KINDS_BY_MODE[mode]
    selected = [item for item in row.get("hard_negatives", []) if item.get("kind") in allowed]
    by_kind = {}
    for item in selected:
        by_kind.setdefault(item["kind"], item)
    return [by_kind[kind] for kind in sorted(by_kind)]


class PolyHNCollator(EarlierBatchCollator):
    def __init__(self, tokenizer, max_length: int, mode: str):
        super().__init__(tokenizer, max_length)
        if mode not in KINDS_BY_MODE:
            raise ValueError(f"unsupported PolyHN mode: {mode}")
        self.mode = mode

    def __call__(self, batch):
        output = super().__call__(batch)
        texts, owners, kinds, active = [], [], [], []
        for owner, row in enumerate(batch):
            for item in select_hard_negatives(row, self.mode):
                texts.append(item["text"])
                owners.append(owner)
                kinds.append(item["kind"])
                active.append(True)
        # Keep the DDP graph identical on ranks whose local batch happens to
        # contain no eligible anchor. The dummy participates in the shared
        # encoder forward but receives exactly zero ranking weight.
        if not texts:
            texts = [str(batch[0]["description"])]
            owners = [0]
            kinds = ["inactive_ddp_dummy"]
            active = [False]
        negative = self._side(texts)
        output.update({
            "negative_input_ids": negative[0],
            "negative_attention_mask": negative[1],
            "negative_window_owners": negative[2],
            "negative_num_samples": negative[3],
            "negative_anchor_owners": torch.tensor(owners, dtype=torch.long),
            "negative_active": torch.tensor(active, dtype=torch.bool),
            "negative_kinds": kinds,
        })
        return output


def hard_negative_margin_loss(anchor: torch.Tensor, positive: torch.Tensor,
                              negative: torch.Tensor, owners: torch.Tensor,
                              temperature: float = 0.07, margin: float = 0.1,
                              active: torch.Tensor | None = None) -> torch.Tensor:
    if negative.numel() == 0:
        return anchor.sum() * 0
    if owners.ndim != 1 or len(owners) != len(negative):
        raise ValueError("one anchor owner is required per explicit negative")
    if active is None:
        active = torch.ones(len(negative), dtype=torch.bool, device=negative.device)
    if active.ndim != 1 or len(active) != len(negative):
        raise ValueError("one activity flag is required per explicit negative")
    if not bool(active.any()):
        return negative.sum() * 0
    anchor = F.normalize(anchor.float(), dim=-1)
    positive = F.normalize(positive.float(), dim=-1)
    negative = F.normalize(negative.float(), dim=-1)
    owned_anchor = anchor[owners]
    positive_score = (owned_anchor * positive[owners]).sum(-1) / temperature
    negative_score = (owned_anchor * negative).sum(-1) / temperature
    losses = F.softplus(negative_score - positive_score + margin / temperature)
    return losses[active].mean()
