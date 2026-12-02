"""Mask-only collator for mixed prose and Mat2Seq MLM.

Unlike Hugging Face's default 80/10/10 policy, every selected token is replaced
by ``[MASK]``.  Mat2Seq numeric values and categorical fields are selected as
whole character spans and then mapped to all overlapping ByteLevel BPE tokens.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import torch


FLOAT_RE = re.compile(r"(?<![\w.])[+-]?(?:\d+\.\d+|\d+\.|\.\d+)(?:[eE][+-]?\d+)?")
INT_FIELD_RE = re.compile(r"(?<!\w)\d+_int(?!\w)")
SG_RE = re.compile(r"(?m)(?<=^space_group_symbol\s)[^\s]+")
MAT2SEQ_MARKERS = ("lattice_parameters", "space_group_symbol")
GRAMMAR_RE = re.compile(
    r"(?<!\w)(?:formula|space_group_symbol|lattice_parameters|atoms|"
    r"a|b|c|alpha|beta|gamma)(?!\w)"
)


def semantic_spans(text: str) -> list[tuple[int, int, str]]:
    """Return non-overlapping Mat2Seq value spans."""
    candidates: list[tuple[int, int, str]] = []
    for regex, kind in ((FLOAT_RE, "float"), (INT_FIELD_RE, "integer"), (SG_RE, "space_group")):
        candidates.extend((m.start(), m.end(), kind) for m in regex.finditer(text))
    candidates.sort(key=lambda value: (value[0], -(value[1] - value[0])))
    selected = []
    for span in candidates:
        if not selected or span[0] >= selected[-1][1]:
            selected.append(span)
    return selected


def _stable_seed(seed: int, epoch: int, rank: int, text: str) -> int:
    payload = f"{seed}:{epoch}:{rank}:".encode() + text.encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


@dataclass
class Mat2SeqMaskOnlyCollator:
    tokenizer: object
    mlm_probability: float = 0.15
    max_length: int = 8192
    seed: int = 42
    rank: int = 0
    epoch: int = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _groups(self, text: str, offsets, special_mask) -> list[list[int]]:
        is_mat2seq = all(marker in text for marker in MAT2SEQ_MARKERS)
        semantic = semantic_spans(text) if is_mat2seq else []
        protected = [
            (match.start(), match.end()) for match in GRAMMAR_RE.finditer(text)
        ] if is_mat2seq else []
        claimed: set[int] = set()
        groups: list[list[int]] = []
        for start, end, _kind in semantic:
            group = [
                idx for idx, (left, right) in enumerate(offsets)
                if not special_mask[idx] and right > start and left < end
            ]
            if group:
                groups.append(group)
                claimed.update(group)
        for idx, (left, right) in enumerate(offsets):
            overlaps_grammar = any(right > start and left < end for start, end in protected)
            content = text[left:right]
            if (
                not special_mask[idx]
                and idx not in claimed
                and right > left
                and not overlaps_grammar
                and (not is_mat2seq or content.strip(" \t\r\n,:"))
            ):
                groups.append([idx])
        return groups

    def __call__(self, examples):
        texts = []
        for example in examples:
            if isinstance(example, str):
                texts.append(example.strip())
            elif isinstance(example, dict) and "_raw_text" in example:
                texts.append(str(example["_raw_text"]).strip())
            else:
                raise TypeError(
                    "mask-only collator requires a raw string or {'_raw_text': text}; "
                    f"received {type(example).__name__}"
                )
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
            return_tensors="pt",
        )
        offsets = encoded.pop("offset_mapping").tolist()
        special = encoded.pop("special_tokens_mask").tolist()
        labels = encoded["input_ids"].clone()
        masked = torch.zeros_like(labels, dtype=torch.bool)

        for row, text in enumerate(texts):
            groups = self._groups(text, offsets[row], special[row])
            eligible = sum(len(group) for group in groups)
            target = max(1, round(self.mlm_probability * eligible)) if eligible else 0
            generator = torch.Generator()
            generator.manual_seed(_stable_seed(self.seed, self.epoch, self.rank, text))
            order = torch.randperm(len(groups), generator=generator).tolist()
            chosen = 0
            for group_idx in order:
                group = groups[group_idx]
                before = abs(target - chosen)
                after = abs(target - (chosen + len(group)))
                if chosen < target and (after <= before or chosen == 0):
                    masked[row, group] = True
                    chosen += len(group)
                if chosen >= target:
                    break

        labels[~masked] = -100
        encoded["input_ids"][masked] = int(self.tokenizer.mask_token_id)
        encoded["labels"] = labels
        return encoded
