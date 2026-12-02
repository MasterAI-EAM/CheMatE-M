"""Length-aware batching and explicit context-window filtering for TextEdge."""

from __future__ import annotations

import random
from collections.abc import Iterable, Iterator, Sequence

from torch.utils.data import Sampler


def context_length(row: dict, sides: Sequence[str]) -> int:
    return max(int(row[f"{side}_tokens"]) for side in sides)


def filter_to_context(rows: Iterable[dict], max_length: int, sides: Sequence[str]) -> tuple[list[dict], list[dict]]:
    """Return in-context rows and compact records for every rejected row."""
    kept, rejected = [], []
    for row in rows:
        lengths = {side: int(row[f"{side}_tokens"]) for side in sides}
        if max(lengths.values()) <= max_length:
            kept.append(row)
        else:
            rejected.append({"material_id": row["material_id"], "split": row["split"], **lengths})
    return kept, rejected


def retokenize_lengths(rows: Sequence[dict], tokenizer, sides: Sequence[str],
                       batch_size: int = 256) -> None:
    """Replace stored token counts with counts from the evaluated tokenizer."""
    for side in sides:
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            encoded = tokenizer(
                [str(row[side]) for row in batch], add_special_tokens=True,
                truncation=False, return_length=True, verbose=False,
            )
            for row, length in zip(batch, encoded["length"]):
                row[f"{side}_tokens"] = int(length)


def truncation_audit(rows: Sequence[dict], max_length: int,
                     sides: Sequence[str]) -> dict:
    """Summarize native-tokenizer truncation without changing the row set."""
    by_side = {}
    affected_ids = set()
    by_split = {}
    for side in sides:
        values = [int(row[f"{side}_tokens"]) for row in rows]
        indices = [index for index, value in enumerate(values) if value > max_length]
        for index in indices:
            row = rows[index]
            affected_ids.add(str(row["material_id"]))
            split = str(row["split"])
            by_split[split] = by_split.get(split, 0) + 1
        by_side[side] = {
            "rows_truncated": len(indices),
            "tokens_discarded": sum(values[index] - max_length for index in indices),
            "maximum_original_tokens": max(values, default=0),
        }
    return {
        "policy": "tail_truncate_to_native_context",
        "max_length": int(max_length),
        "rows": len(rows),
        "unique_material_ids_truncated": len(affected_ids),
        "truncation_events_by_split": by_split,
        "by_side": by_side,
    }


def _pack(indices: list[int], lengths: Sequence[int], max_batch_size: int, token_budget: int) -> list[list[int]]:
    batches, current, current_max = [], [], 0
    for index in indices:
        candidate_max = max(current_max, int(lengths[index]))
        if current and (len(current) >= max_batch_size or candidate_max * (len(current) + 1) > token_budget):
            batches.append(current)
            current, current_max = [], 0
            candidate_max = int(lengths[index])
        current.append(index); current_max = candidate_max
    if current:
        batches.append(current)
    return batches


class SequentialTokenBatchSampler(Sampler[list[int]]):
    """Preserve row order while keeping padded tokens within a fixed budget."""

    def __init__(self, lengths: Sequence[int], max_batch_size: int, token_budget: int):
        self.batches = _pack(list(range(len(lengths))), lengths, max_batch_size, token_budget)

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)


class DistributedLengthTokenBatchSampler(Sampler[list[int]]):
    """Make equal-sized, length-bucketed local batches for DDP contrastive loss."""

    def __init__(self, lengths: Sequence[int], max_batch_size: int, token_budget: int,
                 rank: int, world_size: int, seed: int = 42, bucket_multiplier: int = 20):
        self.lengths = list(map(int, lengths)); self.max_batch_size = max_batch_size
        self.token_budget = token_budget; self.rank = rank; self.world_size = world_size
        self.seed = seed; self.bucket_multiplier = bucket_multiplier; self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _batches(self) -> list[list[int]]:
        ordered = sorted(range(len(self.lengths)), key=self.lengths.__getitem__)
        width = self.max_batch_size * self.world_size * self.bucket_multiplier
        buckets = [ordered[start:start + width] for start in range(0, len(ordered), width)]
        rng = random.Random(self.seed + self.epoch); rng.shuffle(buckets)
        local_batches = []
        for bucket in buckets:
            position = 0
            while position < len(bucket):
                length = max(1, self.lengths[bucket[position]])
                local_size = max(1, min(self.max_batch_size, self.token_budget // length))
                global_size = local_size * self.world_size
                selected = bucket[position:position + global_size]
                if len(selected) < global_size:
                    break
                local_batches.append(selected[self.rank::self.world_size])
                position += global_size
        rng.shuffle(local_batches)
        return local_batches

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self._batches())

    def __len__(self) -> int:
        return len(self._batches())
