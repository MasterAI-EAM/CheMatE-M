# Streaming (anchor, positive[, negative]) text pairs from HF Arrow datasets for contrastive training.
import os
import logging
import random
from typing import Optional, List
from torch.utils.data import IterableDataset, get_worker_info
import datasets

logger = logging.getLogger(__name__)


# pull the first non-empty string out of a field that may be a str or a list of str
def _extract_text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        for item in value:
            if isinstance(item, str) and item:
                return item
    return None


def _find_arrow_dirs(root: str):
    """Recursively find valid HF Arrow dataset directories."""
    valid_dirs = []
    for dirpath, dirnames, filenames in os.walk(root):
        has_state = "state.json" in filenames or "dataset_info.json" in filenames
        has_arrows = any(f.startswith("data-") and f.endswith(".arrow") for f in filenames)
        if has_state and has_arrows:
            valid_dirs.append(dirpath)
    return valid_dirs


class StreamingPairDataset(IterableDataset):
    """Yields (anchor, positive) text pairs from HF Arrow datasets.
    DDP-safe: each rank keeps a disjoint shard (global_index % world_size == rank)."""

    def __init__(
        self,
        data_dirs: List[str],
        text_column: str = "text_annotated_v1",
        positive_column: Optional[str] = None,
        negative_column: Optional[str] = None,
        min_text_length: int = 64,
        max_text_length: int = 8192,
        folder_limit: Optional[int] = None,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
        ):
        super().__init__()
        self.text_column = text_column
        self.positive_column = positive_column
        self.negative_column = negative_column
        self.min_text_length = min_text_length
        self.max_text_length = max_text_length
        self.rank = rank
        self.world_size = world_size
        self.seed = seed

        all_dirs = []
        for d in data_dirs:
            all_dirs.extend(_find_arrow_dirs(d))
        if folder_limit:
            all_dirs = all_dirs[:folder_limit]
        if not all_dirs:
            raise ValueError(f"[StreamingPairDataset.__init__] No valid Arrow datasets found in {data_dirs}")

        logger.info(f"[Rank {rank}] Found {len(all_dirs)} dataset dirs.")
        self.dataset_dirs = all_dirs

    def _valid_indices(self, ds): # rows that pass the min-length checks on every required column
        valid = []
        for idx in range(len(ds)):
            row = ds[idx]
            anchor = _extract_text(row[self.text_column])
            if not anchor or len(anchor) < self.min_text_length:
                continue
            if self.positive_column:
                positive = _extract_text(row[self.positive_column])
                if not positive or len(positive) < self.min_text_length:
                    continue
            if self.negative_column:
                negative = _extract_text(row[self.negative_column])
                if not negative or len(negative) < self.min_text_length:
                    continue
            valid.append(idx)
        return valid

    def _worker_slice(self, indices: List[int]): # split this rank's shard across dataloader workers
        worker_info = get_worker_info()
        if worker_info is None:
            return indices
        return indices[worker_info.id::worker_info.num_workers]

    def _load_datasets(self):
        loaded = []
        for d in self.dataset_dirs:
            try:
                ds = datasets.load_from_disk(d)
                if isinstance(ds, datasets.DatasetDict):
                    ds = ds["train"] if "train" in ds else list(ds.values())[0]
                if self.text_column not in ds.column_names:
                    logger.warning(f"[StreamingPairDataset] Column '{self.text_column}' not in {d}, skipping.")
                    continue
                # if a positive/negative column is requested but missing, skip the dataset entirely
                # (do NOT fall back to random positives — they provide no training signal)
                if self.positive_column and self.positive_column not in ds.column_names:
                    logger.warning(f"[StreamingPairDataset] Positive column '{self.positive_column}' not in {d} (columns: {ds.column_names}), skipping.")
                    continue
                if self.negative_column and self.negative_column not in ds.column_names:
                    logger.warning(f"[StreamingPairDataset] Negative column '{self.negative_column}' not in {d} (columns: {ds.column_names}), skipping.")
                    continue
                loaded.append(ds)
            except Exception as e:
                logger.warning(f"[StreamingPairDataset] Failed to load {d}: {e}")
        return loaded

    def __iter__(self):
        rng = random.Random(self.seed)
        datasets_list = self._load_datasets()

        for ds in datasets_list:
            valid_indices = self._valid_indices(ds)
            if len(valid_indices) < self.world_size:
                continue

            rng.shuffle(valid_indices)

            # trim so every DDP rank sees exactly the same number of samples
            usable = (len(valid_indices) // self.world_size) * self.world_size
            if usable == 0:
                continue
            valid_indices = valid_indices[:usable]

            shard_indices = valid_indices[self.rank::self.world_size]
            shard_indices = self._worker_slice(shard_indices)

            for idx in shard_indices:
                row = ds[idx]
                anchor = _extract_text(row[self.text_column])[: self.max_text_length]

                if self.positive_column:
                    positive = _extract_text(row[self.positive_column])[: self.max_text_length]
                else:
                    pos_idx = rng.choice(shard_indices) # no positive column -> sample another in-shard text
                    positive = _extract_text(ds[pos_idx][self.text_column])[: self.max_text_length]

                if self.negative_column:
                    negative = _extract_text(row[self.negative_column])[: self.max_text_length]
                    yield anchor, positive, negative
                    continue

                yield anchor, positive
