import logging
import numpy as np
import torch
from numba import njit
from typing import Optional, Union

logger = logging.getLogger(__name__)

@njit
def find_best_fit(remaining_spaces, seq_len):
    """Find the bin with the LEAST remaining space that still fits seq_len."""
    valid_spaces = seq_len <= remaining_spaces
    if np.any(valid_spaces):
        valid_space_sizes = remaining_spaces[valid_spaces]
        best_fit_idx = np.argmin(valid_space_sizes)
        return np.arange(len(remaining_spaces))[valid_spaces][best_fit_idx]
    return -1


class PackedBatchPlanner:

    def __init__(
        self,
        lengths: list,
        pseq_len: int = 8192,
        batch_size: int = 8,
        world_size: int = 1,
        seed: int = 42,
    ):
        self.lengths = np.array(lengths, dtype=np.int32)
        self.pseq_len = pseq_len
        self.batch_size = batch_size
        self.world_size = world_size
        self.seed = seed
        self.n_samples = len(lengths)

    def build_plan(self, epoch: int = 0):

        rng = np.random.default_rng(self.seed + epoch)

        indices = rng.permutation(self.n_samples).tolist()
        logger.info(f"[PackedBatchPlanner] Epoch {epoch}: {self.n_samples:,} samples shuffled")

        indices.sort(key=lambda i: self.lengths[i])

        pseqs = self._greedy_pack(indices)
        logger.info(
            f"[PackedBatchPlanner] Packed {len(indices):,} samples into "
            f"{len(pseqs):,} pseqs of {self.pseq_len} tokens"
        )

        total_real_tokens = sum(p['real_tokens'] for p in pseqs)
        total_capacity = len(pseqs) * self.pseq_len
        efficiency = total_real_tokens / total_capacity * 100
        logger.info(f"[PackedBatchPlanner] Packing efficiency: {efficiency:.1f}%")

        n_full_batches = len(pseqs) // self.batch_size
        pseqs = pseqs[:n_full_batches * self.batch_size]

        batches = []
        for i in range(0, len(pseqs), self.batch_size):
            batch_pseqs = pseqs[i:i + self.batch_size]
            batch_real_tokens = sum(p['real_tokens'] for p in batch_pseqs)
            batches.append({
                'pseqs': batch_pseqs,
                'real_tokens': batch_real_tokens,
            })

        logger.info(f"[PackedBatchPlanner] Formed {len(batches)} batches of {self.batch_size} pseqs each")

        batches.sort(key=lambda b: b['real_tokens'])

        n_groups = len(batches) // self.world_size
        batches = batches[:n_groups * self.world_size]

        groups = []
        for i in range(0, len(batches), self.world_size):
            groups.append(batches[i:i + self.world_size])

        logger.info(
            f"[PackedBatchPlanner] {n_groups} groups of {self.world_size} batches "
            f"({len(batches)} batches used, "
            f"{n_full_batches * self.batch_size - len(batches)} pseqs dropped)"
        )

        group_perm = rng.permutation(len(groups)).tolist()
        groups = [groups[i] for i in group_perm]

        rank_batches = {r: [] for r in range(self.world_size)}
        for group in groups:
            for rank in range(self.world_size):
                rank_batches[rank].append(group[rank])

        num_batches_per_rank = len(groups)
        logger.info(f"[PackedBatchPlanner] Each rank gets {num_batches_per_rank} batches")

        if len(groups) > 0:
            sample_group = groups[0]
            tokens_per_rank = [b['real_tokens'] for b in sample_group]
            logger.info(
                f"[PackedBatchPlanner] Sample group token balance: "
                f"min={min(tokens_per_rank):,} max={max(tokens_per_rank):,} "
                f"ratio={max(tokens_per_rank)/max(min(tokens_per_rank),1):.3f}"
            )

        return rank_batches, num_batches_per_rank

    def _greedy_pack(self, sorted_indices):
        """
        Simple sequential bin packing on pre-sorted data.
        O(n) single pass — works because indices are already sorted by length.
        """
        pseqs = []
        current_bin = []
        current_tokens = 0

        for idx in sorted_indices:
            seq_len = min(int(self.lengths[idx]), self.pseq_len)

            if current_tokens + seq_len > self.pseq_len and current_bin:
                # Current bin is full, emit it
                pseqs.append({
                    'samples': current_bin,
                    'real_tokens': current_tokens,
                })
                current_bin = []
                current_tokens = 0

            current_bin.append((idx, seq_len))
            current_tokens += seq_len

        # Don't forget the last bin
        if current_bin:
            pseqs.append({
                'samples': current_bin,
                'real_tokens': current_tokens,
            })

        return pseqs


class PackedDataLoader:

    def __init__(
        self,
        dataset,
        tokenizer,
        lengths: list,
        pseq_len: int = 8192,
        batch_size: int = 8,
        world_size: int = 1,
        rank: int = 0,
        mlm_probability: float = 0.15,
        seed: int = 42,
    ):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.pseq_len = pseq_len
        self.batch_size = batch_size
        self.world_size = world_size
        self.rank = rank
        self.mlm_probability = mlm_probability
        self.seed = seed
        self.epoch = 0

        self.pad_token_id = tokenizer.pad_token_id
        self.mask_token_id = tokenizer.mask_token_id
        self.vocab_size = tokenizer.vocab_size

        # Build the plan
        self.planner = PackedBatchPlanner(
            lengths=lengths,
            pseq_len=pseq_len,
            batch_size=batch_size,
            world_size=world_size,
            seed=seed,
        )

        self._rank_batches, self._num_batches = self.planner.build_plan(epoch=self.epoch)

    def __len__(self):
        """All ranks return the same number. HF Trainer needs this."""
        return self._num_batches

    def set_epoch(self, epoch):
        """Call this at the start of each epoch for proper shuffling."""
        self.epoch = epoch
        self._rank_batches, self._num_batches = self.planner.build_plan(epoch=epoch)

    def __iter__(self):
        from threading import Thread
        from queue import Queue

        np_rng = np.random.default_rng(self.seed + self.epoch + self.rank)
        my_batches = self._rank_batches[self.rank]

        prefetch_queue = Queue(maxsize=3)

        def prefetch_worker():
            worker_rng = np.random.default_rng(self.seed + self.epoch + self.rank)
            for batch_info in my_batches:
                batch = self._materialize_batch(batch_info, worker_rng)
                prefetch_queue.put(batch)
            prefetch_queue.put(None)

        thread = Thread(target=prefetch_worker, daemon=True)
        thread.start()

        while True:
            batch = prefetch_queue.get()
            if batch is None:
                break
            yield batch

    def _materialize_batch(self, batch_info, np_rng):
        pseqs = batch_info['pseqs']
        batch = np.full(
            (self.batch_size, self.pseq_len), self.pad_token_id, dtype=np.int64
        )

        all_indices = []
        index_map = []
        for row_idx, pseq_info in enumerate(pseqs):
            pos = 0
            for (dataset_idx, seq_len) in pseq_info['samples']:
                all_indices.append(dataset_idx)
                index_map.append((row_idx, pos, seq_len))
                pos += seq_len

        # PROPER batch fetch — one arrow read, not 48 individual ones
        rows = self.dataset.hf_dataset.select(all_indices)
        texts = rows[self.dataset.text_column]

        # One batch tokenize call
        tokenized = self.tokenizer(
            [t.strip() if t else "" for t in texts],
            truncation=True,
            max_length=self.pseq_len,
            padding=False,
            return_tensors=None,
        )

        for i, (row_idx, pos, seq_len) in enumerate(index_map):
            input_ids = tokenized['input_ids'][i]
            actual_len = min(len(input_ids), seq_len, self.pseq_len - pos)
            if actual_len <= 0:
                continue
            batch[row_idx, pos:pos + actual_len] = input_ids[:actual_len]

        masked_batch, labels = self._mlm_masking(batch, np_rng)
        attention_mask = (batch != self.pad_token_id).astype(np.int64)

        return {
            'input_ids': torch.from_numpy(masked_batch),
            'labels': torch.from_numpy(labels),
            'attention_mask': torch.from_numpy(attention_mask),
        }

    def _mlm_masking(self, seq, np_rng):

        ignore_index = -100

        labels = np.where(seq == self.pad_token_id, ignore_index, seq)

        rand = np_rng.random(seq.shape)

        mask_mask = rand < self.mlm_probability * 0.8
        random_mask = (rand >= self.mlm_probability * 0.8) & (rand < self.mlm_probability * 0.9)
        keep_mask = (rand >= self.mlm_probability * 0.9) & (rand < self.mlm_probability)

        is_real = (seq != self.pad_token_id)
        mask_mask = mask_mask & is_real
        random_mask = random_mask & is_real
        keep_mask = keep_mask & is_real

        labels = np.where(mask_mask | random_mask | keep_mask, labels, ignore_index)

        masked_seq = seq.copy()
        masked_seq = np.where(mask_mask, self.mask_token_id, masked_seq)

        random_tokens = np_rng.integers(0, self.vocab_size, size=seq.shape)
        masked_seq = np.where(random_mask, random_tokens, masked_seq)

        return masked_seq, labels

from transformers import Trainer
from torch.utils.data import DataLoader, DistributedSampler


class PackedTrainer(Trainer):

    def __init__(self, *args, packed_dataloader: Optional[PackedDataLoader] = None,
                 processing_class=None, **kwargs):
        self._packed_dataloader = packed_dataloader
        super().__init__(*args, **kwargs)

    def get_train_dataloader(self) -> DataLoader:
        if self._packed_dataloader is not None:
            logger.info(
                f"[Rank {self.args.process_index}] Using PackedDataLoader: "
                f"{len(self._packed_dataloader)} batches, "
                f"shape=({self._packed_dataloader.batch_size}, {self._packed_dataloader.pseq_len})"
            )
            return self._packed_dataloader

        # Fallback to standard DataLoader
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        train_sampler = DistributedSampler(
            self.train_dataset,
            num_replicas=self.args.world_size,
            rank=self.args.process_index,
            shuffle=True,
            seed=self.args.seed,
        )

        return DataLoader(
            self.train_dataset,
            batch_size=self.args.per_device_train_batch_size,
            sampler=train_sampler,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=True,
            drop_last=True,
            prefetch_factor=4 if self.args.dataloader_num_workers > 0 else None,
            persistent_workers=True if self.args.dataloader_num_workers > 0 else False,
        )

    def get_eval_dataloader(self, eval_dataset=None) -> DataLoader:
        eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        if eval_dataset is None:
            raise ValueError("Trainer: evaluation requires an eval_dataset.")

        eval_sampler = DistributedSampler(
            eval_dataset,
            num_replicas=self.args.world_size,
            rank=self.args.process_index,
            shuffle=False,
        )

        return DataLoader(
            eval_dataset,
            batch_size=self.args.per_device_eval_batch_size,
            sampler=eval_sampler,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=True,
            persistent_workers=True if self.args.dataloader_num_workers > 0 else False,
        )
