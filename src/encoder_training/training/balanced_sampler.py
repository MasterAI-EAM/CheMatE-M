import logging
import math
import numpy as np
import os
import json
from torch.utils.data import BatchSampler # https://pytorch.org/docs/stable/data.html#torch.utils.data.BatchSampler
from typing import Optional, Callable


logger = logging.getLogger(__name__)

#! inherits from pythorch BatchSampler to make it compatible withDataLoader
#!
class BalancedTokenBatchSampler(BatchSampler):

    def __init__(
        self,
        lengths,
        world_size: int = 1,
        rank: int = 0,
        seed: int = 42,
        drop_last: bool = True,
        permute_n_bins: Optional[int] = None,
        max_tokens: Optional[int] = None,
        max_padded_tokens: Optional[int] = None,
        max_batch_size: Optional[int] = None,
        max_batch_cost: Optional[float] = None,
        batch_cost_fn: Optional[Callable] = None,
        batch_cost_method: Optional[str] = None,
        ):
        """
        BalancedTokenBatchSampler initialization
        This sampler will create batches according to predefined strategies (batch cost method) to balance the batches across multiple GPUs in distributed training.
        There are four strategies than can be used to build the batches:
            1) max_tokens: if set, each batch will have at most max_tokens tokens
            2) max_padded_tokens: if set, each batch will have at most max_padded_tokens tokens after padding (this is mostly a security measure for the memory usage during training)
            3) max_batch_size: if set, each batch will have at most max_batch_size samples
            4) custom cost: if max_batch_cost is provided and a cost method is defined (either using batch_cost_fn or batch_cost_method), then the batch cost will be computed and can not exceed max_batch_cost
        Note: if a custom cost method is used, then max_batch_cost must be set as well as either batch_cost_fn or batch_cost_method (but not both)
        Note: using max_tokens is equivalent to using a linear batch cost (batch_cost_method='linear'), it is useless to use both at the same time
        :param world_size: total number of GPUs used for distributed training [int]
        :param rank: rank of the current GPU (0 to world_size-1) [int]
        :param seed: random seed for shuffling [int]
        :param drop_last: whether to drop the last batch to fit world_size [bool]
        :param permute_n_bins: number of sample bins to create (after sorting by token count) that will be shuffled independently (optional) [int]
                               Note: by default (if permute_n_bins=None or 1), all samples are shuffled together without binning
        :param max_tokens: maximum number of tokens in a batch (optional) [int]
        :param max_padded_tokens: maximum number of tokens in a batch after padding (optional) [int]
                                  Note: this is mostly a security measure for the memory usage during training
        :param max_batch_size: maximum number of samples in a batch (optional) [int]
        :param max_batch_cost: maximum batch cost according to the batch cost method (optional) [int or float]
        :param batch_cost_fn: custom function to compute batch cost from a sample token count (optional) [callable]
        :param batch_cost_method: predefined method to compute batch cost (optional, str) [str]
                                  Note: can be used as a convenient way to avoid defining a custom batch_cost_fn for common cost methods (e.g. 'linear' or 'squared')
        """
        # Input checks for lengths
        assert hasattr(lengths, '__iter__'), "[BalancedTokenBatchSampler.__init__] lengths must be an iterable of token counts"
        assert all(isinstance(l, int) for l in lengths), "[BalancedTokenBatchSampler.__init__] all elements in lengths must be integers"
        assert all(l<2**31 for l in lengths), "[BalancedTokenBatchSampler.__init__] all token counts must be less than 2^31 to fit in int32"

        # Input checks for the batch cost method & setting batch cost parameters
        if batch_cost_method is not None:
            assert batch_cost_fn is None, "[BalancedTokenBatchSampler.__init__] batch_cost_method and batch_cost_fn cannot both be set -> you must choose to provide either a predefined batch_cost_method or a custom batch_cost_fn, not both"
            # Predefined batch cost methods
            if batch_cost_method == 'linear':
                batch_cost_fn = lambda x: x
            elif batch_cost_method == 'squared':
                batch_cost_fn = lambda x: x**2
            elif batch_cost_method == 'power1.5':
                batch_cost_fn = lambda x: x**1.5
            else:
                raise ValueError(f"[BalancedTokenBatchSampler.__init__] Unsupported batch_cost_method '{batch_cost_method}' -> the supported methods are 'linear' or 'squared'")
            assert max_batch_cost is not None, "[BalancedTokenBatchSampler.__init__] if batch_cost_method is set, max_batch_cost must be set to specify the maximum batch cost for forming batches"
        # At this stage, batch_cost_method is never used again (and batch_cost_fn is optionally set)
        if batch_cost_fn is not None:
            assert callable(batch_cost_fn), "[BalancedTokenBatchSampler.__init__] batch_cost_fn must be a callable function that takes an integer token count and returns a batch cost (int or float)"
            assert max_batch_cost is not None, "[BalancedTokenBatchSampler.__init__] if batch_cost_fn is set, max_batch_cost must be set to specify the maximum batch cost for forming batches"
        else:
            assert max_batch_cost is None, "[BalancedTokenBatchSampler.__init__] max_batch_cost can only be set if batch_cost_method or batch_cost_fn is set"
        # At this stage, either of these is true:
        # - batch_cost_fn and max_batch_cost are set
        # - neither batch_cost_fn nor max_batch_cost is set (no custom cost method)
        assert max_tokens is not None or max_batch_cost is not None, "[BalancedTokenBatchSampler.__init__] at least max_tokens or max_batch_cost must be set"
        self.max_tokens = max_tokens
        self.max_batch_cost = max_batch_cost
        self.batch_cost_fn = batch_cost_fn

        # Input checks for other parameters
        assert world_size > 0, "[BalancedTokenBatchSampler.__init__] world_size must be a positive integer"
        assert rank >= 0 and rank < world_size, "[BalancedTokenBatchSampler.__init__] rank must be in the range [0, world_size-1]"
        assert seed >= 0, "[BalancedTokenBatchSampler.__init__] seed must be a non-negative integer"
        assert permute_n_bins is None or permute_n_bins > 0, "[BalancedTokenBatchSampler.__init__] permute_n_bins must be a positive integer if set"
        assert max_tokens is None or max_tokens > 0, "[BalancedTokenBatchSampler.__init__] max_tokens must be a positive integer if set"
        assert max_padded_tokens is None or max_padded_tokens > 0, "[BalancedTokenBatchSampler.__init__] max_padded_tokens must be a positive integer if set"
        assert max_batch_size is None or max_batch_size > 0, "[BalancedTokenBatchSampler.__init__] max_batch_size must be a positive integer if set"

        self.lengths = np.array(lengths, dtype=np.int32) # this guy stores list of all token counts in the dataset
        self.world_size = world_size
        self.rank = rank
        self.seed = seed
        self.drop_last = drop_last
        self.permute_n_bins = permute_n_bins if permute_n_bins is not None else 1 # 1 by default
        self.max_padded_tokens = max_padded_tokens
        self.max_batch_size = max_batch_size
        self.epoch = 0
        self._batches_yielded = 0  # ← missing
        self._skip_batches = 0
        self.n_samples = len(lengths)
        self._batches = self._build_plan(epoch=0)

    def set_epoch(self, epoch: int):
        if epoch != self.epoch:
            self.epoch = epoch
            self._batches = self._build_plan(epoch=epoch)
            self._batches_yielded = 0
            self._skip_batches = 0

    def state_dict(self):
        return {
            'epoch': self.epoch,
            'batches_yielded': self._batches_yielded,
            'seed': self.seed,
            'max_tokens': self.max_tokens,
            'n_samples': self.n_samples,
        }

    def load_state_dict(self, state):
        assert state['seed'] == self.seed, (
            f"Seed mismatch: checkpoint has {state['seed']}, sampler has {self.seed}"
        )
        assert state['n_samples'] == self.n_samples, (
            f"Dataset size mismatch: checkpoint has {state['n_samples']}, "
            f"sampler has {self.n_samples}"
        )
        assert state['max_tokens'] == self.max_tokens, (
            f"max_tokens mismatch: checkpoint has {state['max_tokens']}, "
            f"sampler has {self.max_tokens}"
        )
        self.epoch = state['epoch']
        self._batches = self._build_plan(epoch=self.epoch)

        self._skip_batches = state['batches_yielded']
        self._batches_yielded = state['batches_yielded']

        logger.info(
            f"[BalancedSampler] Restored state: epoch={self.epoch}, "
            f"resuming from batch {self._skip_batches}/{len(self._batches)}"
        )

    def save_to_checkpoint(self, checkpoint_dir):
        state = self.state_dict()
        path = os.path.join(checkpoint_dir, "sampler_state.json")
        with open(path, 'w') as f:
            json.dump(state, f, indent=2)
        logger.info(f"[BalancedSampler] Saved state to {path}")

    def load_from_checkpoint(self, checkpoint_dir):
        path = os.path.join(checkpoint_dir, "sampler_state.json")
        if not os.path.exists(path):
            logger.warning(f"[BalancedSampler] No sampler state found at {path}, starting fresh")
            return False
        with open(path, 'r') as f:
            state = json.load(f)
        self.load_state_dict(state)
        return True


    def _build_plan(self, epoch: int):
        rng = np.random.default_rng(self.seed + epoch)

        # Permute randomly the indices (in multiple bins sorted by token count)
        if self.permute_n_bins == 1:
            # Default case: shuffle all samples together (no binning)
            indices = rng.permutation(self.n_samples).tolist() # randomised index shuffling
        elif self.permute_n_bins > 1:
            # Bin the samples into permute_n_bins bins based on their token counts, then shuffle the samples within each bin and concatenate the bins
            indices = list(range(self.n_samples))
            indices.sort(key=lambda i: self.lengths[i])  # sort indexes by token_count
            # Note: the last bin will additionally receive the remaining samples (self.n_samples % self.permute_n_bins)
            bin_size = self.n_samples // self.permute_n_bins
            # Shuffle samples within each bin and concatenate the bins
            new_indices = []
            for bin_id in range(self.permute_n_bins-1):
                new_indices.extend(rng.permutation(indices[bin_id * bin_size:(bin_id + 1) * bin_size]).tolist())
            new_indices.extend(rng.permutation(indices[(self.permute_n_bins-1) * bin_size:]).tolist()) # last bin (which also contains the remaining samples, so more than bin_size samples)
            # Ensure the new indices are a permutation of the original indices
            assert set(new_indices) == set(indices), f"[BalancedSampler._build_plan] Error in binning and shuffling: the new indices are not a permutation of the original indices ({len(set(indices))} original indices, {len(set(new_indices))} after binning/shuffling) -> check the code"
            indices = new_indices
        else:
            raise ValueError(f"[BalancedSampler._build_plan] Invalid permute_n_bins value: {self.permute_n_bins} (must be None or a positive integer)")

        logger.info(f"[BalancedSampler] Epoch {epoch}: {self.n_samples:,} samples shuffled")

        # Sorting removed to avoid deterministic batch formation (do not uncomment)
        # indices.sort(key=lambda i: self.lengths[i])  # sort indexes by token_count

        # artificial batch creation based on max_tokens and max_batch_size
        batches = []
        current_batch = []
        current_tokens = 0
        current_tokens_list = [] # to keep track of individual token counts in the current batch for computing padded tokens if max_padded_tokens is set
        current_cost = 0

        for idx in indices:
            sample_tok_count = int(self.lengths[idx]) # token count for the current sample
            sample_cost = self.batch_cost_fn(sample_tok_count) if self.batch_cost_fn is not None else 0 # compute the cost for the current sample based on its token count

            # check if adding current sample exceeds max_tokens or max_batch_size
            condition_max_tokens = (current_tokens + sample_tok_count > self.max_tokens) if self.max_tokens is not None else False
            potential_padded_tokens = max(current_tokens_list + [sample_tok_count]) * (len(current_batch) + 1) # compute the potential padded tokens if we add the current sample to the batch
            condition_max_padded_tokens = (potential_padded_tokens > self.max_padded_tokens) if self.max_padded_tokens is not None else False
            condition_max_batch_size = (len(current_batch) >= self.max_batch_size) if self.max_batch_size is not None else False
            condition_max_batch_cost = (current_cost + sample_cost > self.max_batch_cost) if self.batch_cost_fn is not None else False
            if current_batch and (condition_max_tokens or condition_max_padded_tokens or condition_max_batch_size or condition_max_batch_cost):
                assert len(current_tokens_list) > 0, "[BalancedSampler._build_plan] current_tokens_list is empty while current_batch is not empty -> this should not happen, check the code"
                batches.append({
                    'indices': current_batch,
                    'total_tokens': current_tokens,
                    'total_padded_tokens': max(current_tokens_list) * len(current_batch),
                    'total_cost': current_cost,
                })
                current_batch = []
                current_tokens = 0
                current_tokens_list = []
                current_cost = 0

            current_batch.append(idx)
            current_tokens += sample_tok_count
            current_tokens_list.append(sample_tok_count)
            current_cost += sample_cost

        if current_batch: # just for last batch
            batches.append({
                'indices': current_batch,
                'total_tokens': current_tokens,
                'total_padded_tokens': max(current_tokens_list) * len(current_batch),
                'total_cost': current_cost,
            })

        # logs
        assert len(batches) > 0, "[BalancedSampler._build_plan] No batches were formed -> check the code"
        n_total_batches = len(batches)
        total_tokens = sum(b['total_tokens'] for b in batches)
        avg_batch_tokens = total_tokens / len(batches)
        avg_batch_size = sum(len(b['indices']) for b in batches) / len(batches)
        avg_batch_cost = sum(b['total_cost'] for b in batches) / len(batches) # Note: will be 0 if no custom cost method is used
        logger.info(
            f"[BalancedSampler] Formed {n_total_batches:,} batches "
            f"(avg {avg_batch_tokens:.0f} tokens/batch, avg {avg_batch_size:.1f} samples/batch, avg {avg_batch_cost:.1f} cost/batch)"
        )

        # sort batches:
        # - by total cost (if a custom cost method is used)
        # - by total tokens for grouping (else)
        if self.batch_cost_fn is not None:
            batches.sort(key=lambda b: b['total_cost'])
        else:
            batches.sort(key=lambda b: b['total_tokens'])

        # group batches into world_size groups
        n_groups = len(batches) // self.world_size
        if self.drop_last:
            batches = batches[:n_groups * self.world_size]

        groups = []
        for i in range(0, len(batches), self.world_size):
            groups.append(batches[i:i + self.world_size]) # each group has world_size batches if self.drop_last=True (one for each rank), else the last group may have less than world_size batches

        group_perm = rng.permutation(len(groups)).tolist() # shuffle the groups to avoid bias in batch
        groups = [groups[i] for i in group_perm] # apply the group shuffling

        rank_batches = [group[self.rank] for group in groups] # assign batches to ranks

        num_batches = len(rank_batches)
        if num_batches > 0:
            sample_group = groups[0]
            tokens_per_rank = [b['total_tokens'] for b in sample_group]
            logger.info(
                f"[BalancedSampler] Each rank gets {num_batches:,} batches | "
                f"Sample group balance: min={min(tokens_per_rank):,} max={max(tokens_per_rank):,} "
                f"ratio={max(tokens_per_rank)/max(min(tokens_per_rank),1):.3f}"
            )

        return rank_batches

    def __iter__(self):
        self._batches_yielded = 0
        for i, batch_info in enumerate(self._batches):
            if i < self._skip_batches:
                self._batches_yielded += 1
                continue
            self._batches_yielded += 1
            yield batch_info['indices']
        self._skip_batches = 0

    def __len__(self):
        return len(self._batches) - self._skip_batches
