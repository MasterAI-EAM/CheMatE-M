
import math
import os
import logging
import random
import json

import numpy as np
import torch
import torch.distributed as dist
from datasets import load_from_disk, concatenate_datasets

logger = logging.getLogger(__name__)


class AblationHFDataset(torch.utils.data.Dataset):
    def __init__(self, config_path=None, tokenizer=None,
             max_text_length=None, train_size=90, split='train',
             keep_in_memory=False, seed=42, **kwargs):

        self.tokenizer = tokenizer
        self.keep_in_memory = keep_in_memory
        self.train_size = train_size
        self.split = split
        self.seed = seed

        with open(config_path, 'r') as f:
            config = json.load(f)

        self.total_tokens = config['total_tokens']
        self.text_column = config['text_column']
        self.sources = config['sources']

        self.tokenizer_params = kwargs.get('tokenizer_params', {})
        tokenizer_params_default = {
            'padding': False,
            'truncation': True,
            'max_length': 8192,
            'return_tensors': None,
        }
        self.tokenizer_params = {**tokenizer_params_default, **self.tokenizer_params}

        # Check if distributed mode is running
        is_distributed = dist.is_available() and dist.is_initialized()
        rank = dist.get_rank() if is_distributed else 0

        logger.info(f"[Rank {rank}] Loading ablation config from {config_path}")
        logger.info(f"[Rank {rank}] Target: {self.total_tokens:,} total tokens")
        for src in self.sources:
            logger.info(f"[Rank {rank}]   - {src['name']}: {src['proportion']*100:.1f}%")

        self._load_and_sample_datasets()
        self._split_train_test()

        logger.info(f"[Rank {rank}] Dataset ready with {len(self)} samples")

    def _count_tokens_in_dataset(self, dataset, sample_size=1000):
        if len(dataset) == 0:
            return 0
        total_tokens = sum(dataset[idx]['token_count']
                        for idx in random.sample(range(len(dataset)), min(sample_size, len(dataset))))
        return total_tokens / min(sample_size, len(dataset))

    def _get_hf_dataset_folders(self, folder):
        # Recursively find all HF dataset folders in the given folder
        dataset_folders = []

        if isinstance(folder, (list, tuple, set)):
            for subfolder in folder:
                dataset_folders.extend(self._get_hf_dataset_folders(subfolder))
            return dataset_folders
        elif not isinstance(folder, str):
            raise ValueError("Folder must be a string or list/tuple/set of strings")

        folder = os.path.abspath(folder)
        assert os.path.isdir(folder), f"Folder '{folder}' does not exist"

        subfolders = [os.path.join(folder, f) for f in os.listdir(folder)
                     if os.path.isdir(os.path.join(folder, f))]
        for subfolder in subfolders:
            dataset_folders.extend(self._get_hf_dataset_folders(subfolder))

        filenames = [f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f))]
        required_files = {'state.json', 'dataset_info.json'}
        has_arrow = any(f.startswith('data-') and f.endswith('.arrow') for f in filenames)

        if required_files.issubset(filenames) and has_arrow:
            dataset_folders.append(folder)

        return dataset_folders

    def _load_and_sample_datasets(self):
        """Load datasets and sample according to EXACT token proportions."""
        random.seed(self.seed)
        np.random.seed(self.seed)

        sampled_datasets = []

        for source in self.sources:
            if source['proportion'] == 0:
                logger.info(f"Skipping {source['name']} (proportion=0)")
                continue

            logger.info(f"Loading {source['name']} from {source['path']}")

            hf_folders = sorted(self._get_hf_dataset_folders(source['path']))
            logger.info(f"  Found {len(hf_folders)} dataset folders")

            if len(hf_folders) == 0:
                logger.warning(f"  No datasets found in {source['path']}, skipping")
                continue

            datasets = [load_from_disk(f, keep_in_memory=self.keep_in_memory)
                       for f in hf_folders]

            common_columns = set(datasets[0].column_names)
            for ds in datasets[1:]:
                common_columns = common_columns.intersection(set(ds.column_names))
            common_columns = sorted(list(common_columns))

            if self.text_column not in common_columns:
                raise ValueError(
                    f"Text column '{self.text_column}' not found in {source['name']}. "
                    f"Available columns: {common_columns}"
                )

            datasets = [ds.select_columns(common_columns) for ds in datasets]
            full_dataset = concatenate_datasets(datasets)

            logger.info(f"  Total documents in {source['name']}: {len(full_dataset):,}")

            target_tokens = int(self.total_tokens * source['proportion'])
            logger.info(f"  Target tokens for {source['name']}: {target_tokens:,}")

            if 'token_count' not in full_dataset.column_names:
                raise ValueError(
                    f"Expected 'token_count' column in {source['name']} but found: "
                    f"{full_dataset.column_names}. Make sure you're using the 600M subset data."
                )

            logger.info(f"  Using exact token-based sampling with 'token_count' column")

            full_dataset = full_dataset.shuffle(seed=self.seed)

            token_counts = np.array(full_dataset['token_count'])

            cumsum = np.cumsum(token_counts)

            cutoff_idx = np.searchsorted(cumsum, target_tokens)

            cutoff_idx = min(cutoff_idx + 1, len(full_dataset))
            sampled_dataset = full_dataset.select(range(cutoff_idx))

            actual_tokens = int(cumsum[cutoff_idx - 1]) if cutoff_idx > 0 else 0

            logger.info(f"  Sampled {len(sampled_dataset):,} documents")
            logger.info(f"  Actual tokens: {actual_tokens:,} (target: {target_tokens:,}, diff: {actual_tokens - target_tokens:+,})")

            sampled_datasets.append(sampled_dataset)

        if len(sampled_datasets) == 0:
            raise ValueError("No datasets loaded! Check proportions and paths.")

        self.hf_dataset = concatenate_datasets(sampled_datasets) # Merge all sources
        logger.info(f"Combined dataset: {len(self.hf_dataset):,} total documents")

        indices = list(range(len(self.hf_dataset)))
        random.shuffle(indices)
        self.hf_dataset = self.hf_dataset.select(indices, keep_in_memory=self.keep_in_memory)


    def _split_train_test(self):
        # Split dataset into train/test based on train_size percentage
        assert 0 < self.train_size < 100, "train_size must be between 0 and 100"

        num_rows = self.hf_dataset.num_rows
        train_size_percent = self.train_size / 100.0
        train_num_rows = math.floor(num_rows * train_size_percent)
        # Generate train indices
        train_indices = [math.floor(i / train_size_percent)
                        for i in range(train_num_rows)
                        if math.floor(i / train_size_percent) < num_rows]

        if self.split == 'train':
            self.hf_dataset = self.hf_dataset.select(
                train_indices,
                keep_in_memory=self.keep_in_memory
            )
            logger.info(f"Train split: {len(self.hf_dataset):,} samples")
        elif self.split == 'test':
            test_indices = sorted(list(set(range(num_rows)) - set(train_indices)))
            self.hf_dataset = self.hf_dataset.select(
                test_indices,
                keep_in_memory=self.keep_in_memory
            )
            logger.info(f"Test split: {len(self.hf_dataset):,} samples")

    def __len__(self):
        return self.hf_dataset.num_rows

    def __getitem__(self, idx):
        text = self.hf_dataset[idx][self.text_column]

        if self.tokenizer is not None:
            tokenized = self.tokenizer(text.strip(), **self.tokenizer_params)

            return tokenized
        else:
            return text

    def __getitems__(self, indices):
        # Batch-fetch from the Arrow table in one go
        rows = self.hf_dataset[indices]
        texts = rows[self.text_column]

        if self.tokenizer is not None:
            return [
                self.tokenizer(text.strip(), **self.tokenizer_params)
                for text in texts
            ]
        else:
            return texts

    def _debug_print_sample_indices(self):
        """Preview first 10 sample indices and their sequence lengths."""
        from torch.utils.data import DistributedSampler

        rank = dist.get_rank()
        world_size = dist.get_world_size()

        # Create preview sampler
        preview_sampler = DistributedSampler(
            self,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=42,
        )

        # Get first 10 indices AND their text lengths
        first_10_data = []
        for i, idx in enumerate(preview_sampler):
            if i >= 10:
                break

            text = self.hf_dataset[idx][self.text_column]

            # Tokenize to get actual token count
            if self.tokenizer is not None:
                tokenized = self.tokenizer(text.strip(), **self.tokenizer_params)
                seq_len = len(tokenized['input_ids'])
            else:
                # Rough approximation: 4 chars ≈ 1 token
                seq_len = len(text) // 4

            first_10_data.append((idx, seq_len))

        # Gather from all GPUs
        all_data = [None] * world_size
        dist.all_gather_object(all_data, first_10_data)

        if rank == 0:
            logger.info("=" * 70)
            logger.info("FIRST 10 SAMPLES PER GPU (idx, tokens):")
            for gpu_rank in range(world_size):
                indices = [d[0] for d in all_data[gpu_rank]]
                lengths = [d[1] for d in all_data[gpu_rank]]
                avg_len = sum(lengths) / len(lengths)
                logger.info(f"  GPU {gpu_rank} (avg: {avg_len:.0f} tokens):")
                logger.info(f"    Indices: {indices}")
                logger.info(f"    Lengths: {lengths}")
            logger.info("=" * 70)


        dist.barrier()