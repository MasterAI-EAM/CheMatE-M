
import math
import os
import logging
import random

import numpy as np
import torch
import torch.distributed as dist
from datasets import load_from_disk, concatenate_datasets

logger = logging.getLogger(__name__)


class StreamingHFDataset(torch.utils.data.Dataset):
    def __init__(self, data_dirs, text_column, tokenizer=None, min_text_length=10,
             max_text_length=None, train_size=90, split='train',
             keep_in_memory=False, folder_limit=None, **kwargs):

        self.text_column = text_column
        self.keep_in_memory = keep_in_memory
        self.train_size = train_size
        self.split = split
        self.tokenizer = tokenizer
        self.folder_limit = folder_limit
        self.return_raw_text = bool(kwargs.get("return_raw_text", False))

        self.tokenizer_params = kwargs.get('tokenizer_params', {})
        tokenizer_params_default = {
            'padding': False,
            'truncation': True,
            'max_length': 8192,
            'return_tensors': None,
        }
        self.tokenizer_params = {**tokenizer_params_default, **self.tokenizer_params}


        self.filters = kwargs.get('filters', {})
        if min_text_length is not None or max_text_length is not None:
            if self.text_column not in self.filters:
                self.filters[self.text_column] = {}
            if min_text_length is not None:
                self.filters[self.text_column]['min_length'] = min_text_length
            if max_text_length is not None:
                self.filters[self.text_column]['max_length'] = max_text_length

        is_distributed = dist.is_available() and dist.is_initialized()
        rank = dist.get_rank() if is_distributed else 0

        # NO BROADCASTING - Each rank loads independently
        logger.info(f"[Rank {rank}] Loading HF datasets from {data_dirs}")
        self._load_hf_dataset(folders=data_dirs)
        self._split_train_test()
        self._filter_hf_dataset(raise_error=True)

        #! Quick testing to print some indices per gpus
        # NOTE: _debug_print_sample_indices() was removed because it calls
        # dist.all_gather_object(), which is the first NCCL collective and triggers
        # lazy communicator initialization. On this system (Clariden/Slingshot) that
        # initialization fails with "network AWS Libfabric not found", permanently
        # aborting the NCCL communicator. All subsequent torch.distributed calls
        # (e.g. barrier()) then crash with ncclInvalidUsage.
        # if dist.is_initialized():
        #     try:
        #         self._debug_print_sample_indices()
        #     except Exception as e:
        #         logger.warning(f"[StreamingHFDataset] debug print skipped: {e}")

        logger.info(f"[Rank {rank}] Dataset ready with {len(self)} samples")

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

    def _load_hf_dataset(self, folders):
        # Find all HF dataset folders
        hf_dataset_folders = sorted(self._get_hf_dataset_folders(folders))
        assert len(hf_dataset_folders) > 0, "No HF datasets found"

        logger.info(f"Found {len(hf_dataset_folders)} HF dataset folders")

        if self.folder_limit is not None and self.folder_limit > 0:
            original_count = len(hf_dataset_folders)
            hf_dataset_folders = hf_dataset_folders[:self.folder_limit]
            logger.warning(f"Limiting to first {self.folder_limit} folders (out of {original_count})")

        datasets = [load_from_disk(f, keep_in_memory=self.keep_in_memory)
                for f in hf_dataset_folders]

        common_columns = set(datasets[0].column_names)
        for ds in datasets[1:]:
            common_columns = common_columns.intersection(set(ds.column_names))
        common_columns = sorted(list(common_columns))

        if self.text_column in common_columns:
            logger.info(f"Using text column: '{self.text_column}'")
        elif 'text' in common_columns:
            logger.warning(f"Column '{self.text_column}' not found, using 'text' instead")
            self.text_column = 'text'
        else:
            raise ValueError(
                f"Neither '{self.text_column}' nor 'text' found in columns: {common_columns}"
            )

        logger.info(f"Using columns: {common_columns}")

        datasets = [ds.select_columns(common_columns) for ds in datasets]
        self.hf_dataset = concatenate_datasets(datasets)
        self.hf_dataset_columns = common_columns

        logger.info(f"Loaded {self.hf_dataset.num_rows:,} total rows")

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
        elif self.split == 'all':
            logger.info(f"Using all {len(self.hf_dataset):,} samples without an internal split")
        else:
            raise ValueError(f"Unknown split {self.split!r}; expected train, test, or all")

    def _filter_hf_dataset(self, raise_error=True):
        # Get cache dir from environment
        cache_dir = os.environ.get('HF_DATASETS_CACHE', None)

        for key, filter_dict in self.filters.items():
            if key not in self.hf_dataset.column_names:
                if raise_error:
                    raise ValueError(f"Filter key '{key}' not in dataset columns")
                continue

            sample_value = self.hf_dataset[0][key]

            for filter_key, filter_value in filter_dict.items():
                if filter_key == 'min_length':
                    if not isinstance(sample_value, str):
                        if raise_error:
                            raise ValueError(f"min_length filter requires string column, got {type(sample_value)}")
                        continue
                    self.hf_dataset = self.hf_dataset.filter(
                        lambda x: len(x[key]) >= filter_value,
                        keep_in_memory=self.keep_in_memory,
                        cache_file_name=os.path.join(cache_dir, f"filtered_{key}_min_{filter_value}.arrow") if cache_dir else None
                    )
                    logger.info(f"Filtered {key} with min_length={filter_value}, {len(self.hf_dataset):,} samples remaining")

                elif filter_key == 'max_length':
                    if not isinstance(sample_value, str):
                        if raise_error:
                            raise ValueError(f"max_length filter requires string column, got {type(sample_value)}")
                        continue
                    self.hf_dataset = self.hf_dataset.filter(
                        lambda x: len(x[key]) <= filter_value,
                        keep_in_memory=self.keep_in_memory,
                        cache_file_name=os.path.join(cache_dir, f"filtered_{key}_max_{filter_value}.arrow") if cache_dir else None
                    )
                    logger.info(f"Filtered {key} with max_length={filter_value}, {len(self.hf_dataset):,} samples remaining")

                elif filter_key == 'min':
                    if not isinstance(sample_value, (int, float)):
                        if raise_error:
                            raise ValueError(f"min filter requires numeric column, got {type(sample_value)}")
                        continue
                    self.hf_dataset = self.hf_dataset.filter(
                        lambda x: x[key] >= filter_value,
                        keep_in_memory=self.keep_in_memory,
                        cache_file_name=os.path.join(cache_dir, f"filtered_{key}_min_{filter_value}.arrow") if cache_dir else None
                    )
                    logger.info(f"Filtered {key} with min={filter_value}, {len(self.hf_dataset):,} samples remaining")

                elif filter_key == 'max':
                    if not isinstance(sample_value, (int, float)):
                        if raise_error:
                            raise ValueError(f"max filter requires numeric column, got {type(sample_value)}")
                        continue
                    self.hf_dataset = self.hf_dataset.filter(
                        lambda x: x[key] <= filter_value,
                        keep_in_memory=self.keep_in_memory,
                        cache_file_name=os.path.join(cache_dir, f"filtered_{key}_max_{filter_value}.arrow") if cache_dir else None
                    )
                    logger.info(f"Filtered {key} with max={filter_value}, {len(self.hf_dataset):,} samples remaining")

                else:
                    if raise_error:
                        raise ValueError(f"Unknown filter key '{filter_key}'")

    def __len__(self):
        return self.hf_dataset.num_rows

    def __getitem__(self, idx):
        text = self.hf_dataset[idx][self.text_column]

        if self.return_raw_text:
            return {"_raw_text": text}

        if self.tokenizer is not None:
            tokenized = self.tokenizer(text.strip(), **self.tokenizer_params)

            return tokenized
        else:
            return text

    def __getitems__(self, indices):
        rows = self.hf_dataset[indices]
        texts = rows[self.text_column]

        if self.return_raw_text:
            return [{"_raw_text": text} for text in texts]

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

        first_10_data = []
        for i, idx in enumerate(preview_sampler):
            if i >= 10:
                break

            text = self.hf_dataset[idx][self.text_column]

            if self.tokenizer is not None:
                tokenized = self.tokenizer(text.strip(), **self.tokenizer_params)
                seq_len = len(tokenized['input_ids'])
            else:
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
