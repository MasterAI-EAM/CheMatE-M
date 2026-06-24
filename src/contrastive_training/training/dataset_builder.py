import os, math, random, json, re, collections, time, multiprocessing
from datasets import load_from_disk
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
RDLogger.DisableLog("rdApp.*")


# Module used to create contrastive datasets with chemically annotated texts
# V0.3


'''
Utils
'''
def preload_datasets_cache(paths):
    """
    Preload datasets into memory to speed up access during sampling (only works if you have enough RAM)
    :param paths: dict containing 'anchor' and 'sample' keys with lists of dataset paths as values [dict]
    """
    def _standardize_paths(paths):
        if isinstance(paths, str):
            paths = [paths]
        elif isinstance(paths, dict):
            paths = _standardize_paths(paths.get("anchor", [])) + _standardize_paths(paths.get("sample", []))
        elif hasattr(paths, "__iter__") and not isinstance(paths, dict):
            paths = list(paths)
        else:
            raise ValueError(f"[preload_datasets_cache._standardize_paths] `paths` should be a string, a list of strings, a dict containing 'anchor' and 'sample' keys with lists of dataset paths as values, or an iterable of strings, but got {type(paths)}")
        assert isinstance(paths, list), f"[preload_datasets_cache._standardize_paths] `paths` should be a list of strings after standardization, but got {type(paths)}"
        assert all(isinstance(p, str) for p in paths), f"[preload_datasets_cache._standardize_paths] `paths` should be a list of strings after standardization, but got a list containing non-string elements"
        paths = [os.path.abspath(p) for p in paths]
        for p in paths:
            assert os.path.isdir(p), f"[preload_datasets_cache._standardize_paths] Each path in `paths` should be a directory, but got {p}"
        paths = list(set(paths)) # remove duplicates
        return paths
    paths = _standardize_paths(paths)

    # Preload datasets in the cache
    for path in paths:
        _ = load_from_disk(path, keep_in_memory=True)


'''
Scoring
'''
def compute_tanimoto_similarity(smiles1, smiles2):
    """
    Compute the Tanimoto similarity between two SMILES strings
    Note: range [0, 1] where 0 is completely different and 1 is identical
    :param smiles1: SMILES string 1 [str]
    :param smiles2: SMILES string 2 [str]
    :return: Tanimoto similarity [float] or None if invalid SMILES
    """
    mol1 = Chem.MolFromSmiles(smiles1)
    if mol1 is None:
        return None # invalid smiles1
    mol1_fp = AllChem.GetMorganFingerprintAsBitVect(mol1, 2)
    mol2 = Chem.MolFromSmiles(smiles2)
    if mol2 is None:
        return None # invalid smiles2
    mol2_fp = AllChem.GetMorganFingerprintAsBitVect(mol2, 2)
    # Calculate Tanimoto similarity
    tanimoto_similarity = DataStructs.TanimotoSimilarity(mol1_fp, mol2_fp)
    return tanimoto_similarity
class TanimotoSimilarityScorer:
    def __init__(self, max_buffer_size=1_000_000, retention_factor=0.9, retention_delete=100_000):
        # TODO: add buffer_size based on bytes size (optional, future)
        self.buffer = dict()
        self.buffer_size = 0 # current buffer size (number of entries)
        assert isinstance(max_buffer_size, int) and max_buffer_size > 0, f"[TanimotoSimilarityScorer.__init__] `max_buffer_size` should be a positive integer, but got {max_buffer_size}"
        self.max_buffer_size = max_buffer_size # maximum buffer size (number of entries)
        assert isinstance(retention_factor, (int, float)) and 0 < retention_factor <= 1, f"[TanimotoSimilarityScorer.__init__] `retention_factor` should be a float in the range ]0, 1], but got {retention_factor}"
        self.retention_factor = retention_factor
        assert isinstance(retention_delete, int) and retention_delete > 0, f"[TanimotoSimilarityScorer.__init__] `retention_delete` should be a positive integer, but got {retention_delete}"
        self.retention_delete = retention_delete
        assert self.retention_delete < self.max_buffer_size, f"[TanimotoSimilarityScorer.__init__] `retention_delete` should be lower than `max_buffer_size` to ensure that some entries are kept in the buffer after the retention process, but got retention_period={retention_delete} and max_buffer_size={max_buffer_size}"
        self.statistics = {
            'n_computations': 0,
            'n_accesses': 0,
        }
    def _free_buffer_if_needed(self):
        if self.buffer_size >= self.max_buffer_size:
            # Release self.retention_period entries from the buffer
            retention_scores = sorted([v2[1] for v1 in self.buffer.values() for v2 in v1.values()])
            minimal_retention_score = retention_scores[self.retention_delete-1] # everything <= minimal_retention_score will be deleted
            for k1 in list(self.buffer.keys()):
                v1 = self.buffer[k1]
                for k2 in list(v1.keys()):
                    v2 = self.buffer[k1][k2]
                    if v2[1] <= minimal_retention_score:
                        del self.buffer[k1][k2]
                        self.buffer_size -= 1
                    else:
                        # Increment the retention score for the entries that are kept in the buffer
                        self.buffer[k1][k2][1] *= self.retention_factor
                if len(self.buffer[k1]) == 0:
                    del self.buffer[k1]
    def _get_similarity(self, smiles1, smiles2):
        # Case: similarity already computed and cached in the buffer
        if self.buffer.get(smiles1, dict()).get(smiles2, None) is not None:
            self.buffer[smiles1][smiles2][1] += 1 # increment the retention counter for this entry
            self.statistics['n_accesses'] += 1
            return self.buffer[smiles1][smiles2][0]

        # Case: computations needed
        self._free_buffer_if_needed()
        similarity = compute_tanimoto_similarity(smiles1=smiles1, smiles2=smiles2)
        # Add the new similarity to the buffer
        if smiles1 not in self.buffer:
            self.buffer[smiles1] = dict()
        self.buffer[smiles1][smiles2] = [similarity, 1] # the second number is the retention counter, incremented afte reach access and reduces by retention_factor sometimes
        self.buffer_size += 1
        self.statistics['n_computations'] += 1
        self.statistics['n_accesses'] += 1
        return self.buffer[smiles1][smiles2][0]
    def compute_similarity(self, smiles1, smiles2, canonicalize=False):
        if isinstance(smiles1, (list, tuple)):
            return [self.compute_similarity(s1, smiles2, canonicalize=canonicalize) for s1 in smiles1]
        assert isinstance(smiles1, str), f"[TanimotoSimilarityScorer.compute_similarity] `smiles1` should be a string (or list of strings), but got {type(smiles1)}"
        if isinstance(smiles2, (list, tuple)):
            return [self.compute_similarity(smiles1, s2, canonicalize=canonicalize) for s2 in smiles2]
        assert isinstance(smiles2, str), f"[TanimotoSimilarityScorer.compute_similarity] `smiles2` should be a string (or list of strings), but got {type(smiles2)}"

        # Re-order SMILES if needed
        if smiles1 > smiles2:
            smiles1, smiles2 = smiles2, smiles1
        # Canonicalize SMILES if needed
        if canonicalize and self.buffer.get(smiles1, dict()).get(smiles2, None) is None:
            mol1 = Chem.MolFromSmiles(smiles1)
            if mol1 is not None:
                smiles1 = Chem.MolToSmiles(mol1, canonical=True)
            mol2 = Chem.MolFromSmiles(smiles2)
            if mol2 is not None:
                smiles2 = Chem.MolToSmiles(mol2, canonical=True)

        return self._get_similarity(smiles1=smiles1, smiles2=smiles2)
    def __getitem__(self, item):
        assert isinstance(item, tuple) and len(item) == 2, f"[TanimotoSimilarityScorer.__getitem__] `item` should be a tuple of two elements (smiles1, smiles2), but got {item}"
        smiles1, smiles2 = item
        assert isinstance(smiles1, str) and isinstance(smiles2, str), f"[TanimotoSimilarityScorer.__getitem__] Both elements of `item` should be strings (SMILES), but got {type(smiles1)} and {type(smiles2)}"
        return self.compute_similarity(smiles1=smiles1, smiles2=smiles2)


'''
CAText (Chemically Annotated Text) pipeline modules
'''
class CATextModule:
    def __init__(self, *args, **kwargs):
        pass
    def _check_data(self, data):
        """
        Check that the data (input/output of CAText modules) is in the expected format and valid
        Raise an error if the data is not valid
        :param data: [dict]
        """
        # Check if dict
        assert isinstance(data, dict), f"[CATextModule._check_data] type error: `data` should be a dict, but got {type(data)}"
        # Check dict keys & value types
        data_valid_keys = {
            "anchor": list,
            "sample": list,
        }
        for k in data.keys():
            assert k in data_valid_keys, f"[CATextModule._check_data] type error: `data` should only contain the following keys: {data_valid_keys}, but got {k}"
        for k in data_valid_keys:
            assert k in data, f"[CATextModule._check_data] type error: `data` should contain the following key: '{k}', but it is missing"
            assert isinstance(data[k], data_valid_keys[k]), f"[CATextModule._check_data] type error: `data['{k}']` should be of type {data_valid_keys[k]}, but got {type(data[k])}"

        # Check anchor/sample: 'text' & 'label' keys
        for data_key in ["anchor", "sample"]:
            for text_object in data[data_key]:
                assert isinstance(text_object, dict), f"[CATextModule._check_data] {data_key} error: each {data_key} should be a dict, but got {type(text_object)}"
                # text
                assert "text" in text_object, f"[CATextModule._check_data] {data_key} error: each {data_key} should contain a 'text' key, but it is missing"
                assert isinstance(text_object["text"], list), f"[CATextModule._check_data] {data_key} error: each {data_key}'s 'text' should be a list, but got {type(text_object['text'])}"
                for text in text_object["text"]:
                    assert isinstance(text, str), f"[CATextModule._check_data] {data_key} error: each {data_key}'s 'text' should be a list of strings, but got an element of type {type(text)}"
                # label
                assert "label" in text_object, f"[CATextModule._check_data] {data_key} error: each {data_key} should contain a 'label' key, but it is missing"
                assert isinstance(text_object["label"], list), f"[CATextModule._check_data] {data_key} error: each {data_key}'s 'label' should be a list, but got {type(text_object['label'])}"
                for label in text_object["label"]:
                    assert label in ["text", "chemical", "smiles"], f"[CATextModule._check_data] {data_key} error: each {data_key}'s labels should be one of ['text', 'chemical', 'smiles'], but got {label}"
                # text/label length
                assert len(text_object["text"]) == len(text_object["label"]), f"[CATextModule._check_data] {data_key} error: each {data_key}'s 'text' and 'label' lists should have the same length, but got {len(text_object['text'])} and {len(text_object['label'])}"
    def __call__(self, *args, **kwargs):
        raise NotImplementedError("This method should be implemented by subclasses")
# First module:
class CATextSampler(CATextModule):
    def __init__(
        self,
        paths,
        sampling_per_anchor=1000,
        sampling_method="random",
        sampling_kwargs=None,
        allow_duplicates=False,
        tokenizer=None,
        keep_in_memory=True, # important to keep True (huge speedup if enough RAM available)
        cache_dir=None, # not used now
    ):
        super().__init__()

        # Set attributes
        self.paths = self._validate_paths(paths)
        assert isinstance(sampling_per_anchor, int) and sampling_per_anchor > 0, "[CATextSampler.__init__] `sampling_per_anchor` should be a positive integer"
        self.sampling_per_anchor = sampling_per_anchor
        valid_sampling_methods = ["random"]
        assert sampling_method in valid_sampling_methods, f"[CATextSampler.__init__] `sampling_method` should be one of {valid_sampling_methods}, but got {sampling_method}"
        self.sampling_method = sampling_method
        if sampling_kwargs is None:
            self.sampling_kwargs = dict()
        else:
            assert isinstance(sampling_kwargs, dict), f"[CATextSampler.__init__] `sampling_kwargs` should be a dict, but got {type(sampling_kwargs)}"
            self.sampling_kwargs = sampling_kwargs
        assert isinstance(allow_duplicates, bool), f"[CATextSampler.__init__] `allow_duplicates` should be a boolean, but got {type(allow_duplicates)}"
        self.allow_duplicates = allow_duplicates
        self.tokenizer = tokenizer # not supported yet
        assert isinstance(keep_in_memory, bool), f"[CATextSampler.__init__] `keep_in_memory` should be a boolean, but got {type(keep_in_memory)}"
        self.keep_in_memory = keep_in_memory
        assert cache_dir is None or (isinstance(cache_dir, str) and os.path.isdir(cache_dir)), f"[CATextSampler.__init__] `cache_dir` should be None or a valid directory path, but got {cache_dir}"

        # Check self.sampling_kwargs (could be added in future: min_chemicals & max_chemicals
        for k in ['min_smiles', 'max_smiles', 'min_tokens', 'max_tokens', 'min_chars', 'max_chars', 'min_chars_annotated', 'max_chars_annotated']:
            if k in self.sampling_kwargs:
                assert isinstance(self.sampling_kwargs[k], int) and self.sampling_kwargs[k] >= 0, f"[CATextSampler.__init__] If specified, `sampling_kwargs['{k}']` should be a non-negative integer, but got {self.sampling_kwargs[k]}"

        # Load data
        self._load_data()
        pass
    def _validate_paths(self, paths):
        if isinstance(paths, dict):
            assert "anchor" in paths, "[CATextSampler._validate_paths] If `paths` is a dict, it must contain an 'anchor' key"
            assert "sample" in paths, "[CATextSampler._validate_paths] If `paths` is a dict, it must contain a 'sample' key"
            for k in paths.keys():
                assert k in ["anchor", "sample"], f"[CATextSampler._validate_paths] If `paths` is a dict, it should not contain a '{k}' key"
        else:
            raise ValueError(f"[CATextSampler._validate_paths] `paths` should be a dict, but got {type(paths)}")

        # At this stage, paths should be a dict containing 'anchor' and 'sample' keys at least
        if isinstance(paths["anchor"], str):
            paths["anchor"] = [paths["anchor"]]
        if isinstance(paths["sample"], str):
            paths["sample"] = [paths["sample"]]
        assert isinstance(paths["anchor"], list), f"[CATextSampler._validate_paths] `paths['anchor']` should be a list, but got {type(paths['anchor'])}"
        assert isinstance(paths["sample"], list), f"[CATextSampler._validate_paths] `paths['sample']` should be a list, but got {type(paths['sample'])}"
        assert len(paths["anchor"]) > 0, "[CATextSampler._validate_paths] `paths['anchor']` should not be empty"
        assert len(paths["sample"]) > 0, "[CATextSampler._validate_paths] `paths['sample']` should not be empty"
        for i in range(len(paths["anchor"])):
            paths["anchor"][i] = os.path.abspath(paths["anchor"][i])
            assert os.path.isdir(paths["anchor"][i]), f"[CATextSampler._validate_paths] Each path in `paths['anchor']` should be a directory, but got {paths['anchor'][i]}"
        for i in range(len(paths["sample"])):
            paths["sample"][i] = os.path.abspath(paths["sample"][i])
            assert os.path.isdir(paths["sample"][i]), f"[CATextSampler._validate_paths] Each path in `paths['sample']` should be a directory, but got {paths['sample'][i]}"
        return paths
    def _filter_dataset(self, dataset):
        if 'min_smiles' in self.sampling_kwargs:
            assert self.keep_in_memory is True, f"[CATextSampler._filter_dataset] Filtering is only supported when `keep_in_memory` is True for the moment, but got keep_in_memory={self.keep_in_memory}"
            dataset = dataset.filter(
                lambda x: x['text_annotated_v1_smiles_count'] >= self.sampling_kwargs['min_smiles'],
                keep_in_memory=self.keep_in_memory,
            )
        if 'max_smiles' in self.sampling_kwargs:
            assert self.keep_in_memory is True, f"[CATextSampler._filter_dataset] Filtering is only supported when `keep_in_memory` is True for the moment, but got keep_in_memory={self.keep_in_memory}"
            dataset = dataset.filter(
                lambda x: x['text_annotated_v1_smiles_count'] <= self.sampling_kwargs['max_smiles'],
                keep_in_memory=self.keep_in_memory,
            )
        if 'min_tokens' in self.sampling_kwargs:
            assert self.keep_in_memory is True, f"[CATextSampler._filter_dataset] Filtering is only supported when `keep_in_memory` is True for the moment, but got keep_in_memory={self.keep_in_memory}"
            dataset = dataset.filter(
                lambda x: x['text_annotated_v1_token_count'] >= self.sampling_kwargs['min_tokens'],
                keep_in_memory=self.keep_in_memory,
            )
        if 'max_tokens' in self.sampling_kwargs:
            assert self.keep_in_memory is True, f"[CATextSampler._filter_dataset] Filtering is only supported when `keep_in_memory` is True for the moment, but got keep_in_memory={self.keep_in_memory}"
            dataset = dataset.filter(
                lambda x: x['text_annotated_v1_token_count'] <= self.sampling_kwargs['max_tokens'],
                keep_in_memory=self.keep_in_memory,
            )
        if 'min_chars' in self.sampling_kwargs:
            assert self.keep_in_memory is True, f"[CATextSampler._filter_dataset] Filtering is only supported when `keep_in_memory` is True for the moment, but got keep_in_memory={self.keep_in_memory}"
            dataset = dataset.filter(
                lambda x: len(x['text']) >= self.sampling_kwargs['min_chars'],
                keep_in_memory=self.keep_in_memory,
            )
        if 'max_chars' in self.sampling_kwargs:
            assert self.keep_in_memory is True, f"[CATextSampler._filter_dataset] Filtering is only supported when `keep_in_memory` is True for the moment, but got keep_in_memory={self.keep_in_memory}"
            dataset = dataset.filter(
                lambda x: len(x['text']) <= self.sampling_kwargs['max_chars'],
                keep_in_memory=self.keep_in_memory,
            )
        if 'min_chars_annotated' in self.sampling_kwargs:
            assert self.keep_in_memory is True, f"[CATextSampler._filter_dataset] Filtering is only supported when `keep_in_memory` is True for the moment, but got keep_in_memory={self.keep_in_memory}"
            dataset = dataset.filter(
                lambda x: len(x['text_annotated_v1']) >= self.sampling_kwargs['min_chars_annotated'],
                keep_in_memory=self.keep_in_memory,
            )
        if 'max_chars_annotated' in self.sampling_kwargs:
            assert self.keep_in_memory is True, f"[CATextSampler._filter_dataset] Filtering is only supported when `keep_in_memory` is True for the moment, but got keep_in_memory={self.keep_in_memory}"
            dataset = dataset.filter(
                lambda x: len(x['text_annotated_v1']) <= self.sampling_kwargs['max_chars_annotated'],
                keep_in_memory=self.keep_in_memory,
            )
        return dataset
    def _load_data(self):
        loaded_datasets = {p: self._filter_dataset(load_from_disk(p, keep_in_memory=self.keep_in_memory)) for p in set(self.paths["anchor"] + self.paths["sample"])}
        self.datasets = {
            "anchor": [{"dataset": loaded_datasets[p]} for p in self.paths["anchor"]],
            "sample": [{"dataset": loaded_datasets[p]} for p in self.paths["sample"]],
        }

        # Should be common columns: 'text', 'n_duplicates', 'chemicals_positions', 'n_chemicals', 'text_annotated_v1', 'text_annotated_v1_smiles_count', 'text_annotated_v1_token_count'
        mandatory_columns = ['text', 'chemicals_positions', 'text_annotated_v1', 'text_annotated_v1_smiles_count', 'text_annotated_v1_token_count']
        for i in range(len(self.datasets["anchor"])):
            self.datasets["anchor"][i]["size"] = len(self.datasets["anchor"][i]["dataset"])
            for col in mandatory_columns:
                assert col in self.datasets["anchor"][i]["dataset"].column_names, f"[CATextSampler._load_data] Each anchor dataset should contain the '{col}' column, but dataset at {self.paths['anchor'][i]} does not"
        for i in range(len(self.datasets["sample"])):
            self.datasets["sample"][i]["size"] = len(self.datasets["sample"][i]["dataset"])
            for col in mandatory_columns:
                assert col in self.datasets["sample"][i]["dataset"].column_names, f"[CATextSampler._load_data] Each sample dataset should contain the '{col}' column, but dataset at {self.paths['sample'][i]} does not"
    def _sample_ids_generator(self, split="sample", allow_duplicates=False):
        # n_ids removed from the function parameters since it is a generator now
        assert split in self.datasets.keys(), f"[CATextSampler._sample_ids_generator] `split` should be one of {list(self.datasets.keys())}, but got {split}"
        assert isinstance(allow_duplicates, bool), f"[CATextSampler._sample_ids_generator] `allow_duplicates` should be a boolean, but got {type(allow_duplicates)}"

        dataset_num_per_dataset = [d["size"] for d in self.datasets[split]]
        dataset_num_samples = sum(dataset_num_per_dataset)

        sampled_random_ids = []
        while True: # Could be used if all samples are valids: len(sampled_random_ids) < n_ids
            assert len(sampled_random_ids) < dataset_num_samples, f"[CATextSampler._sample_ids_generator] All possible random ids have been sampled, you can set `allow_duplicates=True` for example"
            new_random_id = None
            if self.sampling_method == "random":
                random_flat_id = random.randint(0, dataset_num_samples - 1)
                for i in range(len(dataset_num_per_dataset)):
                    if random_flat_id < dataset_num_per_dataset[i]:
                        new_random_id = (i, random_flat_id)
                        break
                    else:
                        random_flat_id -= dataset_num_per_dataset[i]
            else:
                raise ValueError(f"[CATextSampler._sample_ids_generator] Unsupported sampling method: {self.sampling_method}")
            assert new_random_id is not None, "[CATextSampler._sample_ids_generator] Failed to sample a new random id -> check the code"
            if allow_duplicates is False:
                if new_random_id in sampled_random_ids:
                    continue
            sampled_random_ids.append(new_random_id)
            yield new_random_id
    def _sample_texts_generator(self, split="sample", allow_duplicates=False, preload_data=True):
        assert split in self.datasets.keys(), f"[CATextSampler._sample_texts_generator] `split` should be one of {list(self.datasets.keys())}, but got {split}"
        assert isinstance(allow_duplicates, bool), f"[CATextSampler._sample_texts_generator] `allow_duplicates` should be a boolean, but got {type(allow_duplicates)}"
        if preload_data is True:
            if split == "anchor":
                preload_data = 1
            elif split == "sample":
                preload_data = self.sampling_per_anchor
            else:
                raise ValueError(f"[CATextSampler._sample_texts_generator] Unsupported split: {split} -> should not happen at this stage, check the code")
        if preload_data is False:
            preload_data = 0
        assert isinstance(preload_data, int) and preload_data >= 0, f"[CATextSampler._sample_texts_generator] `preload_data` should be a non-negative integer or a boolean, but got {preload_data}"
        # assert isinstance(preload_keep_order, bool), f"[CATextSampler._sample_texts_generator] `preload_keep_order` should be a boolean, but got {type(preload_keep_order)}"

        # Create a generator of random ids to sample texts
        id_generator = self._sample_ids_generator(split=split, allow_duplicates=allow_duplicates)

        if preload_data == 0:
            for random_id in id_generator:
                try:
                    text_sample = self._parse_row(self.datasets[split][random_id[0]]["dataset"][random_id[1]])
                    yield text_sample
                except Exception as e:
                    # Temporary fix:
                    # hardcoded to skip and avoid issues with some samples that can't be split and tagged in a deterministic manner (less than 1%)
                    pass
            raise StopIteration("All possible random ids have been sampled, you can set `allow_duplicates=True` for example")
        else:
            while True:
                # Get random ids
                random_ids = []
                random_ids_by_dataset = dict()
                for _ in range(preload_data):
                    random_id = next(id_generator)
                    random_ids.append(random_id)
                    random_ids_by_dataset.setdefault(random_id[0], []).append(random_id[1])
                # Preload texts
                preloaded_texts = dict()
                for dataset_idx, dataset_random_ids in random_ids_by_dataset.items():
                    preloaded_texts[dataset_idx] = {k: v for k, v in zip(dataset_random_ids, self.datasets[split][dataset_idx]['dataset'].select(dataset_random_ids).to_list())}
                # Yield texts
                for random_id in random_ids:
                    try:
                        text_sample = self._parse_row(preloaded_texts[random_id[0]][random_id[1]])
                        yield text_sample
                    except Exception as e:
                        # Temporary fix:
                        # hardcoded to skip and avoid issues with some samples that can't be split and tagged in a deterministic manner (less than 1%)
                        pass
    def _sample_texts(self, n_ids=None, split="sample", allow_duplicates=False):
        assert split in self.datasets.keys(), f"[CATextSampler._sample_texts] `split` should be one of {list(self.datasets.keys())}, but got {split}"
        assert isinstance(allow_duplicates, bool), f"[CATextSampler._sample_texts] `allow_duplicates` should be a boolean, but got {type(allow_duplicates)}"
        if n_ids is None:
            if split == "anchor":
                n_ids = 1
            elif split == "sample":
                n_ids = self.sampling_per_anchor
            else:
                raise ValueError(f"[CATextSampler._sample_texts] Unsupported split: {split} -> should not happen at this stage, check the code")
        assert isinstance(n_ids, int) and n_ids > 0, f"[CATextSampler._sample_texts] `n_ids` should be a positive integer, but got {n_ids}"

        dataset_num_per_dataset = [d["size"] for d in self.datasets[split]]
        dataset_num_samples = sum(dataset_num_per_dataset)
        assert dataset_num_samples > n_ids, f"[CATextSampler._sample_texts] The total size of '{split}' datasets should be greater than `n_ids` to avoid duplicates"

        # Create a generator of random texts
        text_generator = self._sample_texts_generator(split=split, allow_duplicates=allow_duplicates)

        # Sample random texts
        sampled_texts = []
        for _ in range(n_ids):
            sampled_texts.append(next(text_generator))

        return sampled_texts
    def _parse_row(self, row):
        """
        Temporary function
        :param row: [dict]
        """

        # Note: originally, text_annotated undergo these processing steps:
        # text_annotated = text_annotated.replace('\n', ' ').strip()
        # text_annotated = re.sub(r'\s+', ' ', text_annotated)
        #
        # Standard columns list:
        # selected_columns = ['text', 'chemicals_positions', 'text_annotated_v1', 'text_annotated_v1_smiles_count', 'text_annotated_v1_token_count']

        text = row["text"].replace('\n', ' ') # global replace \n
        text_splits = []
        text_labels = []
        chemicals_positions = json.loads(row["chemicals_positions"])
        if len(chemicals_positions) > 0:
            current_pos = 0
            for start, end in chemicals_positions:
                # Process new text split
                new_text_split = text[current_pos:start]
                if current_pos == 0:
                    new_text_split = new_text_split.lstrip() # global lstrip
                new_text_split = re.sub(r'\s+', ' ', new_text_split) # replace \s+
                if text_splits and text_splits[-1][-1] == ' ' and new_text_split and new_text_split[0] == ' ':
                    new_text_split = new_text_split.lstrip() # replace \s+
                if len(new_text_split) != 0:
                    # Only add if the split is not empty
                    text_splits.append(new_text_split)
                    text_labels.append("text")
                # Process new chemical split
                new_chemical_split = text[start:end]
                if current_pos == 0 and start == 0:
                    new_chemical_split = new_chemical_split.lstrip() # global lstrip
                new_chemical_split = re.sub(r'\s+', ' ', new_chemical_split) # replace \s+
                if text_splits and text_splits[-1][-1] == ' ' and new_chemical_split and new_chemical_split[0] == ' ':
                    new_chemical_split = new_chemical_split.lstrip() # replace \s+
                text_splits.append(new_chemical_split)
                text_labels.append("chemical")
                current_pos = end
            # add the last text split
            new_text_split = text[current_pos:]
            if current_pos == 0:
                new_text_split = new_text_split.lstrip() # global lstrip
            new_text_split = re.sub(r'\s+', ' ', new_text_split) # replace \s+
            if text_splits and text_splits[-1][-1] == ' ' and new_text_split and new_text_split[0] == ' ':
                new_text_split = new_text_split.lstrip() # replace \s+
            if len(new_text_split) != 0:
                # Only add if the split is not empty
                text_splits.append(new_text_split)
                text_labels.append("text")
            # rstrip the last text split
            text_splits[-1] = text_splits[-1].rstrip() # global rstrip
        else:
            # This else could be removed in reality, but it is kept for clarity to explain what happens
            text_splits.append(re.sub(r'\s+', ' ', text).strip())
            text_labels.append("text")

        # Now, add the SMILES in text_splits
        text_annotated = row["text_annotated_v1"]
        text_splits_annotated = []
        text_labels_annotated = []
        for i in range(len(text_splits)+1):
            # Note: an additional pass through the loop is needed after the last text split to parse the rest of the annotated text
            if i < len(text_splits):
                # No annotation before the current text split
                if text_annotated.startswith(text_splits[i]):
                    text_splits_annotated.append(text_splits[i])
                    text_labels_annotated.append(text_labels[i])
                    text_annotated = text_annotated[len(text_splits[i]):]
                    continue
                # Annotation found before the current text split
                pos_end_annotation = text_annotated.find(text_splits[i])
            else:
                # end of the text splits
                if len(text_annotated) == 0:
                    break # end of the annotated text, no need to parse further
                pos_end_annotation = len(text_annotated)
            # Internal checks to ensure the code works as expected (should never be triggered if the code is correct)
            assert pos_end_annotation != -1, f"[CATextSampler._parse_row] Annotation parsing error: failed to find the text split in the annotated text -> check the code"
            # Add the new split
            new_smiles_split = text_annotated[:pos_end_annotation]
            if text_labels_annotated[-1] == "chemical":
                # Normal case
                text_splits_annotated.append(new_smiles_split)
                text_labels_annotated.append("smiles")
            else:
                # Handle edge cases when annotations can be confused with text splits (example: the text split is ' ', so it is hard to know where it is from)
                # Global condition: any annotation ('smiles') should be directly after a chemical split ('chemical')
                assert len(text_labels_annotated) >=2, f"[CATextSampler._parse_row] Annotation parsing error: an annotation was not directly after a chemical (1) -> check the code"
                if text_labels_annotated[-1] == "text" and text_labels_annotated[-2] == "chemical":
                    # case 1: the text was detected after the chemical [chemical-text-annotation] instead of [chemical-annotation-text]
                    assert new_smiles_split.endswith(text_splits_annotated[-1]), f"[CATextSampler._parse_row] Annotation parsing error: an annotation was not directly after a chemical (2) -> check the code"
                    new_smiles_split = text_splits_annotated[-1] + new_smiles_split[:-len(text_splits_annotated[-1])]
                    text_splits_annotated = text_splits_annotated[:-1] + [new_smiles_split] + text_splits_annotated[-1:]
                    text_labels_annotated = text_labels_annotated[:-1] + ["smiles"] + text_labels_annotated[-1:]
                elif text_labels_annotated[-1] == "text" and text_labels_annotated[-2] == "smiles":
                    # case 2: the text was detected inside the annotation [chemical-annotation-text-annotation] instead of [chemical-annotation-text]
                    assert new_smiles_split.endswith(text_splits_annotated[-1]), f"[CATextSampler._parse_row] Annotation parsing error: an annotation was not directly after a chemical (3) -> check the code"
                    text_splits_annotated[-2] = text_splits_annotated[-2] + text_splits_annotated[-1] + new_smiles_split[:-len(text_splits_annotated[-1])]
            # Add the current text split
            if i < len(text_splits):
                text_splits_annotated.append(text_splits[i])
                text_labels_annotated.append(text_labels[i])
                text_annotated = text_annotated[pos_end_annotation + len(text_splits[i]):]
            else:
                text_annotated = text_annotated[pos_end_annotation:]

        assert len(text_annotated) == 0, f"[CATextSampler._parse_row] Annotation parsing error: some annotated text was not parsed at the end of the process -> check the code"
        # Notes:
        # - 'n_duplicates' & 'text_annotated_v1_token_count' not kept here
        # - 'text' & 'chemicals_positions' can't be exactly reconstructed from the splits (because text spacing is processed to remove line returns, leading/trailing spaces and multiple spaces)
        # - 'text_annotated_v1' & 'n_chemicals' & 'text_annotated_v1_smiles_count' can be exactly reconstructed from the splits (check code below)
        # Guide:
        # - To rebuild the text without annotations: concatenate splits with labels 'text' or 'chemical'
        # - To rebuild the text with annotations: concatenate splits with labels 'text', 'chemical' or 'smiles'
        # - To count the number of chemicals: count the number of splits with label 'chemical
        assert row["text_annotated_v1"] == ''.join(text_splits_annotated), f"[CATextSampler._parse_row] Annotation parsing error: the concatenation of the annotated splits does not match the original annotated text -> check the code"
        assert row["n_chemicals"] == len([label for label in text_labels_annotated if label == "chemical"]), f"[CATextSampler._parse_row] Annotation parsing error: the number of chemicals does not match the count of chemical splits -> check the code"
        # Note: row["text_annotated_v1_smiles_count"] >= ...
        # - In principle, these two numbers should be equal. However, there is some special edge cases that break that equality:
        # -> If an annotation is composed of spaces for example, then it will not be recovered here so the second number could be lower than row["text_annotated_v1_smiles_count"]
        assert row["text_annotated_v1_smiles_count"] >= len([label for label in text_labels_annotated if label == "smiles"]), f"[CATextSampler._parse_row] Annotation parsing error: the number of SMILES does not match the count of SMILES splits -> check the code"

        row_parsed = {
            'text': text_splits_annotated,
            'label': text_labels_annotated,
        }
        return row_parsed
    def __call__(self, *args, **kwargs):
        # Sample texts
        text_anchor = self._sample_texts(n_ids=1, split="anchor", allow_duplicates=self.allow_duplicates)
        text_samples = self._sample_texts(n_ids=self.sampling_per_anchor, split="sample", allow_duplicates=self.allow_duplicates)
        return {'anchor': text_anchor, 'sample': text_samples}
# Intermediate module:
class CATextChunker(CATextModule):
    # Note: do not use CATextChunker after CATextScorer
    def __init__(
        self,
        chunking_method="sentence_maximize",
        chunk_min_chars=1024,
        chunk_max_chars=2048,
        split='sample', # 'sample', 'anchor' or ['sample', 'anchor']
        chunking_kwargs=None,
        max_chunks=None, # maximum number of chunks returned
    ):
        # Check chunking_method
        if chunking_method in ["sentence_minimize", "sentence_maximize"]:
            self.chunking_method = chunking_method
        else:
            raise ValueError(f"[CATextChunker.__init__] Unsupported chunking method: {chunking_method}")

        # Check chunk_min_chars and chunk_max_chars
        assert isinstance(chunk_min_chars, int) and chunk_min_chars > 0, f"[CATextChunker.__init__] `chunk_min_chars` should be a positive integer, but got {chunk_min_chars}"
        assert isinstance(chunk_max_chars, int) and chunk_max_chars > 0, f"[CATextChunker.__init__] `chunk_max_chars` should be a positive integer, but got {chunk_max_chars}"
        assert chunk_min_chars <= chunk_max_chars, f"[CATextChunker.__init__] `chunk_min_chars` should be less than or equal to `chunk_max_chars`, but got chunk_min_chars={chunk_min_chars} and chunk_max_chars={chunk_max_chars}"
        self.chunk_min_chars = chunk_min_chars
        self.chunk_max_chars = chunk_max_chars

        # Check split
        if isinstance(split, str):
            split = [split]
        assert isinstance(split, list) and all(s in ["sample", "anchor"] for s in split), f"[CATextChunker.__init__] `split` should be a string or a list of strings among ['sample', 'anchor'], but got {split}"
        self.split = split

        # Check chunking_kwargs
        if chunking_kwargs is None:
            chunking_kwargs = dict()
        assert isinstance(chunking_kwargs, dict), f"[CATextChunker.__init__] `chunking_kwargs` should be a dict, but got {type(chunking_kwargs)}"
        self.chunking_kwargs = chunking_kwargs

        # Check max_chunks
        assert max_chunks is None or (isinstance(max_chunks, int) and max_chunks > 0), f"[CATextChunker.__init__] `max_chunks` should be a positive integer or None, but got {max_chunks}"
        self.max_chunks = max_chunks
    def _chunk_text(self, data, split='sample'):
        data_split = data[split]
        new_data_split = []
        for text_id in range(len(data_split)): # every text sample of the split
            data_text = data_split[text_id]
            assert sorted(data_text.keys()) == ["label", "text"], f"[CATextChunker._chunk_text] `data_text` should be a dict containing 'text' and 'label' keys, but got {data_text.keys()} -> CATextChunker should be used before CATextScorer and not contain weird keys for the moment"
            if self.chunking_method in ["sentence_minimize", "sentence_maximize"]:
                # Split the text by '. ' and build sentences
                new_sentences = []
                new_sentence = {'text': [], 'label': [], 'len': 0}
                for t, l in zip(data_text['text'], data_text['label']):
                    if l in ["chemical", "smiles"]:
                        new_sentence['text'].append(t)
                        new_sentence['label'].append(l)
                        new_sentence['len'] += len(t)
                    elif l == "text":
                        split_sep = '. '
                        new_text_split = t.split(split_sep)
                        new_text_split = [s + (split_sep if i < len(new_text_split)-1 else '') for i, s in enumerate(new_text_split)] # add the '. ' back to all splits except the last one
                        for s in new_text_split[:-1]:
                            # End of the current sentence
                            new_sentence['text'].append(s)
                            new_sentence['label'].append(l)
                            new_sentence['len'] += len(s)
                            new_sentences.append(new_sentence)
                            new_sentence = {'text': [], 'label': [], 'len': 0}
                        # Last split
                        new_sentence['text'].append(new_text_split[-1])
                        new_sentence['label'].append(l)
                        new_sentence['len'] += len(new_text_split[-1])
                    else:
                        raise ValueError(f"[CATextChunker._chunk_text] Unsupported label: {l} -> check the code")
                # Add the last sentence if it is not empty
                if new_sentence['len'] > 0:
                    new_sentences.append(new_sentence)
                    del new_sentence
                # Now split the sentences into chunks of the right size (and add it into new_data_split)
                current_chunk = {'text': [], 'label': []}
                current_chunk_length = 0
                for sentence in new_sentences:
                    # Algorithm could be improved here FIXME
                    if current_chunk_length > self.chunk_max_chars:
                        # Discard chunk FIXME (could be improved by removing the first sentences)
                        current_chunk = {'text': [], 'label': []}
                        current_chunk_length = 0
                    if current_chunk_length < self.chunk_min_chars:
                        current_chunk['text'] += sentence['text']
                        current_chunk['label'] += sentence['label']
                        current_chunk_length += sentence['len']
                        continue
                    # At this stage, chunk_min_chars <= current_chunk_length <= chunk_max_chars, and the sentence was not added to the current chunk yet
                    if self.chunking_method == 'sentence_minimize': # minimize the size of a chunk
                        # Add the current chunk and create a new one with the current sentence
                        new_data_split.append(current_chunk)
                        current_chunk = {'text': sentence['text'], 'label': sentence['label']}
                        current_chunk_length = sentence['len']
                        continue
                    elif self.chunking_method == 'sentence_maximize':
                        potential_chunk_length = current_chunk_length + sentence['len']
                        if potential_chunk_length > self.chunk_max_chars:
                            # Add the current chunk and create a new one with the current sentence
                            new_data_split.append(current_chunk)
                            current_chunk = {'text': sentence['text'], 'label': sentence['label']}
                            current_chunk_length = sentence['len']
                            continue
                        else:
                            # Add the sentence to the current chunk
                            current_chunk['text'] += sentence['text']
                            current_chunk['label'] += sentence['label']
                            current_chunk_length = potential_chunk_length
                            continue
                    else:
                        raise ValueError(f"[CATextChunker._chunk_text] Unsupported chunking method: {self.chunking_method}")
                    raise Exception(f"[CATextChunker._chunk_text] Unexpected error: reached the end of the loop without adding the sentence to the current chunk or creating a new chunk -> check the code")
                if self.chunk_min_chars <= current_chunk_length <= self.chunk_max_chars:
                    # Add last chunk
                    new_data_split.append(current_chunk)
            else:
                raise ValueError(f"[CATextChunker._chunk_text] Unsupported chunking method: {self.chunking_method}")
        data[split] = new_data_split
        return data
    def __call__(self, data, *args, **kwargs):
        # Check data
        self._check_data(data)

        # Chunk texts
        for split in self.split: # every required split
            data = self._chunk_text(data, split=split)

        if self.max_chunks is not None:
            for split in self.split:
                data_split = data[split]
                if len(data_split) > self.max_chunks:
                    # Randomly select (without replacement)
                    data[split] = random.sample(data_split, self.max_chunks)
        return data
class CATextAnchorSmilesSelector(CATextModule):
    # Goal: replace the anchor by a single SMILES selected among the SMILES present in the sample texts
    def __init__(
        self,
        smiles_validity_func=None,
        smiles_min_chars=None,
        smiles_max_chars=None,
        selection="random", # "random" or "most_frequent" or "least_frequent"
    ):
        # Check smiles_validity_func
        if smiles_validity_func is None:
            smiles_validity_func = lambda x: True
        self.smiles_validity_func = smiles_validity_func
        # Test smiles_validity_func
        assert isinstance(self.smiles_validity_func("CO"), bool), f"[CATextAnchorSmilesSelector.__init__] `smiles_validity_func` should be a function that takes a SMILES string as input and returns a boolean, but got {type(self.smiles_validity_func('CO'))} when testing with the 'CO' SMILES string"

        assert smiles_min_chars is None or (isinstance(smiles_min_chars, int) and smiles_min_chars > 0), f"[CATextAnchorSmilesSelector.__init__] `smiles_min_chars` should be None or a positive integer, but got {smiles_min_chars}"
        assert smiles_max_chars is None or (isinstance(smiles_max_chars, int) and smiles_max_chars > 0), f"[CATextAnchorSmilesSelector.__init__] `smiles_max_chars` should be None or a positive integer, but got {smiles_max_chars}"
        if smiles_min_chars is not None and smiles_max_chars is not None:
            assert smiles_min_chars <= smiles_max_chars, f"[CATextAnchorSmilesSelector.__init__] `smiles_min_chars` should be less than or equal to `smiles_max_chars`, but got smiles_min_chars={smiles_min_chars} and smiles_max_chars={smiles_max_chars}"
        self.smiles_min_chars = smiles_min_chars
        self.smiles_max_chars = smiles_max_chars

        assert selection in ["random", "most_frequent", "least_frequent"], f"[CATextAnchorSmilesSelector.__init__] `selection` should be one of ['random', 'most_frequent', 'least_frequent'], but got {selection}"
        self.selection = selection

        # Build global smiles validity function
        self.internal_smiles_validity_func = lambda s: self.smiles_validity_func(s) and (self.smiles_min_chars is None or len(s) >= self.smiles_min_chars) and (self.smiles_max_chars is None or len(s) <= self.smiles_max_chars)
    def _count_smiles(self, data, split='sample'):
        data_split = data[split]
        smiles_counter = collections.Counter()
        smiles = [s.strip() for text in data_split for s, l in zip(text['text'], text['label']) if l == "smiles"]
        smiles_counter.update(smiles)
        # print(smiles_counter.most_common(20))
        smiles_list = sorted([(k, v) for k ,v in smiles_counter.items()], key=lambda x: x[1], reverse=True)
        return smiles_list
    def _select_smiles(self, smiles_list):
        if len(smiles_list) == 0:
            return None
        assert all(len(s)==2 for s in smiles_list), f"[CATextAnchorSmilesSelector._select_smiles] `smiles_list` should be a list of tuples (smiles, count)"
        assert all(isinstance(s[0], str) and isinstance(s[1], int) for s in smiles_list), f"[CATextAnchorSmilesSelector._select_smiles] `smiles_list` should be a list of tuples (smiles, count) where smiles is a string and count is an integer"
        if self.selection == "random":
            valid_smiles_list = [s for s in smiles_list if self.internal_smiles_validity_func(s[0])]
            if len(valid_smiles_list) == 0:
                return None
            selected_smiles = random.sample(valid_smiles_list, 1)[0][0]
            return selected_smiles
        elif self.selection == "most_frequent":
            smiles_list = sorted(smiles_list, key=lambda x: x[1], reverse=True)
            for s in smiles_list:
                if self.internal_smiles_validity_func(s[0]):
                    return s[0]
            return None
        elif self.selection == "least_frequent":
            smiles_list = sorted(smiles_list, key=lambda x: x[1], reverse=False)
            for s in smiles_list:
                if self.internal_smiles_validity_func(s[0]):
                    return s[0]
            return None
        else:
            raise ValueError(f"[CATextAnchorSmilesSelector._select_smiles] Unsupported selection method: {self.selection}")
    def __call__(self, data, *args, **kwargs):
        # Check data
        self._check_data(data)

        # Count SMILES in the sample texts & select one to be the anchor
        smiles_list = self._count_smiles(data, split='sample')
        anchor_smiles = self._select_smiles(smiles_list)
        if anchor_smiles is None:
            return None

        # Replace the anchor text by the selected SMILES
        data['anchor'] = [{'text': [anchor_smiles.strip()], 'label': ['smiles']}]

        return data
class CATextFilter(CATextModule):
    def __init__(self):
        raise NotImplementedError("[CATextFilter] This module is not implemented yet, to filter the datasets use the `sampling_kwargs` parameter of the `CATextSampler` module. More complex filtering may be added here later if there is a need for it")
    def __call__(self, data, *args, **kwargs):
        # Check data
        self._check_data(data)
class CATextScorer(CATextModule):
    def __init__(
        self,
        similarity_method="tanimoto",
        anchor_smiles_exclude_func=None, # not implemented yet
        sample_smiles_exclude_func=None, # not implemented yet
    ):
        self.similarity_method = similarity_method

        # regex pattern for tanimoto_[avg/min/max]_[avg/min/max]:

        if similarity_method == "tanimoto":
            similarity_method = "tanimoto_avg_avg"
        if re.match(r"^tanimoto_(avg|max|min)$", similarity_method):
            similarity_method = similarity_method + f"_{similarity_method.split('_')[1]}"
        if re.match(r"^tanimoto_(avg|max|min)_(avg|max|min)$", similarity_method):
            self.similarity_method = similarity_method
            self.similarity_scorer = TanimotoSimilarityScorer()
        else:
            raise NotImplementedError(f"[CATextScorer.__init__] Similarity method '{similarity_method}' does not exist or is not implemented yet")

        self.anchor_smiles_exclude_func = anchor_smiles_exclude_func
        self.sample_smiles_exclude_func = sample_smiles_exclude_func
    def _add_similarity(self, data):
        if self.similarity_method.startswith("tanimoto"):
            # 1. Methods based on SMILES tanimoto similarity
            def _aggregation_similarity(x, agg_method, remove_none=True):
                """
                :param x: list of similarity scores to aggregate [list of float]
                :agg_method: method to aggregate similarity scores, should be one of "avg", "max" or "min" [str]
                :param remove_none: should be True unless the code is modified
                """
                if remove_none:
                    x = [s for s in x if s is not None]
                if len(x) == 0:
                    return None
                if agg_method == "avg":
                    return sum(x) / len(x)
                elif agg_method == "max":
                    return max(x)
                elif agg_method == "min":
                    return min(x)
                else:
                    raise ValueError(f"[CATextScorer._add_similarity] Unsupported aggregation method: {agg_method} -> check the code")
            agg_method1 = self.similarity_method.split("_")[1]
            agg_method2 = self.similarity_method.split("_")[2]
            for anchor in data['anchor']:
                anchor_smiles = [s.strip() for s, l in zip(anchor['text'], anchor['label']) if l == "smiles"]
                if self.anchor_smiles_exclude_func is not None:
                    raise NotImplementedError("[CATextScorer._add_similarity] The `anchor_smiles_exclude_func` parameter is not implemented yet, but it will be in the future if there is a need for it")
                for sample_id in range(len(data['sample'])):
                    sample = data['sample'][sample_id]
                    data['sample'][sample_id]['smiles_similarity'] = []
                    for t, l in zip(sample['text'], sample['label']):
                        if l == "smiles":
                            if self.sample_smiles_exclude_func is not None:
                                raise NotImplementedError("[CATextScorer._add_similarity] The `sample_smiles_exclude_func` parameter is not implemented yet, but it will be in the future if there is a need for it")
                            tanimoto_similarities = self.similarity_scorer.compute_similarity(smiles1=anchor_smiles, smiles2=t.strip(), canonicalize=False)
                            data['sample'][sample_id]['smiles_similarity'].append(_aggregation_similarity(x=tanimoto_similarities, agg_method=agg_method1, remove_none=True))
                        else:
                            data['sample'][sample_id]['smiles_similarity'].append(None)
                    data['sample'][sample_id]['global_score'] = _aggregation_similarity(x=data['sample'][sample_id]['smiles_similarity'], agg_method=agg_method2, remove_none=True)
        else:
            raise NotImplementedError(f"[CATextScorer._add_similarity] Similarity method '{self.similarity_method}' does not exist or is not implemented yet")

        return data
    def __call__(self, data, *args, **kwargs):
        # Check data
        self._check_data(data)
        assert len(data['anchor']) == 1, f"[CATextScorer.__call__] `data['anchor']` should contain exactly one text sample, but got {len(data['anchor'])} -> not supported yet, maybe in the future? The use case should be defined"

        # Add similarity scores to the data
        self._add_similarity(data)
        return data
# Last module:
class CATextPairBuilder(CATextModule):
    def __init__(
        self,
        n_positives=1,
        n_negatives=0,
        similarity_threshold_positive=None,
        similarity_threshold_negative=None,
        positive_is_higher=True,
        selection="best", # "best" or "random" or "best_random" (best positive, random negative) or "random_best" (random positive, best negative)
        smiles_annotation_anchor=True,
        smiles_annotation_sample=True,
    ):
        assert isinstance(n_positives, int) and n_positives >= 0, f"[CATextPairBuilder.__init__] `n_positives` should be a non-negative integer, but got {n_positives}"
        assert isinstance(n_negatives, int) and n_negatives >= 0, f"[CATextPairBuilder.__init__] `n_negatives` should be a non-negative integer, but got {n_negatives}"
        assert n_positives + n_negatives > 0, f"[CATextPairBuilder.__init__] At least one positive or negative pair should be sampled, but got n_positives={n_positives} and n_negatives={n_negatives}"
        self.n_positives = n_positives
        self.n_negatives = n_negatives
        if similarity_threshold_positive is not None:
            assert isinstance(similarity_threshold_positive, (int, float)), f"[CATextPairBuilder.__init__] `similarity_threshold_positive` should be a number, but got {type(similarity_threshold_positive)}"
        if similarity_threshold_negative is not None:
            assert isinstance(similarity_threshold_negative, (int, float)), f"[CATextPairBuilder.__init__] `similarity_threshold_negative` should be a number, but got {type(similarity_threshold_negative)}"
        self.similarity_threshold_positive = similarity_threshold_positive
        self.similarity_threshold_negative = similarity_threshold_negative
        assert isinstance(positive_is_higher, bool), f"[CATextPairBuilder.__init__] `positive_is_higher` should be a boolean, but got {type(positive_is_higher)}"
        self.positive_is_higher = positive_is_higher
        assert selection in ["best", "random", "best_random", "random_best"], f"[CATextPairBuilder.__init__] `selection` should be one of ['best', 'random', 'best_random', 'random_best'], but got {selection}"
        self.selection = selection
        assert isinstance(smiles_annotation_anchor, bool), f"[CATextPairBuilder.__init__] `smiles_annotation_anchor` should be a boolean, but got {type(smiles_annotation_anchor)}"
        assert isinstance(smiles_annotation_sample, bool), f"[CATextPairBuilder.__init__] `smiles_annotation_sample` should be a boolean, but got {type(smiles_annotation_sample)}"
        self.smiles_annotation_anchor = smiles_annotation_anchor
        self.smiles_annotation_sample = smiles_annotation_sample
    def _build_text(self, data_text, smiles_annotation):
        assert isinstance(data_text, dict) and 'text' in data_text.keys() and 'label' in data_text.keys(), f"[CATextPairBuilder._build_text] `data_text` should be a dict containing 'text' and 'label' keys, but got {data_text.keys()}"
        text_splits = [t for t, l in zip(data_text['text'], data_text['label']) if smiles_annotation or l != "smiles"]
        text = ''.join(text_splits)
        return text
    def _build_pairs(self, data):
        assert len(data['anchor']) == 1, f"[CATextPairBuilder._build_pairs] `data['anchor']` should contain exactly one text sample, but got {len(data['anchor'])} -> not supported yet, maybe in the future? The use case should be defined"
        assert 'global_score' in data['sample'][0].keys(), f"[CATextPairBuilder._build_pairs] `data['sample']` should contain the 'global_score', but it is not the case -> make sure to use CATextScorer before CATextPairBuilder"

        # Build pairs
        anchor = data['anchor'][0]
        samples = [s for s in data['sample'] if s['global_score'] is not None]
        # Reverse the global_score if needed (in order to always have the highest scores for the positives)
        if self.positive_is_higher is False:
            for sample_id in range(len(samples)):
                samples[sample_id]['global_score'] = -samples[sample_id]['global_score']
            self.similarity_threshold_positive = -self.similarity_threshold_positive if self.similarity_threshold_positive is not None else None
            self.similarity_threshold_negative = -self.similarity_threshold_negative if self.similarity_threshold_negative is not None else None
        # Filter samples by similarity thresholds if needed
        samples_potentially_positive = [s for s in samples if self.similarity_threshold_positive is None or s['global_score'] >= self.similarity_threshold_positive]
        samples_potentially_negative = [s for s in samples if self.similarity_threshold_negative is None or s['global_score'] <= self.similarity_threshold_negative]
        if len(samples_potentially_positive) < self.n_positives:
            return None
        if len(samples_potentially_negative) < self.n_negatives:
            return None
        # Sort samples by global_score (best first, worst last)
        samples_potentially_positive = sorted(samples_potentially_positive, key=lambda x: x['global_score'], reverse=True)
        samples_potentially_negative = sorted(samples_potentially_negative, key=lambda x: x['global_score'], reverse=False)
        # Select texts & build pairs
        if self.selection == "best":
            selected_positive_samples = samples_potentially_positive[:self.n_positives]
            selected_negative_samples = samples_potentially_negative[:self.n_negatives]
        elif self.selection == "random":
            assert self.similarity_threshold_positive is not None and self.similarity_threshold_negative is not None, f"[CATextPairBuilder.__init__] `similarity_threshold_positive` and `similarity_threshold_negative` should be defined when using the 'random' selection method, but got similarity_threshold_positive={self.similarity_threshold_positive} and similarity_threshold_negative={self.similarity_threshold_negative}"
            selected_positive_samples = random.sample(samples_potentially_positive, self.n_positives)
            selected_negative_samples = random.sample(samples_potentially_negative, self.n_negatives)
        elif self.selection == "best_random":
            assert self.similarity_threshold_negative is not None, f"[CATextPairBuilder.__init__] `similarity_threshold_negative` should be defined when using the 'best_random' selection method, but got similarity_threshold_negative={self.similarity_threshold_negative}"
            selected_positive_samples = samples_potentially_positive[:self.n_positives]
            selected_negative_samples = random.sample(samples_potentially_negative, self.n_negatives)
        elif self.selection == "random_best":
            assert self.similarity_threshold_positive is not None, f"[CATextPairBuilder.__init__] `similarity_threshold_positive` should be defined when using the 'random_best' selection method, but got similarity_threshold_positive={self.similarity_threshold_positive}"
            selected_positive_samples = random.sample(samples_potentially_positive, self.n_positives)
            selected_negative_samples = samples_potentially_negative[:self.n_negatives]
        else:
            raise ValueError(f"[CATextPairBuilder._build_pairs] Unsupported selection method: {self.selection}")
        pairs = {
            'anchor': self._build_text(anchor, smiles_annotation=self.smiles_annotation_anchor),
            'positive': [self._build_text(sample, smiles_annotation=self.smiles_annotation_sample) for sample in selected_positive_samples],
            'negative': [self._build_text(sample, smiles_annotation=self.smiles_annotation_sample) for sample in selected_negative_samples],
        }
        return pairs
    def __call__(self, data, *args, **kwargs):
        # Check data
        self._check_data(data)

        # Build pairs
        pairs = self._build_pairs(data)

        return pairs


class ContrastiveSMILESDataset:
    def __init__(
        self,
        paths,
        n_anchors=10_000,
        n_positives=1,
        n_negatives=2,
        # Sampler
        sampling_per_anchor=50,
        sampling_method="random",
        sampling_kwargs=None,
        # Chunker
        chunking_method="sentence_maximize",
        chunk_min_chars=512,
        chunk_max_chars=1024,
        max_chunks=None,
        # Anchor SMILES selector
        smiles_validity_func=None,
        smiles_min_chars=5,
        smiles_max_chars=None,
        smiles_selection="random",
        # Scorer
        similarity_method="tanimoto_max_max",
        # Pair builder
        pair_selection="best",
        similarity_threshold_positive=None,
        similarity_threshold_negative=None,
        smiles_annotation_anchor=True,
        smiles_annotation_sample=True,
        # Not used for the moment
        tokenizer=None,
    ):
        # Set attributes
        self.n_anchors = n_anchors
        self.n_positives = n_positives
        self.n_negatives = n_negatives

        # Create modules
        self.sampler = CATextSampler(
            paths=paths,
            sampling_per_anchor=sampling_per_anchor,
            sampling_method=sampling_method,
            sampling_kwargs=sampling_kwargs,
            allow_duplicates=False,
            tokenizer=tokenizer,
            keep_in_memory=False, # do not change (mmap is not sufficiently efficient here)
        )
        self.chunker = CATextChunker(
            chunking_method=chunking_method,
            chunk_min_chars=chunk_min_chars,
            chunk_max_chars=chunk_max_chars,
            split='sample', # do not change, we don't want to chunk the anchor text
            chunking_kwargs=None,
            max_chunks=max_chunks,
        )
        self.anchor_smiles_selector = CATextAnchorSmilesSelector(
            smiles_validity_func=smiles_validity_func,
            smiles_min_chars=smiles_min_chars,
            smiles_max_chars=smiles_max_chars,
            selection=smiles_selection,
        )
        self.scorer = CATextScorer(
            similarity_method=similarity_method,
        )
        self.pair_builder = CATextPairBuilder(
            n_positives=n_positives,
            n_negatives=n_negatives,
            similarity_threshold_positive=similarity_threshold_positive,
            similarity_threshold_negative=similarity_threshold_negative,
            positive_is_higher=True, # do not change if tanimoto is used
            selection=pair_selection,
            smiles_annotation_anchor=smiles_annotation_anchor,
            smiles_annotation_sample=smiles_annotation_sample,
        )
    def yield_row(self):
        n_yielded = 0
        while n_yielded < self.n_anchors:
            # 1. Sampler
            data = self.sampler()
            if data is None:
                continue
            # 2. Chunker
            data = self.chunker(data)
            if data is None:
                continue
            # 3. Anchor SMILES selector
            data = self.anchor_smiles_selector(data)
            if data is None:
                continue
            # 4. Scorer
            data = self.scorer(data)
            if data is None:
                continue
            # 5. Pair builder
            pairs = self.pair_builder(data)
            if pairs is None:
                continue

            row = {
                'anchor': pairs['anchor'],
                **{f'positive_{i+1}': pairs['positive'][i] for i in range(self.n_positives)},
                **{f'negative_{i+1}': pairs['negative'][i] for i in range(self.n_negatives)},
            }
            n_yielded += 1
            yield row
    def build_df(self, df_update_step=100, verbose=True):
        verbose_last_print = 0

        df_columns = ['anchor']
        for i in range(self.n_positives):
            df_columns.append(f'positive_{i+1}')
        for i in range(self.n_negatives):
            df_columns.append(f'negative_{i+1}')
        df = pd.DataFrame(columns=df_columns)

        time_start_df_build = time.time()
        row_cache = []
        for row in self.yield_row():
            row_cache.append(row)
            if len(row_cache) > df_update_step:
                # Add rows to the dataframe
                df = pd.concat([df, pd.DataFrame(row_cache)], ignore_index=True)
                row_cache = []

            if verbose and time.time() - verbose_last_print > 1:
                verbose_last_print = time.time()
                n_rows = len(df) + len(row_cache)
                n_rows_remaining = self.n_anchors - n_rows
                row_per_sec = n_rows / (time.time() - time_start_df_build)
                time_remaining = n_rows_remaining / row_per_sec if row_per_sec > 0 else 'unknown'
                print(f"\r[{n_rows}/{self.n_anchors}] {time_remaining:.0f} sec left ({time.time()-time_start_df_build:.2f} sec) | {row_per_sec:.2f} row/sec", end='')
        df = pd.concat([df, pd.DataFrame(row_cache)], ignore_index=True)
        df = df.reset_index(drop=True)

        total_time = time.time() - time_start_df_build
        if verbose and time.time() - verbose_last_print > 1:
            verbose_last_print = time.time()
            n_rows = len(df)
            row_per_sec = n_rows / total_time
            print(f"\r[{n_rows}/{self.n_anchors}] finished ({time.time() - time_start_df_build:.2f} sec) | {row_per_sec:.2f} row/sec")

        return df
def _parallel_ContrastiveSMILESDataset(queue, process_id, seed=None, **kwargs):
    if seed is not None:
        random.seed(seed + process_id)
    CSD = ContrastiveSMILESDataset(**kwargs)
    for row in CSD.yield_row():
        queue.put(row)
def parallel_ContrastiveSMILESDataset(paths, n_anchors, seed=None, n_processes=None, df_update_step=1_000, verbose=True, **kwargs):
    preload_datasets_cache(paths)
    verbose_last_print = 0

    if seed is not None:
        random.seed(seed)
    if n_processes is None:
        n_processes = math.floor(os.cpu_count() * 0.9)

    # Compute number of anchors per process & complete kwargs
    n_anchors_per_process = math.ceil(n_anchors / n_processes)
    kwargs['paths'] = paths
    kwargs['n_anchors'] = n_anchors_per_process

    # Define processes
    processes = dict()
    queue = multiprocessing.Queue()
    for process_id in range(n_processes):
        p = multiprocessing.Process(target=_parallel_ContrastiveSMILESDataset, kwargs={'queue': queue, 'process_id': process_id, 'seed': seed, **kwargs})
        processes[process_id] = {
            'process': p,
        }

    # Launch processes
    for process_id in processes.keys():
        processes[process_id]['process'].start()

    # Collect the rows, build the df and wait the end of all processes
    time_start_df_build = time.time()
    row_cache = []
    while queue.empty():
        time.sleep(0.1) # wait for the first row
    row_cache.append(queue.get())
    # Initialize the dataframe with the columns
    df_columns = list(row_cache[0].keys())
    df = pd.DataFrame(columns=df_columns)
    # Wait for processes to finish
    while True:
        while not queue.empty():
            row_cache.append(queue.get())
            if len(row_cache) > df_update_step:
                # Add rows to the dataframe
                df = pd.concat([df, pd.DataFrame(row_cache)], ignore_index=True)
                row_cache = []
            if verbose and time.time() - verbose_last_print > 1:
                verbose_last_print = time.time()
                n_rows = len(df) + len(row_cache)
                n_rows_remaining = n_anchors - n_rows
                row_per_sec = n_rows / (time.time() - time_start_df_build)
                time_remaining = n_rows_remaining / row_per_sec if row_per_sec > 0 else 'unknown'
                n_processes_running = sum([1 for p in processes.values() if p['process'].is_alive()])
                print(f"\r[{n_rows}/{n_anchors}] {n_processes_running} processes running... {time_remaining:.0f} sec left ({time.time() - time_start_df_build:.2f} sec) | {row_per_sec:.2f} row/sec", end='')
        # Check if all processes are finished
        if all([not p['process'].is_alive() for p in processes.values()]):
            break
        time.sleep(0.1) # wait a bit before checking again
    # Add last chunk
    df = pd.concat([df, pd.DataFrame(row_cache)], ignore_index=True)
    df = df.reset_index(drop=True)
    if len(df) > n_anchors:
        df = df.iloc[:n_anchors]
    # Verbose
    total_time = time.time() - time_start_df_build
    if verbose and time.time() - verbose_last_print > 1:
        verbose_last_print = time.time()
        n_rows = len(df)
        row_per_sec = n_rows / total_time
        print(f"\r[{n_rows}/{n_anchors}] {n_processes} processes finished ({total_time:.2f} sec) | {row_per_sec:.2f} row/sec")

    # Delete processes
    for process_id in list(processes.keys()):
        processes[process_id]['process'].join(timeout=2)
        del processes[process_id]

    return df


if __name__ == "__main__":
    # Hardcoded variables | to modify !!!
    random.seed(42)
    datasets_folder = "/path/to/CEMB_v1_HF"

    # Example definition for paths
    paths = {
        "anchor": [
            f"{datasets_folder}/chempile-education-youtube-transcripts-as-lectures-default",
            # f"{datasets_folder}/chempile-paper-euro_pmc_chemistry_abstracts-default",
        ],
        "sample": [
            # f"{datasets_folder}/chempile-paper-arxiv-cond-mat.mtrl-sci_processed-default",
            # f"{datasets_folder}/procedure_reaction_master_dataset",
            # f"{datasets_folder}/FineWeb-chemV1",
            # f"{datasets_folder}/chempile-paper-euro_pmc_chemistry_abstracts-default",
            f"{datasets_folder}/chempile-education-youtube-transcripts-as-lectures-default",
        ]
    }

    # Example of dataset building
    parameters = {
        "paths": paths, # FIXME
        "n_anchors": 1_000, # FIXME
        "n_positives": 1, # FIXME
        "n_negatives": 2, # FIXME
        # Sampler
        "sampling_per_anchor": 50, # FIXME
        "sampling_method": "random",
        "sampling_kwargs": None,
        # Chunker
        "chunking_method": "sentence_maximize", # FIXME
        "chunk_min_chars": 512, # FIXME
        "chunk_max_chars": 1024, # FIXME
        "max_chunks": None,
        # Anchor SMILES selector
        "smiles_validity_func": None, # FIXME
        "smiles_min_chars": 5, # FIXME
        "smiles_max_chars": None, # FIXME
        "smiles_selection": "random", # FIXME eventually least_frequent
        # Scorer
        "similarity_method": "tanimoto_max_max", # FIXME
        # Pair builder
        "pair_selection": "best",
        "similarity_threshold_positive": None,
        "similarity_threshold_negative": None,
        "smiles_annotation_anchor": True,
        "smiles_annotation_sample": True,
    }

    use_parallel = True
    if use_parallel:
        # Parallelization
        df = parallel_ContrastiveSMILESDataset(
            seed=None,
            n_processes=None,
            df_update_step=1_000,
            verbose=True,
            **parameters,
        )
    else:
        # No parallelization
        DS = ContrastiveSMILESDataset(**parameters)
        df = DS.build_df()

    print("DataFrame built")

