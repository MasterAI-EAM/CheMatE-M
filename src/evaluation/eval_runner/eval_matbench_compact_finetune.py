#!/usr/bin/env python3
"""Fine-tune HF checkpoints on Matbench tasks using compact_structure text.

This runner intentionally bypasses MatText's representation-specific tokenizer
stack. The input is the compact structure string used by the distillation and
Matbench Discovery experiments, and tokenization is performed with the selected
checkpoint's own HuggingFace tokenizer.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from datasets import Dataset
from torch import nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.modeling_outputs import SequenceClassifierOutput


REPO_ROOT = Path(__file__).resolve().parents[3]
GNN_SCRIPTS = REPO_ROOT / "src" / "gnn_distill" / "scripts"
sys.path.insert(0, str(GNN_SCRIPTS))

from build_distillation_dataset import (  # noqa: E402
    canonicalize_structure,
    compact_structure_text,
    ordered_structure,
    symmetry_info,
    validate_structure,
)

GRAPH_SCRIPTS = REPO_ROOT / "src" / "encoder_training" / "data_preparation"
sys.path.insert(0, str(GRAPH_SCRIPTS))
from build_structure_augmented_mlm import periodic_graph  # noqa: E402
from crystal_graph_bpe import encode_bpe, serialize_components  # noqa: E402
sys.path.insert(0, str(REPO_ROOT / "src"))
from mat2seq_integration.official_adapter import (  # noqa: E402
    OfficialMat2SeqAdapter,
    UPSTREAM_COMMIT as MAT2SEQ_COMMIT,
)


@dataclass
class CompactDeps:
    Structure: Any
    SpacegroupAnalyzer: Any
    slices_backend: Any | None = None
    robocrys_condenser: Any | None = None
    robocrys_describer: Any | None = None
    graph_frequencies: Any | None = None
    graph_bpe_rules: Any | None = None
    official_graph_tokenizer: Any | None = None
    graph_artifact_sha256: str | None = None
    graph_builder: str | None = None
    mat2seq_adapter: Any | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Matbench compact_structure fine-tuning for HF checkpoints.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--task", required=True, help="Task alias from config, e.g. form_energy.")
    parser.add_argument("--output-root")
    parser.add_argument("--compact-cache-dir")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument(
        "--seed",
        type=int,
        help="Override train.seed; fold f uses this value plus f.",
    )
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--num-train-epochs", type=float)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--train-batch-size", type=int)
    parser.add_argument("--eval-batch-size", type=int)
    parser.add_argument("--gradient-accumulation-steps", type=int)
    parser.add_argument("--logging-steps", type=int)
    parser.add_argument("--limit-train", type=int)
    parser.add_argument("--limit-test", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--build-cache-only", action="store_true")
    parser.add_argument(
        "--predict-only",
        action="store_true",
        help="Load the best checkpoint already recorded under the fold output and rerun only ordered test prediction.",
    )
    parser.add_argument(
        "--checkpoint-path",
        help="Explicit trained sequence-classification checkpoint for --predict-only (otherwise auto-discovered per fold).",
    )
    return parser.parse_args()


def safe_slug(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "_.=-" else "_" for ch in text).strip("_")


def distributed_rank() -> int:
    for name in ("RANK", "LOCAL_RANK"):
        value = os.environ.get(name)
        if value is not None:
            try:
                return int(value)
            except ValueError:
                continue
    return 0


def is_main_process() -> bool:
    return distributed_rank() == 0


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path) as handle:
        return yaml.safe_load(handle)


def resolve_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return REPO_ROOT / p


def get_task(task_name: str):
    from matbench.bench import MatbenchBenchmark

    mb = MatbenchBenchmark(autoload=False)
    task = getattr(mb, task_name)
    task.load()
    return task


def call_train_data(task, fold: int):
    for kwargs in ({"as_type": "tuple"}, {}):
        try:
            return task.get_train_and_val_data(fold, **kwargs)
        except TypeError:
            continue
    return task.get_train_and_val_data(fold)


def call_test_data(task, fold: int):
    attempts = (
        {"include_target": True, "as_type": "tuple"},
        {"include_target": True},
        {"as_type": "tuple"},
        {},
    )
    last_error = None
    for kwargs in attempts:
        try:
            out = task.get_test_data(fold, **kwargs)
            if isinstance(out, tuple) and len(out) == 2:
                return out
        except Exception as exc:  # Some Matbench versions vary in kwargs.
            last_error = exc
    raise RuntimeError(f"Could not load test targets for fold {fold}: {last_error}")


def series_to_records(x_values, y_values) -> tuple[list[str], list[Any], list[Any]]:
    ids = [str(x) for x in getattr(x_values, "index", range(len(x_values)))]
    xs = list(x_values)
    ys = list(y_values)
    return ids, xs, ys


def load_compact_deps(
    representation: str = "compact_structure",
    compact_cfg: dict[str, Any] | None = None,
    cached_only: bool = False,
) -> CompactDeps:
    from pymatgen.core import Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    deps = CompactDeps(Structure=Structure, SpacegroupAnalyzer=SpacegroupAnalyzer)
    if representation == "material_hybrid_v1" and not cached_only:
        from robocrys import StructureCondenser, StructureDescriber
        from slices.core import SLICES

        deps.slices_backend = SLICES(graph_method="econnn", relax_model=None)
        deps.robocrys_condenser = StructureCondenser()
        deps.robocrys_describer = StructureDescriber()
    elif representation == "graph_bpe_v1" and not cached_only:
        from collections import Counter

        graph_cfg = dict(compact_cfg or {})
        with resolve_path(graph_cfg["graph_codebook"]).open() as handle:
            codebook = json.load(handle)
        with resolve_path(graph_cfg["graph_pattern_frequencies"]).open() as handle:
            frequency_rows = json.load(handle)
        deps.graph_bpe_rules = [tuple(rule) for rule in codebook["rules"]]
        deps.graph_frequencies = Counter(
            {(row[0], row[1], row[2]): int(row[3]) for row in frequency_rows}
        )
    elif representation == "graph_official_v1" and not cached_only:
        from official_crystal_graph_tokenizer import load_official_tokenizer

        deps.official_graph_tokenizer = load_official_tokenizer(
            resolve_path(dict(compact_cfg or {})["official_graph_tokenizer_artifact"])
        )
    elif representation == "graph_official_direct_v2" and not cached_only:
        from official_crystal_graph_tokenizer_v2 import load_direct_edge_tokenizer

        artifact_path = resolve_path(
            dict(compact_cfg or {})["official_graph_tokenizer_artifact"]
        )
        deps.graph_artifact_sha256 = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
        deps.official_graph_tokenizer = load_direct_edge_tokenizer(artifact_path)
        deps.graph_builder = str(
            deps.official_graph_tokenizer.artifact["graph_config"]["graph_builder"]
        )
    elif representation == "mat2seq_official_v1" and not cached_only:
        repo = resolve_path(dict(compact_cfg or {})["mat2seq_official_repo"])
        deps.mat2seq_adapter = OfficialMat2SeqAdapter(repo)
    return deps


def is_structure_like(obj: Any) -> bool:
    return hasattr(obj, "lattice") and hasattr(obj, "frac_coords") and hasattr(obj, "__len__")


def make_compact_text(
    structure: Any,
    record_id: str,
    cfg: dict[str, Any],
    deps: CompactDeps,
) -> str:
    if not is_structure_like(structure):
        raise TypeError(
            f"Matbench input {record_id} is not a pymatgen Structure-like object: {type(structure)!r}"
        )
    raw_structure, _ = ordered_structure(
        structure,
        deps,
        cfg.get("on_disordered", "order"),
    )
    validate_structure(
        raw_structure,
        int(cfg.get("max_sites", 10000)),
        float(cfg.get("min_distance", 0.0)),
    )
    canonical_structure, _ = canonicalize_structure(
        raw_structure,
        deps,
        cfg.get("cell_mode", "primitive"),
        float(cfg.get("symprec", 0.01)),
        float(cfg.get("angle_tolerance", 5.0)),
    )
    validate_structure(
        canonical_structure,
        int(cfg.get("max_sites", 10000)),
        float(cfg.get("min_distance", 0.0)),
    )
    symm = symmetry_info(
        canonical_structure,
        deps,
        float(cfg.get("symprec", 0.01)),
        float(cfg.get("angle_tolerance", 5.0)),
    )
    return compact_structure_text(
        canonical_structure,
        symm,
        record_id,
        int(cfg.get("decimal_places", 4)),
    )


def concise_robocrys_summary(description: str, max_chars: int = 640) -> str:
    """Collapse a Robocrys description into a deterministic one-line summary."""
    text = " ".join(str(description).split()).replace("</material>", "")
    sentences = [part.strip() for part in text.split(". ") if part.strip()]
    summary = "; ".join(part.rstrip(".") for part in sentences[:3])
    if len(summary) > max_chars:
        summary = summary[:max_chars].rsplit(" ", 1)[0].rstrip(" ;,.")
    if not summary:
        raise ValueError("Robocrys produced an empty summary")
    return summary


def make_material_hybrid_text(
    structure: Any,
    record_id: str,
    cfg: dict[str, Any],
    deps: CompactDeps,
) -> str:
    """Render formula/symmetry/Wyckoff/SLICES/Robocrys without target data."""
    if deps.slices_backend is None or deps.robocrys_condenser is None or deps.robocrys_describer is None:
        raise RuntimeError("material_hybrid_v1 requires SLICES and Robocrys")
    if not is_structure_like(structure):
        raise TypeError(
            f"Matbench input {record_id} is not a pymatgen Structure-like object: {type(structure)!r}"
        )
    raw_structure, _ = ordered_structure(structure, deps, cfg.get("on_disordered", "order"))
    validate_structure(raw_structure, int(cfg.get("max_sites", 10000)), float(cfg.get("min_distance", 0.0)))
    analyzer = deps.SpacegroupAnalyzer(
        raw_structure,
        symprec=float(cfg.get("symprec", 0.01)),
        angle_tolerance=float(cfg.get("angle_tolerance", 5.0)),
    )
    conventional = analyzer.get_conventional_standard_structure()
    validate_structure(conventional, int(cfg.get("max_sites", 10000)), float(cfg.get("min_distance", 0.0)))
    conventional_analyzer = deps.SpacegroupAnalyzer(
        conventional,
        symprec=float(cfg.get("symprec", 0.01)),
        angle_tolerance=float(cfg.get("angle_tolerance", 5.0)),
    )
    symmetrized = conventional_analyzer.get_symmetrized_structure()
    wyckoff_parts = []
    for indices, symbol in zip(symmetrized.equivalent_indices, symmetrized.wyckoff_symbols, strict=True):
        species = conventional[int(indices[0])].species_string
        wyckoff_parts.append(f"{species} {symbol}")

    try:
        raw_slices = deps.slices_backend.structure2SLICES(conventional)
        slices_text = deps.slices_backend.get_canonical_SLICES(raw_slices)
    except Exception as exc:
        slices_text = f"unavailable_{type(exc).__name__}"
    try:
        description = deps.robocrys_describer.describe(deps.robocrys_condenser.condense_structure(conventional))
        summary = concise_robocrys_summary(description, int(cfg.get("summary_max_chars", 640)))
    except Exception as exc:
        summary = (
            f"{conventional_analyzer.get_crystal_system()} structure; "
            f"Robocrys summary unavailable ({type(exc).__name__})"
        )
    return "\n".join(
        [
            "<material>",
            f"formula {conventional.composition.reduced_formula}",
            "symmetry "
            f"space_group {conventional_analyzer.get_space_group_number()} "
            f"{conventional_analyzer.get_space_group_symbol()} "
            f"crystal_system {conventional_analyzer.get_crystal_system()}",
            f"wyckoff {' '.join(wyckoff_parts)}",
            f"slices {slices_text}",
            f"summary {summary}",
            "</material>",
        ]
    )


def make_graph_bpe_text(structure: Any, record_id: str, cfg: dict[str, Any], deps: CompactDeps) -> str:
    """Use the frozen graph construction, traversal statistics, and BPE codebook from MLM."""
    if deps.graph_frequencies is None or deps.graph_bpe_rules is None:
        raise RuntimeError("graph_bpe_v1 dependencies were not loaded")
    if not is_structure_like(structure):
        raise TypeError(f"Matbench input {record_id} is not Structure-like: {type(structure)!r}")
    raw_structure, _ = ordered_structure(structure, deps, cfg.get("on_disordered", "order"))
    validate_structure(raw_structure, int(cfg.get("max_sites", 10000)), float(cfg.get("min_distance", 0.0)))
    graph = periodic_graph(
        raw_structure,
        float(cfg.get("graph_cutoff_angstrom", 5.0)),
        float(cfg.get("graph_distance_bin_angstrom", 0.1)),
    )
    component_tokens = [
        encode_bpe(raw, deps.graph_bpe_rules)
        for raw in serialize_components(graph, deps.graph_frequencies)
    ]
    payload = " component ".join(" ".join(tokens) for tokens in component_tokens)
    return "Its graph representation is: " + payload


def make_official_graph_text(structure: Any, record_id: str, cfg: dict[str, Any], deps: CompactDeps) -> str:
    if deps.official_graph_tokenizer is None:
        raise RuntimeError("graph_official_v1 tokenizer was not loaded")
    if not is_structure_like(structure):
        raise TypeError(f"Matbench input {record_id} is not Structure-like: {type(structure)!r}")
    raw_structure, _ = ordered_structure(structure, deps, cfg.get("on_disordered", "order"))
    validate_structure(raw_structure, int(cfg.get("max_sites", 10000)), float(cfg.get("min_distance", 0.0)))
    token_ids, used_cutoff = deps.official_graph_tokenizer.encode_structure(
        raw_structure,
        allow_nearest_neighbor_fallback=bool(cfg.get("nearest_neighbor_fallback", False)),
        return_graph_cutoff=True,
    )
    base_cutoff = float(deps.official_graph_tokenizer.artifact["graph_cutoff_angstrom"])
    if used_cutoff > base_cutoff:
        print(
            f"GRAPH_EDGE_FALLBACK record_id={record_id} base_cutoff={base_cutoff:.6f} "
            f"used_cutoff={used_cutoff:.6f}",
            flush=True,
        )
    graph_tokens = " ".join(f"§OGT{int(idx):06d}§" for idx in token_ids)
    return str(cfg.get("graph_token_prefix", "Its graph representation is: ")) + graph_tokens


def make_direct_official_graph_text(
    structure: Any, record_id: str, cfg: dict[str, Any], deps: CompactDeps
) -> str:
    if deps.official_graph_tokenizer is None:
        raise RuntimeError("graph_official_direct_v2 tokenizer was not loaded")
    if not is_structure_like(structure):
        raise TypeError(f"Matbench input {record_id} is not Structure-like: {type(structure)!r}")
    raw_structure, _ = ordered_structure(structure, deps, cfg.get("on_disordered", "order"))
    validate_structure(
        raw_structure,
        int(cfg.get("max_sites", 10000)),
        float(cfg.get("min_distance", 0.0)),
    )
    token_ids = deps.official_graph_tokenizer.encode_structure(raw_structure)
    return str(cfg.get("graph_token_prefix", "")) + " ".join(
        f"§OGT2{int(idx):06d}§" for idx in token_ids
    )


def load_text_cache(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    cache: dict[str, str] = {}
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            cache[str(row["id"])] = str(row["compact_structure"])
    return cache


def write_text_cache(path: Path, cache: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with tmp.open("w") as handle:
        for key in sorted(cache):
            handle.write(json.dumps({"id": key, "compact_structure": cache[key]}) + "\n")
    tmp.replace(path)


def compact_texts_for_records(
    task_alias: str,
    ids: list[str],
    structures: list[Any],
    cache: dict[str, str],
    compact_cfg: dict[str, Any],
    deps: CompactDeps,
    representation: str = "compact_structure",
) -> list[str]:
    texts: list[str] = []
    changed = False
    for idx, structure in zip(ids, structures, strict=True):
        cache_key = f"{task_alias}::{idx}"
        text = cache.get(cache_key)
        if text is None:
            if representation == "material_hybrid_v1":
                if deps.slices_backend is None or deps.robocrys_condenser is None:
                    raise RuntimeError(
                        f"material_hybrid cache is missing {cache_key}; rebuild the cache with Robocrys/SLICES dependencies"
                    )
                text = make_material_hybrid_text(structure, cache_key, compact_cfg, deps)
            elif representation == "graph_bpe_v1":
                text = make_graph_bpe_text(structure, cache_key, compact_cfg, deps)
            elif representation == "graph_official_v1":
                text = make_official_graph_text(structure, cache_key, compact_cfg, deps)
            elif representation == "graph_official_direct_v2":
                text = make_direct_official_graph_text(
                    structure, cache_key, compact_cfg, deps
                )
            elif representation == "mat2seq_official_v1":
                if deps.mat2seq_adapter is None:
                    raise RuntimeError("Mat2Seq adapter is unavailable")
                text = deps.mat2seq_adapter.structure_to_text(structure)
            elif representation in {"formula_only_v1", "slices_only_v1"}:
                raise RuntimeError(
                    f"{representation} requires a complete prebuilt cache; missing {cache_key}"
                )
            else:
                text = make_compact_text(structure, cache_key, compact_cfg, deps)
            cache[cache_key] = text
            changed = True
        texts.append(text)
    if changed:
        print(f"Built {sum(1 for idx in ids if f'{task_alias}::{idx}' in cache):,} cached texts so far", flush=True)
    return texts


def normalize_labels(labels: list[Any], task_type: str) -> list[int] | list[float]:
    if task_type == "classification":
        return [int(bool(x)) if isinstance(x, (bool, np.bool_)) else int(x) for x in labels]
    return [float(x) for x in labels]


def sample_limit(
    ids: list[str],
    texts: list[str],
    labels: list[int] | list[float],
    limit: int | None,
    seed: int,
) -> tuple[list[str], list[str], list[int] | list[float]]:
    if limit is None or limit <= 0 or len(ids) <= limit:
        return ids, texts, labels
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(ids)), limit))
    return (
        [ids[i] for i in indices],
        [texts[i] for i in indices],
        [labels[i] for i in indices],
    )


def build_hf_dataset(
    ids: list[str],
    texts: list[str],
    labels: list[int] | list[float],
    tokenizer,
    max_length: int,
) -> Dataset:
    ds = Dataset.from_dict({"mbid": ids, "text": texts, "labels": labels})

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding=False,
            max_length=max_length,
        )

    return ds.map(tokenize, batched=True, remove_columns=["text"])


def print_token_length_report(
    tokenizer,
    texts: list[str],
    max_length: int,
    label: str,
    batch_size: int = 256,
    allow_truncation: bool = False,
) -> dict[str, Any] | None:
    lengths = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        encoded = tokenizer(
            batch,
            add_special_tokens=True,
            truncation=False,
            padding=False,
            return_length=True,
        )
        batch_lengths = encoded.get("length")
        if batch_lengths is None:
            batch_lengths = [len(ids) for ids in encoded["input_ids"]]
        lengths.extend(int(x) for x in batch_lengths)
    if not lengths:
        return None
    arr = np.asarray(lengths)
    over = int(np.sum(arr > max_length))
    report = {
        "split": label,
        "num_examples": int(arr.size),
        "max_length": int(max_length),
        "token_p50": int(np.percentile(arr, 50)),
        "token_p90": int(np.percentile(arr, 90)),
        "token_p95": int(np.percentile(arr, 95)),
        "token_p99": int(np.percentile(arr, 99)),
        "token_max": int(arr.max()),
        "truncated_examples": over,
        "truncated_fraction": float(over / arr.size),
    }
    print("TOKEN_LENGTH_REPORT " + json.dumps(report, sort_keys=True), flush=True)
    if over and not allow_truncation:
        raise RuntimeError(
            f"{label}: {over} examples exceed max_length={max_length}; "
            "choose a larger validated bucket rather than truncating or dropping rows"
        )
    if over:
        print(
            f"TOKEN_TRUNCATION_ALLOWED split={label} examples={over} "
            f"max_length={max_length}",
            flush=True,
        )
    return report


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def regression_metrics(preds: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    mse = float(mean_squared_error(labels, preds))
    return {
        "mae": float(mean_absolute_error(labels, preds)),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(labels, preds)),
    }


def classification_metrics(logits: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    probs = softmax(logits)
    pred_labels = probs.argmax(axis=1)
    metrics = {
        "accuracy": float(accuracy_score(labels, pred_labels)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, pred_labels)),
        "f1": float(f1_score(labels, pred_labels, average="weighted")),
        "precision": float(precision_score(labels, pred_labels, average="weighted", zero_division=0)),
        "recall": float(recall_score(labels, pred_labels, average="weighted", zero_division=0)),
    }
    if probs.shape[1] == 2 and len(set(labels.tolist())) == 2:
        metrics["roc_auc"] = float(roc_auc_score(labels, probs[:, 1]))
    return metrics


def training_args_from_dict(args_dict: dict[str, Any]) -> TrainingArguments:
    params = inspect.signature(TrainingArguments.__init__).parameters
    strategy_key = "eval_strategy" if "eval_strategy" in params else "evaluation_strategy"
    filtered = {k: v for k, v in args_dict.items() if k in params}
    filtered[strategy_key] = "epoch"
    return TrainingArguments(**filtered)


def find_best_fold_checkpoint(fold_dir: Path) -> Path:
    """Resolve the best saved checkpoint from the newest Trainer state."""
    states: list[tuple[int, Path, dict[str, Any]]] = []
    for state_path in (fold_dir / "trainer").glob("checkpoint-*/trainer_state.json"):
        with state_path.open() as handle:
            state = json.load(handle)
        states.append((int(state.get("global_step", 0)), state_path, state))
    if not states:
        raise FileNotFoundError(f"No trainer checkpoint state found under {fold_dir / 'trainer'}")
    _, state_path, state = max(states, key=lambda item: item[0])
    checkpoint_value = state.get("best_model_checkpoint")
    checkpoint = Path(checkpoint_value) if checkpoint_value else state_path.parent
    if not checkpoint.is_absolute():
        checkpoint = (state_path.parent / checkpoint).resolve()
    if not (checkpoint / "model.safetensors").is_file() and not (checkpoint / "pytorch_model.bin").is_file():
        raise FileNotFoundError(f"Best checkpoint has no model weights: {checkpoint}")
    return checkpoint


def archive_invalid_result(path: Path) -> None:
    """Retain the known-bad length-grouped prediction artifact before recovery."""
    if not path.exists():
        return
    archived = path.with_name(f"{path.name}.invalid_length_grouped_prediction_20260724")
    if archived.exists():
        return
    path.replace(archived)
    print(f"ARCHIVED_INVALID_RESULT source={path} destination={archived}", flush=True)


def aligned_prediction_labels(prediction_output, expected_labels: list[int] | list[float]) -> np.ndarray:
    """Return Trainer-emitted labels after proving prediction order is unchanged."""
    if prediction_output.label_ids is None:
        raise RuntimeError("Trainer.predict returned no label_ids; cannot verify test prediction alignment")
    observed = np.asarray(prediction_output.label_ids).reshape(-1)
    expected = np.asarray(expected_labels).reshape(-1)
    # Trainer/collation stores regression labels in float32. Comparing those
    # labels directly with Matbench's float64 values at a fixed 1e-6 absolute
    # tolerance falsely rejects large-magnitude tasks such as phonons and
    # JDFT2D. Cast the reference through the exact dtype conversion that the
    # model saw, then require elementwise equality. This accepts only expected
    # serialization loss and remains stricter than a scale-dependent tolerance.
    expected_as_observed = expected.astype(observed.dtype, copy=False)
    labels_match = np.array_equal(observed, expected_as_observed)
    if observed.shape != expected.shape or not labels_match:
        raise RuntimeError(
            "Test prediction order does not match the original Matbench label order; "
            "refusing to write metrics or Matbench records"
        )
    print(f"PREDICTION_ALIGNMENT_OK rows={expected.size}", flush=True)
    return observed


def load_completed_fold_records(output_dir: Path) -> list[dict[str, Any]]:
    records = []
    for metrics_path in sorted(output_dir.glob("fold_*/fold_metrics.json")):
        with metrics_path.open() as handle:
            records.append(json.load(handle))
    return records


def make_model(model_path: str, task_type: str, train_cfg: dict[str, Any], tokenizer):
    if str(train_cfg.get("probe_mode", "full_finetune")) == "masked_mean_linear":
        return MaskedMeanLinearProbe(
            model_path=model_path,
            task_type=task_type,
            tokenizer_size=len(tokenizer),
            attn_implementation=train_cfg.get("attn_implementation"),
            pooling=str(train_cfg.get("pooling", "masked_mean")),
            adapter_path=train_cfg.get("adapter_path"),
        )
    num_labels = 2 if task_type == "classification" else 1
    kwargs = {
        "num_labels": num_labels,
        "ignore_mismatched_sizes": True,
        "trust_remote_code": True,
    }
    attn = train_cfg.get("attn_implementation")
    if attn:
        kwargs["attn_implementation"] = attn
    if task_type == "regression":
        kwargs["problem_type"] = "regression"
    try:
        model = AutoModelForSequenceClassification.from_pretrained(model_path, **kwargs)
    except TypeError:
        kwargs.pop("attn_implementation", None)
        model = AutoModelForSequenceClassification.from_pretrained(model_path, **kwargs)
    if len(tokenizer) != model.get_input_embeddings().weight.shape[0]:
        model.resize_token_embeddings(len(tokenizer))
    if train_cfg.get("gradient_checkpointing", False):
        model.gradient_checkpointing_enable()
    return model


class MaskedMeanLinearProbe(nn.Module):
    """Frozen encoder with architecture-independent masked-mean linear head."""

    def __init__(
        self,
        model_path: str,
        task_type: str,
        tokenizer_size: int,
        attn_implementation: str | None = None,
        pooling: str = "masked_mean",
        adapter_path: str | None = None,
    ) -> None:
        super().__init__()
        kwargs: dict[str, Any] = {"trust_remote_code": True}
        if attn_implementation:
            kwargs["attn_implementation"] = attn_implementation
        if adapter_path:
            from adapters import AutoAdapterModel
            self.backbone = AutoAdapterModel.from_pretrained(model_path, **kwargs)
            adapter_name = self.backbone.load_adapter(adapter_path, set_active=True)
            self.backbone.set_active_adapters(adapter_name)
        else:
            try:
                self.backbone = AutoModel.from_pretrained(model_path, **kwargs)
            except TypeError:
                kwargs.pop("attn_implementation", None)
                self.backbone = AutoModel.from_pretrained(model_path, **kwargs)
        try:
            embedding_size = int(self.backbone.get_input_embeddings().weight.shape[0])
        except NotImplementedError:
            # Some trusted remote-code encoders (notably NomicBertModel) expose
            # their word embeddings but do not implement the HF accessor.
            embedding_size = int(self.backbone.config.vocab_size)
        # Remote-code encoders may pad the embedding table to a hardware
        # multiple (Nomic: 30,522 tokenizer rows -> 30,528 embeddings). This
        # is safe because every tokenizer ID remains in range; only grow when
        # the tokenizer actually exceeds the table.
        if tokenizer_size > embedding_size:
            try:
                self.backbone.resize_token_embeddings(tokenizer_size)
            except NotImplementedError as exc:
                raise RuntimeError(
                    f"tokenizer/backbone vocabulary mismatch ({tokenizer_size} != "
                    f"{embedding_size}) and the remote model cannot resize embeddings"
                ) from exc
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        self.backbone.eval()
        self.task_type = task_type
        self.pooling = pooling
        self.num_labels = 2 if task_type == "classification" else 1
        self.classifier = nn.Linear(int(self.backbone.config.hidden_size), self.num_labels)
        self.config = self.backbone.config

    def train(self, mode: bool = True):
        super().train(mode)
        # A frozen probe must not change representations through dropout.
        self.backbone.eval()
        self.classifier.train(mode)
        return self

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        labels=None,
        **kwargs,
    ):
        backbone_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None:
            backbone_inputs["token_type_ids"] = token_type_ids
        outputs = self.backbone(**backbone_inputs, return_dict=True)
        hidden = outputs.last_hidden_state
        if self.pooling == "cls":
            pooled = hidden[:, 0]
        elif attention_mask is None:
            mask = torch.ones(hidden.shape[:2], device=hidden.device, dtype=hidden.dtype)
            pooled = (hidden * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
        else:
            mask = attention_mask.to(hidden.dtype)
            pooled = (hidden * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
        logits = self.classifier(pooled)
        loss = None
        if labels is not None:
            if self.task_type == "classification":
                loss = nn.functional.cross_entropy(logits, labels.long())
            else:
                loss = nn.functional.mse_loss(logits.reshape(-1), labels.to(logits.dtype).reshape(-1))
        return SequenceClassifierOutput(loss=loss, logits=logits)


def run_fold(
    fold: int,
    task,
    task_alias: str,
    task_type: str,
    model_name: str,
    model_path: str,
    output_dir: Path,
    text_cache: dict[str, str],
    cache_path: Path,
    cfg: dict[str, Any],
    args: argparse.Namespace,
    deps: CompactDeps,
) -> dict[str, Any]:
    train_cfg = dict(cfg["train"])
    if args.seed is not None:
        train_cfg["seed"] = int(args.seed)
    for src, dst in [
        (args.max_length, "max_length"),
        (args.num_train_epochs, "num_train_epochs"),
        (args.learning_rate, "learning_rate"),
        (args.train_batch_size, "per_device_train_batch_size"),
        (args.eval_batch_size, "per_device_eval_batch_size"),
        (args.gradient_accumulation_steps, "gradient_accumulation_steps"),
        (args.logging_steps, "logging_steps"),
    ]:
        if src is not None:
            train_cfg[dst] = src

    # A controlled multi-architecture comparison may require a shared context
    # window (for example 512 tokens for BERT-family baselines). CLI overrides
    # remain authoritative; otherwise an optional per-model value can narrow
    # the common training config without changing established recipes.
    if args.max_length is None:
        model_max_lengths = dict(cfg.get("model_max_lengths", {}))
        if model_name in model_max_lengths:
            train_cfg["max_length"] = int(model_max_lengths[model_name])
    model_pooling = dict(cfg.get("model_pooling", {}))
    train_cfg["pooling"] = str(
        model_pooling.get(model_name, train_cfg.get("pooling", "masked_mean"))
    )
    model_attention = dict(cfg.get("model_attention_implementations", {}))
    if model_name in model_attention:
        train_cfg["attn_implementation"] = str(model_attention[model_name])
    model_adapter_paths = dict(cfg.get("model_adapter_paths", {}))
    train_cfg["adapter_path"] = model_adapter_paths.get(model_name)

    fold_dir = output_dir / f"fold_{fold}"
    metrics_path = fold_dir / "fold_metrics.json"
    if metrics_path.exists() and not args.overwrite and not args.predict_only:
        with metrics_path.open() as handle:
            print(f"Skipping completed fold {fold}: {metrics_path}", flush=True)
            return json.load(handle)
    if args.predict_only and is_main_process():
        archive_invalid_result(metrics_path)
        archive_invalid_result(fold_dir / "predictions.csv")

    print(f"Loading Matbench fold {fold}", flush=True)
    x_train, y_train = call_train_data(task, fold)
    x_test, y_test = call_test_data(task, fold)
    train_ids, train_structures, train_labels_raw = series_to_records(x_train, y_train)
    test_ids, test_structures, test_labels_raw = series_to_records(x_test, y_test)
    train_labels = normalize_labels(train_labels_raw, task_type)
    test_labels = normalize_labels(test_labels_raw, task_type)
    seed = int(train_cfg.get("seed", 42)) + int(fold)
    train_ids, train_structures, train_labels = sample_limit(train_ids, train_structures, train_labels, args.limit_train, seed)
    test_ids, test_structures, test_labels = sample_limit(test_ids, test_structures, test_labels, args.limit_test, seed)

    compact_cfg = cfg["compact_structure"]
    representation = str(cfg.get("input_representation", "compact_structure"))
    train_texts = compact_texts_for_records(
        task_alias, train_ids, train_structures, text_cache, compact_cfg, deps, representation
    )
    test_texts = compact_texts_for_records(
        task_alias, test_ids, test_structures, text_cache, compact_cfg, deps, representation
    )
    model_prefixes = dict(cfg.get("model_text_prefixes", {}))
    text_prefix = str(model_prefixes.get(model_name, ""))
    if text_prefix:
        train_texts = [text_prefix + text for text in train_texts]
        test_texts = [text_prefix + text for text in test_texts]
    if train_texts:
        print(f"INPUT_SAMPLE_BEGIN\n{train_texts[0]}\nINPUT_SAMPLE_END", flush=True)
    if is_main_process():
        write_text_cache(cache_path, text_cache)

    model_tokenizers = dict(cfg.get("model_tokenizers", {}))
    tokenizer_path = str(model_tokenizers.get(model_name, cfg.get("input_tokenizer", model_path)))
    truncation_by_model = dict(cfg.get("model_allow_truncation", {}))
    allow_truncation = bool(
        truncation_by_model.get(model_name, cfg.get("allow_truncation", False))
    )
    if representation == "graph_official_direct_v2":
        metadata_path = Path(model_path) / "graph_artifact.json"
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text())
            if metadata.get("artifact_sha256") != deps.graph_artifact_sha256:
                raise RuntimeError(
                    "checkpoint GraphTokenizer artifact does not match evaluation input"
                )
            if metadata.get("graph_builder") != deps.graph_builder:
                raise RuntimeError("checkpoint graph builder does not match evaluation input")
        elif not bool(cfg.get("allow_untrained_graph_embeddings", False)):
            raise RuntimeError(
                f"checkpoint lacks matched graph_artifact.json: {model_path}"
            )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True, model_max_length=int(train_cfg["max_length"]))
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": tokenizer.eos_token or "[PAD]"})

    train_length_report = print_token_length_report(
        tokenizer,
        train_texts,
        int(train_cfg["max_length"]),
        "train",
        allow_truncation=allow_truncation,
    )
    test_length_report = print_token_length_report(
        tokenizer,
        test_texts,
        int(train_cfg["max_length"]),
        "test",
        allow_truncation=allow_truncation,
    )
    train_dataset = build_hf_dataset(train_ids, train_texts, train_labels, tokenizer, int(train_cfg["max_length"]))
    test_dataset = build_hf_dataset(test_ids, test_texts, test_labels, tokenizer, int(train_cfg["max_length"]))
    split = train_dataset.train_test_split(
        test_size=float(train_cfg.get("validation_fraction", 0.1)),
        seed=seed,
    )
    train_dataset = split["train"]
    val_dataset = split["test"]

    fold_dir.mkdir(parents=True, exist_ok=True)
    if args.predict_only:
        load_path = Path(args.checkpoint_path) if args.checkpoint_path else find_best_fold_checkpoint(fold_dir)
        if not (load_path / "model.safetensors").is_file() and not (load_path / "pytorch_model.bin").is_file():
            raise FileNotFoundError(f"Prediction checkpoint has no model weights: {load_path}")
    else:
        load_path = Path(model_path)
    model = make_model(str(load_path), task_type, train_cfg, tokenizer)
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_parameters = sum(p.numel() for p in model.parameters())
    if str(train_cfg.get("probe_mode", "full_finetune")) == "masked_mean_linear":
        unexpected = [name for name, p in model.named_parameters() if p.requires_grad and not name.startswith("classifier.")]
        if unexpected:
            raise RuntimeError(f"linear probe has trainable non-head parameters: {unexpected[:10]}")
    print(
        "MODEL_PARAMETER_REPORT "
        + json.dumps(
            {
                "probe_mode": str(train_cfg.get("probe_mode", "full_finetune")),
                "total_parameters": total_parameters,
                "trainable_parameters": trainable_parameters,
            },
            sort_keys=True,
        ),
        flush=True,
    )

    report_to = []
    bf16 = bool(train_cfg.get("bf16", True))
    args_dict = {
        "output_dir": str(fold_dir / "trainer"),
        "overwrite_output_dir": True,
        "num_train_epochs": float(train_cfg["num_train_epochs"]),
        "per_device_train_batch_size": int(train_cfg["per_device_train_batch_size"]),
        "per_device_eval_batch_size": int(train_cfg["per_device_eval_batch_size"]),
        "gradient_accumulation_steps": int(train_cfg.get("gradient_accumulation_steps", 1)),
        "learning_rate": float(train_cfg["learning_rate"]),
        "bf16": bf16,
        "save_strategy": "epoch",
        "logging_strategy": "steps",
        "logging_steps": int(train_cfg.get("logging_steps", 200)),
        "disable_tqdm": True,
        "save_total_limit": int(train_cfg.get("save_total_limit", 1)),
        # Task fine-tuning is never resumed from optimizer state. Saving only
        # model weights cuts each epoch checkpoint from ~1.8 GB to ~0.6 GB and
        # still supports load_best_model_at_end/early stopping.
        "save_only_model": bool(train_cfg.get("save_only_model", False)),
        "save_safetensors": not bool(train_cfg.get("adapter_path")),
        "load_best_model_at_end": True,
        "metric_for_best_model": "mae" if task_type == "regression" else "f1",
        "greater_is_better": task_type == "classification",
        "seed": seed,
        "report_to": report_to,
        "dataloader_num_workers": int(train_cfg.get("dataloader_num_workers", 0)),
        # Inputs vary from a few hundred tokens to the 4,096-token ceiling.
        # Grouping similarly sized examples prevents a rare long structure from
        # forcing excessive dynamic padding across many otherwise short batches.
        "group_by_length": bool(train_cfg.get("group_by_length", True)),
        "remove_unused_columns": True,
    }

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        if task_type == "classification":
            return classification_metrics(np.asarray(predictions), np.asarray(labels))
        return regression_metrics(np.asarray(predictions).reshape(-1), np.asarray(labels).reshape(-1))

    trainer_kwargs = {
        "model": model,
        "args": training_args_from_dict(args_dict),
        "train_dataset": train_dataset,
        "eval_dataset": val_dataset,
        "data_collator": DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8),
        "compute_metrics": compute_metrics,
    }
    if not args.predict_only:
        trainer_kwargs["callbacks"] = [EarlyStoppingCallback(early_stopping_patience=3)]
    trainer_params = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = Trainer(**trainer_kwargs)

    started = time.time()
    if args.predict_only:
        print(f"PREDICT_ONLY checkpoint={load_path}", flush=True)
    else:
        print(f"TRAIN_START fold={fold} model={model_name} task={task_alias} time={time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
        trainer.train()
        print(
            f"TRAIN_DONE fold={fold} model={model_name} task={task_alias} "
            f"elapsed_seconds={time.time() - started:.1f} time={time.strftime('%Y-%m-%d %H:%M:%S')}",
            flush=True,
        )
    # Length grouping is useful during training, but this Transformers version
    # also applies it to evaluation/prediction. Final Matbench predictions must
    # retain the official test order so IDs, labels, and task.record align.
    trainer.args.group_by_length = False
    print(
        f"PREDICT_START fold={fold} model={model_name} task={task_alias} "
        f"num_test={len(test_dataset)} time={time.strftime('%Y-%m-%d %H:%M:%S')}",
        flush=True,
    )
    pred = trainer.predict(test_dataset)
    print(
        f"PREDICT_DONE fold={fold} model={model_name} task={task_alias} "
        f"elapsed_seconds={time.time() - started:.1f} time={time.strftime('%Y-%m-%d %H:%M:%S')}",
        flush=True,
    )
    elapsed = time.time() - started

    if not is_main_process():
        return {}

    ordered_labels = aligned_prediction_labels(pred, test_labels)
    if task_type == "classification":
        metrics = classification_metrics(np.asarray(pred.predictions), ordered_labels)
        probs = softmax(np.asarray(pred.predictions))
        predictions_for_record = probs.argmax(axis=1).astype(int).tolist()
        pred_rows = [
            {
                "mbid": mbid,
                "true": int(label),
                "pred_label": int(label_pred),
                "prob_0": float(prob[0]),
                "prob_1": float(prob[1]),
            }
            for mbid, label, label_pred, prob in zip(test_ids, ordered_labels, predictions_for_record, probs, strict=True)
        ]
    else:
        values = np.asarray(pred.predictions).reshape(-1)
        metrics = regression_metrics(values, ordered_labels)
        predictions_for_record = values.tolist()
        pred_rows = [
            {"mbid": mbid, "true": float(label), "prediction": float(value)}
            for mbid, label, value in zip(test_ids, ordered_labels, values, strict=True)
        ]

    try:
        print(f"MATBENCH_RECORD_START fold={fold} model={model_name} task={task_alias}", flush=True)
        task.record(fold, predictions_for_record)
        matbench_recorded = True
        print(f"MATBENCH_RECORD_DONE fold={fold} model={model_name} task={task_alias}", flush=True)
    except Exception as exc:
        print(f"WARNING: Matbench task.record failed for fold {fold}: {type(exc).__name__}: {exc}", flush=True)
        matbench_recorded = False

    pred_path = fold_dir / "predictions.csv"
    with pred_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pred_rows[0]))
        writer.writeheader()
        writer.writerows(pred_rows)

    record = {
        "model": model_name,
        "checkpoint": model_path,
        "benchmark_setting": cfg.get("benchmark_setting", "unspecified"),
        "evaluated_checkpoint": str(load_path),
        "task": task_alias,
        "task_type": task_type,
        "fold": fold,
        "experiment_seed": int(train_cfg.get("seed", 42)),
        "fold_seed": seed,
        "num_train": len(train_dataset),
        "num_validation": len(val_dataset),
        "num_test": len(test_dataset),
        "max_length": int(train_cfg["max_length"]),
        "input_tokenizer": tokenizer_path,
        "truncation_policy": str(cfg.get("truncation_policy", "forbid")),
        "allow_truncation": allow_truncation,
        "probe_mode": str(train_cfg.get("probe_mode", "full_finetune")),
        "pooling": str(train_cfg.get("pooling", "masked_mean")),
        "text_prefix": text_prefix,
        "adapter_path": train_cfg.get("adapter_path"),
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "train_token_length_report": train_length_report,
        "test_token_length_report": test_length_report,
        "num_train_epochs": float(train_cfg["num_train_epochs"]),
        "elapsed_seconds": elapsed,
        "matbench_recorded": matbench_recorded,
        **metrics,
    }
    with metrics_path.open("w") as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
    print(f"FOLD_DONE fold={fold} metrics_path={metrics_path}", flush=True)
    return record


def aggregate(records: list[dict[str, Any]], output_dir: Path, task_type: str) -> None:
    metrics = ["mae", "rmse", "r2"] if task_type == "regression" else ["accuracy", "balanced_accuracy", "f1", "precision", "recall", "roc_auc"]
    summary: dict[str, Any] = {
        "model": records[0]["model"],
        "checkpoint": records[0]["checkpoint"],
        "benchmark_setting": records[0].get("benchmark_setting", "unspecified"),
        "task": records[0]["task"],
        "task_type": task_type,
        "experiment_seed": records[0].get("experiment_seed"),
        "folds": ",".join(str(r["fold"]) for r in records),
        "num_folds": len(records),
    }
    for metric in metrics:
        vals = [float(r[metric]) for r in records if metric in r]
        if vals:
            summary[f"mean_{metric}"] = float(np.mean(vals))
            summary[f"std_{metric}"] = float(np.std(vals))

    with (output_dir / "summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    with (output_dir / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)


def main() -> None:
    os.environ.setdefault("WANDB_DISABLED", "true")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args = parse_args()
    cfg = load_config(args.config)
    if args.model_name not in cfg["models"]:
        raise SystemExit(f"Unknown model {args.model_name}; available: {sorted(cfg['models'])}")
    if args.task not in cfg["tasks"]:
        raise SystemExit(f"Unknown task {args.task}; available: {sorted(cfg['tasks'])}")

    model_path = str(cfg["models"][args.model_name])
    task_cfg = cfg["tasks"][args.task]
    task_name = str(task_cfg["matbench_name"])
    task_type = str(task_cfg["task_type"])

    output_root = resolve_path(args.output_root or cfg["paths"]["output_dir"])
    cache_dir = resolve_path(args.compact_cache_dir or cfg["paths"]["compact_cache_dir"])
    output_dir = output_root / safe_slug(args.model_name) / safe_slug(args.task)
    output_dir.mkdir(parents=True, exist_ok=True)
    representation = str(cfg.get("input_representation", "compact_structure"))
    if representation not in {
        "compact_structure", "material_hybrid_v1", "graph_bpe_v1",
        "graph_official_v1", "graph_official_direct_v2", "mat2seq_official_v1",
        "formula_only_v1", "slices_only_v1",
    }:
        raise SystemExit(f"Unsupported input_representation: {representation}")
    deps = load_compact_deps(
        representation,
        cfg.get("compact_structure", {}),
        cached_only=False,
    )
    cache_suffix = safe_slug(representation)
    if representation == "graph_official_direct_v2":
        cache_suffix += f"_{safe_slug(deps.graph_builder)}_{deps.graph_artifact_sha256}"
    elif representation == "mat2seq_official_v1":
        cache_suffix += (
            f"_{MAT2SEQ_COMMIT[:12]}_{deps.mat2seq_adapter.adapter_sha256()[:12]}"
        )
    cache_path = cache_dir / f"{safe_slug(task_name)}_{cache_suffix}.jsonl"

    set_seed(int(args.seed if args.seed is not None else cfg["train"].get("seed", 42)))
    text_cache = load_text_cache(cache_path)
    task = get_task(task_name)

    folds = [int(x) for x in args.folds.split(",") if x.strip()]
    print(
        json.dumps(
            {
                "model": args.model_name,
                "checkpoint": model_path,
                "task": args.task,
                "matbench_name": task_name,
                "task_type": task_type,
                "folds": folds,
                "output_dir": str(output_dir),
                "cache_path": str(cache_path),
                "input_representation": representation,
                "benchmark_setting": cfg.get("benchmark_setting", "unspecified"),
            },
            indent=2,
        ),
        flush=True,
    )

    if args.build_cache_only:
        for fold in folds:
            x_train, y_train = call_train_data(task, fold)
            x_test, y_test = call_test_data(task, fold)
            train_ids, train_structures, _ = series_to_records(x_train, y_train)
            test_ids, test_structures, _ = series_to_records(x_test, y_test)
            compact_cfg = cfg["compact_structure"]
            compact_texts_for_records(
                args.task, train_ids, train_structures, text_cache, compact_cfg, deps, representation
            )
            compact_texts_for_records(
                args.task, test_ids, test_structures, text_cache, compact_cfg, deps, representation
            )
        write_text_cache(cache_path, text_cache)
        print(f"CACHE_DONE rows={len(text_cache)} path={cache_path}", flush=True)
        return

    if args.predict_only and is_main_process():
        archive_invalid_result(output_dir / "summary.json")
        archive_invalid_result(output_dir / "summary.csv")
        archive_invalid_result(output_dir / f"matbench_{safe_slug(task_name)}.json.gz")

    records = []
    for fold in folds:
        record = run_fold(
            fold,
            task,
            args.task,
            task_type,
            args.model_name,
            model_path,
            output_dir,
            text_cache,
            cache_path,
            cfg,
            args,
            deps,
        )
        if record:
            records.append(record)

    if not is_main_process():
        return

    try:
        task.to_file(str(output_dir / f"matbench_{safe_slug(task_name)}.json.gz"))
    except Exception as exc:
        print(f"WARNING: Matbench to_file failed: {type(exc).__name__}: {exc}", flush=True)

    aggregate(load_completed_fold_records(output_dir), output_dir, task_type)
    print(f"Wrote summary: {output_dir / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
