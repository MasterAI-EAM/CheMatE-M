#!/usr/bin/env python3
"""Cache mean-pooled ORB-v3 node representations in Arrow + safetensors shards."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.metadata
import json
import os
import pickle
import sys
import traceback
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "encoder_training" / "data_preparation"))
from mat2seq_payload import iter_records  # noqa: E402

from orb_clip_alignment.core import freeze_teacher, mean_pool_node_features, stable_json, structure_hash


TEACHER_NAME = "orb_v3_conservative_inf_omat"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--pairs", required=True, help="321k Mat2Seq HF train dataset")
    parser.add_argument("--released-cifs", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-shards", type=int, default=4)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--expected-orb-models-version", required=True)
    parser.add_argument("--expected-orb-models-revision", required=True)
    parser.add_argument("--expected-model-state-sha256", required=True)
    parser.add_argument(
        "--graph-params-json",
        required=True,
        help="Pinned JSON object describing the ORB GraphRegressor/ASE graph construction.",
    )
    parser.add_argument("--progress-every", type=int, default=100)
    return parser.parse_args()


def hash_state_dict(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        if value.ndim == 0:
            value = value.reshape(1)
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def installed_revision() -> str:
    distribution = importlib.metadata.distribution("orb-models")
    direct_url = distribution.read_text("direct_url.json")
    if direct_url:
        payload = json.loads(direct_url)
        revision = payload.get("vcs_info", {}).get("commit_id")
        if revision:
            return str(revision)
    return f"release:{distribution.version}"


def load_pairs(path: Path, num_shards: int, shard_index: int, limit: int | None):
    from datasets import load_from_disk

    dataset = load_from_disk(str(path))
    selected = []
    for index, row in enumerate(dataset):
        record_id = str(row["record_id"])
        shard = int(hashlib.sha256(record_id.encode()).hexdigest(), 16) % num_shards
        if shard != shard_index:
            continue
        selected.append(
            {"record_id": record_id, "text": str(row["text"]), "token_count": int(row["token_count"])}
        )
        if limit is not None and len(selected) >= limit:
            break
    return selected, str(dataset._fingerprint)


def load_released_subset(path: Path, wanted: set[str]) -> dict[str, Any]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as handle:
        payload = pickle.load(handle)
    found = {}
    for record_id, value in iter_records(payload):
        key = str(record_id)
        if key in wanted:
            found[key] = value
    return found


def atoms_from_value(value: Any):
    from ase import Atoms
    from pymatgen.core import Structure

    structure = Structure.from_str(value, fmt="cif") if isinstance(value, str) else value
    return Atoms(
        numbers=[int(site.specie.Z) for site in structure],
        positions=structure.cart_coords,
        cell=structure.lattice.matrix,
        pbc=[True, True, True],
    )


def write_arrow(path: Path, rows: list[dict[str, Any]]) -> None:
    import pyarrow as pa

    table = pa.Table.from_pylist(rows)
    with pa.OSFile(str(path), "wb") as sink:
        with pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)


def main() -> int:
    cfg = arguments()
    if not (0 <= cfg.shard_index < cfg.num_shards):
        raise SystemExit("Require 0 <= shard-index < num-shards")
    graph_params = json.loads(cfg.graph_params_json)
    if not isinstance(graph_params, dict) or not graph_params:
        raise SystemExit("--graph-params-json must be a non-empty JSON object")
    installed_version = importlib.metadata.version("orb-models")
    if installed_version != cfg.expected_orb_models_version:
        raise SystemExit(
            f"orb-models version mismatch: installed={installed_version}, expected={cfg.expected_orb_models_version}"
        )
    revision = installed_revision()
    if revision != cfg.expected_orb_models_revision:
        raise SystemExit(
            f"orb-models revision mismatch: installed={revision}, expected={cfg.expected_orb_models_revision}"
        )
    from orb_models.forcefield import pretrained

    teacher, adapter = getattr(pretrained, TEACHER_NAME)(device=cfg.device, compile=cfg.compile)
    state_sha256 = hash_state_dict(teacher)
    if state_sha256 != cfg.expected_model_state_sha256:
        raise SystemExit(
            f"ORB model state hash mismatch: loaded={state_sha256}, expected={cfg.expected_model_state_sha256}"
        )
    freeze_teacher(teacher)
    backbone = getattr(teacher, "model", None)
    if backbone is None:
        raise SystemExit("Loaded ORB teacher has no .model backbone")

    pairs, pairs_fingerprint = load_pairs(
        Path(cfg.pairs), cfg.num_shards, cfg.shard_index, cfg.limit
    )
    structures = load_released_subset(Path(cfg.released_cifs), {row["record_id"] for row in pairs})
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    stem = f"teacher.shard{cfg.shard_index:03d}-of-{cfg.num_shards:03d}"
    failures_path = output / f"{stem}.failures.jsonl"
    metadata: list[dict[str, Any]] = []
    embeddings: list[torch.Tensor] = []
    failures = 0
    with failures_path.open("w", encoding="utf-8") as audit:
        for position, pair in enumerate(pairs):
            record_id = pair["record_id"]
            try:
                if record_id not in structures:
                    raise KeyError("record_id absent from released CIF artifact")
                atoms = atoms_from_value(structures[record_id])
                graph = adapter.from_ase_atoms(atoms=atoms, device=cfg.device).to(cfg.device)
                with torch.inference_mode():
                    result = backbone(graph)
                node_features = result.get("node_features") if isinstance(result, dict) else None
                if node_features is None:
                    raise ValueError("orbff.model(graph) did not return node_features")
                n_atoms = int(graph.n_node[0].item())
                pooled = mean_pool_node_features(node_features, n_atoms).cpu()
                embeddings.append(pooled)
                metadata.append(
                    {
                        "row_index": len(embeddings) - 1,
                        "record_id": record_id,
                        "structure_hash": structure_hash(atoms),
                        "n_atoms": n_atoms,
                        "token_count": pair["token_count"],
                    }
                )
            except Exception as exc:
                failures += 1
                audit.write(
                    stable_json(
                        {
                            "record_id": record_id,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            "traceback": traceback.format_exc(limit=3),
                        }
                    )
                    + "\n"
                )
            if (position + 1) % cfg.progress_every == 0:
                print(f"processed={position + 1} cached={len(embeddings)} failures={failures}", flush=True)
    if not embeddings:
        raise SystemExit("No teacher embeddings were cached")
    tensor = torch.stack(embeddings).contiguous()
    save_file({"mean_node_features": tensor}, str(output / f"{stem}.safetensors"))
    write_arrow(output / f"{stem}.arrow", metadata)
    manifest = {
        "schema_version": 1,
        "setting": "unrestricted pretrained-teacher",
        "teacher_name": TEACHER_NAME,
        "orb_models_version": installed_version,
        "orb_models_revision": revision,
        "model_state_sha256": state_sha256,
        "graph_construction_parameters": graph_params,
        "graph_adapter_class": f"{type(adapter).__module__}.{type(adapter).__name__}",
        "graph_adapter_public_attributes": {
            key: repr(value)
            for key, value in sorted(vars(adapter).items())
            if not key.startswith("_")
        },
        "backbone_class": f"{type(backbone).__module__}.{type(backbone).__name__}",
        "representation": "orbff.model(graph)['node_features'] mean over atoms; unnormalized",
        "teacher_hidden_dim": int(tensor.shape[1]),
        "pairs_path": str(Path(cfg.pairs).resolve()),
        "pairs_dataset_fingerprint": pairs_fingerprint,
        "released_cifs_path": str(Path(cfg.released_cifs).resolve()),
        "released_cifs_sha256": hash_file(Path(cfg.released_cifs)),
        "num_shards": cfg.num_shards,
        "shard_index": cfg.shard_index,
        "attempted": len(pairs),
        "cached": len(metadata),
        "failures": failures,
    }
    (output / f"{stem}.manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
