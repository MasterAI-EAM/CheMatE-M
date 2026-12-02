"""Evaluate paired material representations without a learned retrieval head."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _outcome(query_id: str, direction: str, condition: str, rank: int,
             candidate_count: int, positive_id: str) -> dict:
    return {
        "query_id": query_id,
        "material_id": query_id,
        "direction": direction,
        "condition": condition,
        "positive_id": positive_id,
        "candidate_count": candidate_count,
        "rank": rank,
        "reciprocal_rank@10": 1.0 / rank if rank <= 10 else 0.0,
        "ndcg@10": 1.0 / np.log2(rank + 1) if rank <= 10 else 0.0,
        "hit@1": int(rank <= 1),
        "hit@5": int(rank <= 5),
        "hit@10": int(rank <= 10),
    }


@torch.no_grad()
def paired_details(queries: torch.Tensor, targets: torch.Tensor, ids: list[str],
                   direction: str, condition: str = "full_pool",
                   chunk_size: int = 64,
                   candidate_indices: list[list[int]] | None = None,
                   device: str | torch.device = "cpu") -> list[dict]:
    """Rank aligned, unique positives with stable target-order tie breaking."""
    if queries.ndim != 2 or targets.ndim != 2 or queries.shape != targets.shape:
        raise ValueError("query and target tensors must have the same 2-D shape")
    if len(ids) != len(set(ids)) or len(ids) != queries.shape[0]:
        raise ValueError("paired retrieval requires one unique material ID per row")
    if candidate_indices is not None and len(candidate_indices) != len(ids):
        raise ValueError("candidate lists must align with queries")
    device = torch.device(device)
    queries = F.normalize(queries.float(), dim=-1).to(device)
    targets = F.normalize(targets.float(), dim=-1).to(device)
    output = []
    for start in range(0, len(ids), chunk_size):
        stop = min(start + chunk_size, len(ids))
        if candidate_indices is None:
            scores = queries[start:stop] @ targets.T
            positive = torch.arange(start, stop, device=device)
            positive_scores = scores[torch.arange(stop - start, device=device), positive]
            positions = torch.arange(len(ids), device=device).unsqueeze(0)
            ranks = 1 + (scores > positive_scores[:, None]).sum(1)
            ranks += ((scores == positive_scores[:, None]) &
                      (positions < positive[:, None])).sum(1)
            for offset, rank in enumerate(ranks.tolist()):
                index = start + offset
                output.append(_outcome(ids[index], direction, condition, int(rank),
                                       len(ids), ids[index]))
        else:
            for index in range(start, stop):
                candidates = candidate_indices[index]
                if index not in candidates or len(candidates) != len(set(candidates)):
                    raise ValueError(f"invalid candidate list for row {index}")
                candidate_tensor = torch.tensor(candidates, dtype=torch.long, device=device)
                scores = queries[index] @ targets[candidate_tensor].T
                local_positive = candidates.index(index)
                positive_score = scores[local_positive]
                local_positions = torch.arange(len(candidates), device=device)
                rank = 1 + (scores > positive_score).sum()
                rank += ((scores == positive_score) &
                         (local_positions < local_positive)).sum()
                output.append(_outcome(ids[index], direction, condition, int(rank.item()),
                                       len(candidates), ids[index]))
    return output


def aggregate(rows: list[dict]) -> dict:
    if not rows:
        return {"queries": 0}
    return {
        "queries": len(rows),
        "candidate_count_min": min(row["candidate_count"] for row in rows),
        "candidate_count_max": max(row["candidate_count"] for row in rows),
        **{
            metric: float(np.mean([row[field] for row in rows]))
            for metric, field in (
                ("recall@1", "hit@1"), ("recall@5", "hit@5"),
                ("recall@10", "hit@10"), ("mrr@10", "reciprocal_rank@10"),
                ("ndcg@10", "ndcg@10"),
            )
        },
        "median_rank": float(np.median([row["rank"] for row in rows])),
        "mean_rank": float(np.mean([row["rank"] for row in rows])),
    }


def _candidate_lists(values: list[str], minimum_group_size: int = 2) -> list[list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, value in enumerate(values):
        if value:
            groups[value].append(index)
    return [groups[value] if value and len(groups[value]) >= minimum_group_size else []
            for value in values]


def _validate(cache_dir: Path, records_path: Path, load_formula_masked: bool = False):
    manifest_path = cache_dir / "cache_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("cache_kind") != "unprojected_frozen_backbone_pooled_embeddings":
        raise SystemExit("head-free evaluator requires unprojected backbone embeddings")
    if manifest.get("projection_applied") is not False:
        raise SystemExit("head-free evaluator refuses projected embeddings")
    if manifest.get("records_sha256") != sha256(records_path):
        raise SystemExit("records and cache manifest do not match")
    entry = manifest.get("splits", {}).get("test")
    if not entry:
        raise SystemExit("cache has no test split")
    for name, key in (("test_left.pt", "left_sha256"),
                      ("test_right.pt", "right_sha256"),
                      ("test_metadata.jsonl", "metadata_sha256")):
        path = cache_dir / name
        if not path.is_file() or sha256(path) != entry.get(key):
            raise SystemExit(f"cache checksum mismatch: {path}")
    rows = [row for row in read_jsonl(records_path) if row.get("split") == "test"]
    metadata = read_jsonl(cache_dir / "test_metadata.jsonl")
    if [str(row["material_id"]) for row in rows] != [str(row["material_id"]) for row in metadata]:
        raise SystemExit("record and cache row order differ")
    left = torch.load(cache_dir / "test_left.pt", map_location="cpu", weights_only=True)
    right = torch.load(cache_dir / "test_right.pt", map_location="cpu", weights_only=True)
    if left.shape[0] != len(rows) or right.shape[0] != len(rows):
        raise SystemExit("cache tensor and record counts differ")
    masked = None
    if load_formula_masked:
        masked_paths = (cache_dir / "test_formula_masked_left.pt",
                        cache_dir / "test_formula_masked_right.pt")
        masked_keys = ("formula_masked_left_sha256", "formula_masked_right_sha256")
        for path, key in zip(masked_paths, masked_keys):
            if not path.is_file() or sha256(path) != entry.get(key):
                raise SystemExit(f"formula-masked cache checksum mismatch: {path}")
        masked = tuple(torch.load(path, map_location="cpu", weights_only=True)
                       for path in masked_paths)
        if any(tensor.shape != left.shape for tensor in masked):
            raise SystemExit("formula-masked and standard cache shapes differ")
    return rows, manifest, manifest_path, left, right, masked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--left-label", default="structure")
    parser.add_argument("--right-label", default="text")
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--paper-pools", action="store_true")
    parser.add_argument("--paper-pools-only", action="store_true")
    parser.add_argument("--same-composition", action="store_true")
    parser.add_argument("--formula-masked", action="store_true")
    args = parser.parse_args()
    if args.paper_pools_only and not args.paper_pools:
        parser.error("--paper-pools-only requires --paper-pools")
    if args.paper_pools_only and (args.formula_masked or args.same_composition):
        parser.error("paper-pools-only cannot be combined with full-population conditions")

    rows, cache_manifest, cache_manifest_path, left, right, masked = _validate(
        args.cache_dir, args.records, args.formula_masked
    )
    ids = [str(row["material_id"]) for row in rows]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    directions = (
        (left, right, f"{args.left_label}_to_{args.right_label}"),
        (right, left, f"{args.right_label}_to_{args.left_label}"),
    )
    details = []
    if not args.paper_pools_only:
        for query, target, direction in directions:
            details += paired_details(query, target, ids, direction,
                                      chunk_size=args.chunk_size, device=device)
    if masked is not None:
        masked_directions = (
            (masked[0], masked[1], f"{args.left_label}_to_{args.right_label}"),
            (masked[1], masked[0], f"{args.right_label}_to_{args.left_label}"),
        )
        for query, target, direction in masked_directions:
            details += paired_details(query, target, ids, direction,
                                      condition="formula_masked",
                                      chunk_size=args.chunk_size, device=device)
    if args.paper_pools:
        pools = _candidate_lists([str(row.get("paper_pool_id", "")) for row in rows], 1)
        if any(not pool for pool in pools):
            raise SystemExit("paper-pool evaluation requested but a row has no pool")
        for query, target, direction in directions:
            details += paired_details(query, target, ids, direction,
                                      condition="paper_candidate_pool",
                                      candidate_indices=pools,
                                      chunk_size=args.chunk_size, device=device)
    if args.same_composition:
        composition = _candidate_lists([str(row.get("formula", "")).strip() for row in rows])
        eligible = [index for index, candidates in enumerate(composition) if candidates]
        if eligible:
            candidate_lists = [values or [index] for index, values in enumerate(composition)]
            for query, target, direction in directions:
                rows_for_direction = paired_details(
                    query, target, ids, direction,
                    condition="same_composition_hard_negatives",
                    candidate_indices=candidate_lists,
                    chunk_size=args.chunk_size, device=device,
                )
                details += [rows_for_direction[index] for index in eligible]

    by_condition: dict[str, dict[str, dict]] = defaultdict(dict)
    for condition in sorted({row["condition"] for row in details}):
        for direction in sorted({row["direction"] for row in details}):
            selected = [row for row in details
                        if row["condition"] == condition and row["direction"] == direction]
            if selected:
                by_condition[condition][direction] = aggregate(selected)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / "test_metrics.json").write_text(json.dumps(by_condition, indent=2) + "\n")
    with (output / "test_query_metrics.jsonl").open("w") as handle:
        for row in details:
            handle.write(json.dumps(row) + "\n")
    provenance = {
        "schema_version": 1,
        "evaluation": "paired_material_retrieval_frozen_backbone_head_free",
        "benchmark": args.benchmark,
        "task": args.task,
        "positive_definition": "same unique material_id",
        "embedding_source": "frozen_backbone_native_pooling_and_model_prompt",
        "projection": None,
        "trained_task_head": False,
        "similarity": "cosine (L2 normalization plus dot product)",
        "tie_break": "stable target order",
        "paper_pools_only": args.paper_pools_only,
        "cache_manifest_sha256": sha256(cache_manifest_path),
        "cache_protocol": {key: cache_manifest.get(key) for key in (
            "model", "tokenizer", "pooling", "left_prefix", "right_prefix",
            "sequence_policy", "max_length", "model_window_length",
        )},
    }
    (output / "evaluation_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
