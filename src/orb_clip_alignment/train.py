#!/usr/bin/env python3
"""One-epoch DDP symmetric CLIP alignment of Mat2Seq ModernBERT to cached ORB."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from orb_clip_alignment.core import (  # noqa: E402
    effective_rank,
    l2_normalize,
    masked_mean_pool,
    retrieval_recall,
    symmetric_clip_loss,
    unique_structure_batches,
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--teacher-cache", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument(
        "--projection-path",
        help="Optional projection.safetensors used to continue a prior alignment run.",
    )
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--bucket-local-batches", default="1024:64,2048:32,4096:16,8192:8")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--backbone-lr", type=float, default=1e-6)
    parser.add_argument("--projection-lr", type=float, default=1e-4)
    parser.add_argument("--layerwise-lr-decay", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--val-fraction", type=float, default=0.01)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--save-fractions", default="0.25,0.50,0.75,1.00")
    parser.add_argument(
        "--epoch-offset",
        type=float,
        default=0.0,
        help="Add this value to checkpoint alignment-epoch labels.",
    )
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument(
        "--expected-num-layers",
        type=int,
        default=22,
        help="Fail closed unless the loaded backbone has this many encoder layers.",
    )
    parser.add_argument("--no-bf16", action="store_true")
    return parser.parse_args()


def rank_info() -> tuple[int, int, int]:
    return int(os.getenv("RANK", "0")), int(os.getenv("LOCAL_RANK", "0")), int(os.getenv("WORLD_SIZE", "1"))


def read_arrow(path: Path) -> list[dict[str, Any]]:
    import pyarrow as pa

    with pa.memory_map(str(path), "r") as source:
        return pa.ipc.open_file(source).read_all().to_pylist()


def load_cache(directory: Path) -> dict[str, tuple[str, int, torch.Tensor]]:
    joined: dict[str, tuple[str, int, torch.Tensor]] = {}
    arrows = sorted(directory.glob("teacher.shard*-of-*.arrow"))
    if not arrows:
        raise FileNotFoundError(f"No teacher Arrow shards under {directory}")
    expected_dim = None
    for arrow in arrows:
        tensor_path = arrow.with_suffix(".safetensors")
        rows = read_arrow(arrow)
        with safe_open(str(tensor_path), framework="pt", device="cpu") as handle:
            values = handle.get_tensor("mean_node_features")
        if len(rows) != values.shape[0]:
            raise ValueError(f"Metadata/tensor row mismatch in {arrow}")
        expected_dim = expected_dim or int(values.shape[1])
        if int(values.shape[1]) != expected_dim:
            raise ValueError("Teacher dimension differs across shards")
        for row, value in zip(rows, values, strict=True):
            record_id = str(row["record_id"])
            if record_id in joined:
                raise ValueError(f"Duplicate cache record_id: {record_id}")
            joined[record_id] = (str(row["structure_hash"]), int(row["token_count"]), value.clone())
    return joined


class AlignmentDataset(Dataset):
    def __init__(self, pairs_path: Path, cache_dir: Path):
        from datasets import load_from_disk

        pairs = load_from_disk(str(pairs_path))
        cache = load_cache(cache_dir)
        self.rows = []
        for row in pairs:
            record_id = str(row["record_id"])
            cached = cache.get(record_id)
            if cached is None:
                continue
            structure_key, cached_length, teacher = cached
            if row.get("structure_hash") is not None and str(row["structure_hash"]) != structure_key:
                raise ValueError(f"Structure hash join mismatch for {record_id}")
            pair_length = int(row["token_count"])
            if pair_length != cached_length:
                raise ValueError(f"Token count join mismatch for {record_id}: {pair_length} != {cached_length}")
            self.rows.append(
                {
                    "record_id": record_id,
                    "text": str(row["text"]),
                    "token_count": pair_length,
                    "structure_hash": structure_key,
                    "teacher": teacher,
                }
            )
        if not self.rows:
            raise ValueError("No pair/cache records joined")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def parse_buckets(value: str, max_length: int) -> list[tuple[int, int]]:
    buckets = sorted((int(a), int(b)) for a, b in (part.split(":") for part in value.split(",")))
    if not buckets or buckets[-1][0] != max_length:
        raise ValueError("The final bucket length must equal --max-length")
    if any(length < 1 or batch < 1 for length, batch in buckets):
        raise ValueError("Bucket lengths and local batches must be positive")
    return buckets


class BucketedDistributedBatchSampler(Sampler[list[int]]):
    def __init__(self, dataset: AlignmentDataset, indices: list[int], buckets, rank: int, world: int, seed: int):
        self.dataset, self.indices, self.buckets = dataset, indices, buckets
        self.rank, self.world, self.seed, self.epoch = rank, world, seed, 0
        self._batches: list[tuple[list[int], int]] = []
        self.dropped: dict[int, int] = {}
        self.set_epoch(0)

    def set_epoch(self, epoch: int):
        self.epoch = epoch
        grouped: dict[int, list[int]] = defaultdict(list)
        for index in self.indices:
            length = self.dataset.rows[index]["token_count"]
            bucket = next((limit for limit, _ in self.buckets if length <= limit), None)
            if bucket is None:
                raise ValueError(f"record exceeds max length without truncation: {length}")
            grouped[bucket].append(index)
        generated: list[tuple[list[int], int]] = []
        rng = random.Random(self.seed + epoch)
        hashes = [row["structure_hash"] for row in self.dataset.rows]
        local_by_bucket = dict(self.buckets)
        self.dropped = {}
        for bucket, indices in grouped.items():
            rng.shuffle(indices)
            global_batch = local_by_bucket[bucket] * self.world
            batches, remainder = unique_structure_batches(indices, hashes, global_batch)
            generated.extend((batch, bucket) for batch in batches)
            self.dropped[bucket] = len(remainder)
        rng.shuffle(generated)
        self._batches = generated

    @property
    def batch_audit(self):
        counts: dict[str, int] = defaultdict(int)
        for batch, bucket in self._batches:
            counts[f"max_tokens_{bucket}_global_batch_{len(batch)}"] += 1
        return {"batches": dict(counts), "dropped_remainder": self.dropped}

    def __iter__(self):
        for batch, _ in self._batches:
            local = len(batch) // self.world
            yield batch[self.rank * local : (self.rank + 1) * local]

    def __len__(self):
        return len(self._batches)


class AlignmentModel(torch.nn.Module):
    def __init__(self, model_path: str, teacher_dim: int, attn_implementation: str,
                 expected_num_layers: int):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(
            model_path, trust_remote_code=True, attn_implementation=attn_implementation
        )
        hidden = int(self.backbone.config.hidden_size)
        if hidden != 768:
            raise ValueError(f"Expected ModernBERT hidden size 768, got {hidden}")
        layers = int(getattr(self.backbone.config, "num_hidden_layers", -1))
        if layers != expected_num_layers:
            raise ValueError(
                f"Expected {expected_num_layers} encoder layers, got {layers}"
            )
        self.num_layers = layers
        self.projection = torch.nn.Linear(hidden, teacher_dim)

    def forward(self, input_ids, attention_mask):
        result = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        pooled = masked_mean_pool(result.last_hidden_state, attention_mask)
        return l2_normalize(self.projection(pooled))


def layer_index(name: str, num_layers: int) -> int:
    match = re.search(r"(?:layers|layer)\.(\d+)\.", name)
    return int(match.group(1)) if match else -1


def optimizer_groups(model: AlignmentModel, cfg):
    num_layers = model.num_layers
    groups: dict[tuple[float, float], list[torch.nn.Parameter]] = defaultdict(list)
    for name, parameter in model.backbone.named_parameters():
        idx = layer_index(name, num_layers)
        if idx >= 0:
            depth = num_layers - 1 - idx
        elif "embeddings" in name:
            depth = num_layers
        else:
            depth = 0
        lr = cfg.backbone_lr * cfg.layerwise_lr_decay**depth
        decay = 0.0 if name.endswith("bias") or "norm" in name.lower() else cfg.weight_decay
        groups[(lr, decay)].append(parameter)
    for name, parameter in model.projection.named_parameters():
        decay = 0.0 if name.endswith("bias") else cfg.weight_decay
        groups[(cfg.projection_lr, decay)].append(parameter)
    return [{"params": params, "lr": lr, "weight_decay": decay} for (lr, decay), params in groups.items()]


def collator(tokenizer, max_length: int):
    def collate(rows):
        encoded = tokenizer(
            [row["text"] for row in rows], padding=True, truncation=False, return_tensors="pt"
        )
        observed = int(encoded["attention_mask"].sum(dim=1).max())
        if observed > max_length:
            raise RuntimeError(f"zero-truncation violation: tokenized length {observed} > {max_length}")
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "teacher": torch.stack([row["teacher"] for row in rows]),
            "record_id": [row["record_id"] for row in rows],
        }

    return collate


def split_indices(dataset: AlignmentDataset, val_fraction: float):
    train, val = [], []
    threshold = int(val_fraction * 10_000)
    import hashlib

    for index, row in enumerate(dataset.rows):
        bucket = int(hashlib.sha256(row["structure_hash"].encode()).hexdigest(), 16) % 10_000
        (val if bucket < threshold else train).append(index)
    return train, val


def save_checkpoint(output: Path, label: str, model, tokenizer, optimizer, scheduler, step: int, cfg):
    rank, _, _ = rank_info()
    if rank != 0:
        return
    raw = model.module if isinstance(model, DistributedDataParallel) else model
    destination = output / "checkpoints" / label
    hf = destination / "hf_backbone"
    hf.mkdir(parents=True, exist_ok=True)
    raw.backbone.save_pretrained(hf, safe_serialization=True)
    tokenizer.save_pretrained(hf)
    save_file(raw.projection.state_dict(), str(destination / "projection.safetensors"))
    torch.save(
        {"step": step, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()},
        destination / "training_state.pt",
    )
    (destination / "alignment_config.json").write_text(
        json.dumps(vars(cfg) | {"step": step, "setting": "unrestricted pretrained-teacher"}, indent=2, sort_keys=True) + "\n"
    )


@torch.no_grad()
def validate(model, dataset, indices, tokenizer, max_length, device, bf16):
    raw = model.module if isinstance(model, DistributedDataParallel) else model
    raw.eval()
    chosen = indices[: min(4096, len(indices))]
    student, teacher = [], []
    loader = DataLoader(
        dataset, batch_size=16, sampler=chosen, collate_fn=collator(tokenizer, max_length), num_workers=0
    )
    losses = []
    for batch in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            text = raw(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        target = l2_normalize(batch["teacher"].to(device))
        logits = text @ target.T / 0.2
        labels = torch.arange(text.shape[0], device=device)
        losses.append(float(torch.nn.functional.cross_entropy(logits, labels)))
        student.append(text.cpu())
        teacher.append(target.cpu())
    s, t = torch.cat(student), torch.cat(teacher)
    return {
        "validation_text_to_orb_loss": sum(losses) / len(losses),
        **retrieval_recall(s, t),
        "student_effective_rank": effective_rank(s),
        "teacher_effective_rank": effective_rank(t),
        "examples": len(chosen),
    }


def main() -> int:
    cfg = arguments()
    rank, local_rank, world = rank_info()
    distributed = world > 1
    if distributed:
        torch.distributed.init_process_group("nccl")
    if not torch.cuda.is_available():
        raise SystemExit("Alignment training must run on a CUDA compute node")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    random.seed(cfg.seed + rank)
    torch.manual_seed(cfg.seed + rank)

    dataset = AlignmentDataset(Path(cfg.pairs), Path(cfg.teacher_cache))
    train_indices, val_indices = split_indices(dataset, cfg.val_fraction)
    validation_indices = val_indices or train_indices
    buckets = parse_buckets(cfg.bucket_local_batches, cfg.max_length)
    sampler = BucketedDistributedBatchSampler(dataset, train_indices, buckets, rank, world, cfg.seed)
    tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer_path, trust_remote_code=True)
    teacher_dim = int(dataset.rows[0]["teacher"].numel())
    model = AlignmentModel(
        cfg.model_path,
        teacher_dim,
        cfg.attn_implementation,
        cfg.expected_num_layers,
    ).to(device)
    if cfg.projection_path:
        from safetensors.torch import load_file

        model.projection.load_state_dict(load_file(cfg.projection_path, device=str(device)))
    model.backbone.gradient_checkpointing_enable()
    if distributed:
        model = DistributedDataParallel(model, device_ids=[local_rank])
    optimizer = torch.optim.AdamW(optimizer_groups(model.module if distributed else model, cfg))
    total_steps = min(len(sampler), cfg.max_steps) if cfg.max_steps else len(sampler)
    if total_steps < 1:
        raise SystemExit("Sampler produced no full duplicate-safe global batches")
    warmup = round(total_steps * cfg.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup, total_steps)
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collator(tokenizer, cfg.max_length),
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    fractions = sorted(float(x) for x in cfg.save_fractions.split(","))
    save_steps = {max(1, math.ceil(total_steps * fraction)): fraction for fraction in fractions}
    output = Path(cfg.output_dir)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        (output / "batch_audit.json").write_text(json.dumps(sampler.batch_audit, indent=2, sort_keys=True) + "\n")
        print(
            json.dumps(
                {"world_size": world, "total_steps": total_steps, "batch_audit": sampler.batch_audit},
                sort_keys=True,
            ),
            flush=True,
        )
    bf16 = not cfg.no_bf16
    initial_metrics = None
    if rank == 0:
        initial_metrics = validate(model, dataset, validation_indices, tokenizer, cfg.max_length, device, bf16)
        (output / "initial_validation.json").write_text(
            json.dumps(initial_metrics, indent=2, sort_keys=True) + "\n"
        )
    if distributed:
        torch.distributed.barrier()
    model.train()
    running = []
    for step, batch in enumerate(loader, start=1):
        if step > total_steps:
            break
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            student = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            teacher = l2_normalize(batch["teacher"].to(device))
            loss, parts = symmetric_clip_loss(student, teacher, cfg.temperature)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(loss) or not torch.isfinite(grad_norm):
            raise RuntimeError(f"non-finite loss/gradient at step {step}: {loss=} {grad_norm=}")
        optimizer.step()
        scheduler.step()
        running.append(float(loss.detach()))
        if rank == 0 and (step == 1 or step % 20 == 0):
            print(
                json.dumps(
                    {
                        "step": step,
                        "loss": running[-1],
                        "text_to_orb": float(parts["text_to_orb"]),
                        "orb_to_text": float(parts["orb_to_text"]),
                        "grad_norm": float(grad_norm),
                        "local_batch": int(student.shape[0]),
                        "global_batch": int(student.shape[0] * world),
                        "max_cuda_bytes": torch.cuda.max_memory_allocated(device),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        if step in save_steps:
            alignment_epoch = cfg.epoch_offset + save_steps[step]
            save_checkpoint(output, f"alignment_epoch_{alignment_epoch:.2f}", model, tokenizer, optimizer, scheduler, step, cfg)
        if distributed:
            torch.distributed.barrier()
    if distributed:
        torch.distributed.barrier()
    if rank == 0:
        metrics = validate(model, dataset, validation_indices, tokenizer, cfg.max_length, device, bf16)
        metrics.update(
            {
                "initial_validation": initial_metrics,
                "validation_loss_change": metrics["validation_text_to_orb_loss"]
                - initial_metrics["validation_text_to_orb_loss"],
                "mean_train_loss": sum(running) / len(running),
                "steps": len(running),
                "setting": "unrestricted pretrained-teacher",
                "zero_truncation_verified": True,
            }
        )
        (output / "alignment_report.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
        (output / "ALIGNMENT_STAGE_REPORT.md").write_text(
            "# ORB–Mat2Seq alignment stage\n\n"
            "Setting: **unrestricted pretrained-teacher**. The run optimized one epoch of "
            "symmetric CLIP loss only and exported the updated Hugging Face backbone plus "
            "the audit projection.\n\n"
            f"- Steps: {metrics['steps']:,}\n"
            f"- Validation loss: {initial_metrics['validation_text_to_orb_loss']:.6f} → "
            f"{metrics['validation_text_to_orb_loss']:.6f}\n"
            f"- Recall@1 / Recall@5: {metrics['recall_at_1']:.6f} / {metrics['recall_at_5']:.6f}\n"
            f"- Student effective rank: {metrics['student_effective_rank']:.3f}\n"
            "- Truncated examples: 0\n"
        )
        print(json.dumps(metrics, sort_keys=True), flush=True)
    if distributed:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
