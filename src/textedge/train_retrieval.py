"""Four-GPU TextEdge symmetric-CLIP training and isolated test evaluation."""

from __future__ import annotations
import argparse, datetime, hashlib, json, math, os, random
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from .batching import (DistributedLengthTokenBatchSampler, SequentialTokenBatchSampler,
                       context_length, filter_to_context, retokenize_lengths,
                       truncation_audit)
from .long_sequence import EarlierBatchCollator, TruncatingCollator
from .losses import symmetric_clip_loss
from .polyhn import KINDS_BY_MODE, PolyHNCollator, hard_negative_margin_loss
from .model import BackboneMeanEncoder, SharedTextEdgeEncoder
from .retrieval import (bidirectional_metrics, bidirectional_query_details, mask_formulas,
                        same_composition_metrics, same_composition_query_details)


class Records(Dataset):
    def __init__(self, rows): self.rows = rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, i): return self.rows[i]


def _read(path): return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
def _move(batch, device): return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def tensors_are_finite(values) -> bool:
    return all(not torch.is_tensor(value) or bool(torch.isfinite(value).all().item())
               for value in values)


def module_is_finite(module) -> bool:
    return tensors_are_finite(parameter.detach() for parameter in module.parameters())


def all_ranks_true(value: bool, device: torch.device) -> bool:
    flag = torch.tensor(int(value), device=device, dtype=torch.int32)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item())


def write_numerical_failure(output, rank, step, epoch, stage, batch,
                            loss=None, grad_norm=None, module=None,
                            representations=None):
    payload = {
        "schema_version": 1,
        "rank": rank,
        "step": step,
        "epoch": epoch,
        "stage": stage,
        "material_ids": [str(value) for value in batch.get("material_ids", [])],
        "left_token_counts": batch["left_attention_mask"].sum(1).detach().cpu().tolist(),
        "right_token_counts": batch["right_attention_mask"].sum(1).detach().cpu().tolist(),
        "loss": None if loss is None or not torch.isfinite(loss.detach()) else float(loss.detach()),
        "grad_norm": (None if grad_norm is None or not math.isfinite(float(grad_norm))
                      else float(grad_norm)),
    }
    if module is not None:
        bad_gradients = []
        finite_gradient_max_abs = 0.0
        for name, parameter in module.named_parameters():
            if parameter.grad is None:
                continue
            gradient = parameter.grad.detach()
            finite = torch.isfinite(gradient)
            finite_count = int(finite.sum().item())
            if finite_count:
                finite_gradient_max_abs = max(
                    finite_gradient_max_abs,
                    float(gradient[finite].float().abs().max().item()),
                )
            if finite_count != gradient.numel():
                bad_gradients.append({
                    "name": name,
                    "elements": gradient.numel(),
                    "non_finite_elements": gradient.numel() - finite_count,
                })
        payload["bad_gradient_tensors"] = bad_gradients
        payload["finite_gradient_max_abs"] = finite_gradient_max_abs
    if representations is not None:
        payload["representation_gradients"] = []
        for name, representation in representations:
            gradient = representation.grad
            if gradient is None:
                payload["representation_gradients"].append({"name": name, "gradient": None})
                continue
            finite = torch.isfinite(gradient)
            payload["representation_gradients"].append({
                "name": name,
                "elements": gradient.numel(),
                "non_finite_elements": gradient.numel() - int(finite.sum().item()),
                "finite_max_abs": (float(gradient[finite].float().abs().max().item())
                                   if bool(finite.any().item()) else None),
            })
    path = output / f"numerical_failure_rank{rank}.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")


def save_finite_state(module, path):
    if not module_is_finite(module):
        raise FloatingPointError("refusing to save a checkpoint containing non-finite parameters")
    torch.save(module.state_dict(), path)


def export_backbone(raw_model, tokenizer, output):
    """Export a reloadable backbone, including an active AdapterHub adapter."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    adapter_name = getattr(raw_model, "loaded_adapter_name", None)
    if adapter_name:
        # Adapter-backed models have shared tensors that are not accepted by
        # the default safetensors exporter.  Keep base and adapter artifacts
        # separate so downstream AutoAdapterModel loading is unambiguous.
        raw_model.backbone.save_pretrained(output, safe_serialization=False)
        adapter_output = output / "retrieval_adapter"
        raw_model.backbone.save_adapter(
            adapter_output, adapter_name, use_safetensors=False
        )
        if not (adapter_output / "adapter_config.json").is_file():
            raise RuntimeError("adapter export did not write adapter_config.json")
    else:
        raw_model.backbone.save_pretrained(output)
    tokenizer.save_pretrained(output)


def apply_reference_context_filter(rows, path):
    """Reuse a prior run's exact split/material eligibility before retokenizing."""
    if path is None:
        return rows, None
    reference_path = Path(path)
    reference = json.loads(reference_path.read_text())
    excluded = {
        (str(row["split"]), str(row["material_id"]))
        for row in reference.get("filtered_rows", [])
    }
    if not excluded:
        raise ValueError("reference context filter contains no filtered_rows")
    observed = {
        (str(row["split"]), str(row["material_id"]))
        for row in rows
        if (str(row["split"]), str(row["material_id"])) in excluded
    }
    missing = excluded - observed
    if missing:
        preview = sorted(missing)[:5]
        raise ValueError(f"reference context exclusions are absent from records: {preview}")
    kept = [
        row for row in rows
        if (str(row["split"]), str(row["material_id"])) not in excluded
    ]
    by_split = {
        split: sum(key[0] == split for key in excluded)
        for split in sorted({key[0] for key in excluded})
    }
    report = {
        "path": str(reference_path.resolve()),
        "sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        "reference_max_length": reference.get("max_length"),
        "excluded": len(excluded),
        "excluded_by_split": by_split,
    }
    return kept, report


@torch.no_grad()
def encode_rows(module, rows, collator, max_batch_size, token_budget, device,
                use_bf16=False, effective_max_length=None):
    module.eval(); left, right = [], []
    lengths = [context_length(row, ("mat2seq", "description")) for row in rows]
    if effective_max_length is not None:
        lengths = [min(length, effective_max_length) for length in lengths]
    batches = SequentialTokenBatchSampler(lengths, max_batch_size, token_budget)
    for batch in DataLoader(Records(rows), batch_sampler=batches, collate_fn=collator):
        batch = _move(batch, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
            a, b = module(batch)
        left.append(a.float().cpu()); right.append(b.float().cpu())
    return torch.cat(left).numpy(), torch.cat(right).numpy()


def evaluate(module, rows, collator, batch_size, token_budget, device, diagnostics=False,
             use_bf16=False, return_query_details=False, effective_max_length=None):
    left, right = encode_rows(
        module, rows, collator, batch_size, token_budget, device, use_bf16,
        effective_max_length,
    )
    material_ids = [row["material_id"] for row in rows]
    output = bidirectional_metrics(left, right, material_ids=material_ids)
    query_details = bidirectional_query_details(left, right, material_ids) if return_query_details else None
    if diagnostics:
        masked_rows = [dict(row, mat2seq=mask_formulas(row["mat2seq"]), description=mask_formulas(row["description"])) for row in rows]
        masked_left, masked_right = encode_rows(
            module, masked_rows, collator, batch_size, token_budget, device,
            use_bf16, effective_max_length,
        )
        output["formula_masked"] = bidirectional_metrics(
            masked_left, masked_right, material_ids=material_ids
        )
        if return_query_details:
            query_details.extend(bidirectional_query_details(
                masked_left, masked_right, material_ids, condition="formula_masked"
            ))
        compositions = [row.get("formula", "") for row in rows]; scores = left @ right.T
        output["same_composition_hard_negatives"] = same_composition_metrics(
            scores, compositions, material_ids=material_ids
        )
        if return_query_details:
            query_details.extend(same_composition_query_details(scores, compositions, material_ids))
    return (output, query_details) if return_query_details else output


def main():
    p = argparse.ArgumentParser(description="TextEdge bidirectional Mat2Seq-description retrieval")
    p.add_argument("--records", required=True); p.add_argument("--audit", required=True); p.add_argument("--model", required=True); p.add_argument("--tokenizer", default=None); p.add_argument("--output-dir", required=True)
    p.add_argument("--use-slow-tokenizer", action="store_true")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--adapter-path", default=None)
    p.add_argument("--left-prefix", default="")
    p.add_argument("--right-prefix", default="")
    p.add_argument(
        "--reference-context-filter", default=None,
        help="reuse split/material exclusions from an earlier context_filter.json",
    )
    p.add_argument("--batch-size", type=int, default=16); p.add_argument("--epochs", type=int, default=3); p.add_argument("--temperature", type=float, default=.07)
    p.add_argument("--backbone-lr", type=float, default=2e-6); p.add_argument("--projection-lr", type=float, default=1e-4); p.add_argument("--weight-decay", type=float, default=.01)
    p.add_argument("--max-length", type=int, default=8192); p.add_argument("--window-overlap", type=int, default=512); p.add_argument("--patience", type=int, default=3)
    p.add_argument("--model-window-length", type=int, default=None)
    p.add_argument("--sequence-policy", choices=("filter_window", "truncate"), default="filter_window")
    p.add_argument("--pooling", choices=("masked_mean", "cls"), default="masked_mean")
    p.add_argument("--retokenize-lengths", action="store_true")
    p.add_argument("--token-budget", type=int, default=8192); p.add_argument("--eval-token-budget", type=int, default=8192)
    p.add_argument("--bf16", action="store_true"); p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--max-grad-norm", type=float, default=0.0,
                   help="clip global gradient norm when positive")
    p.add_argument("--warmup-ratio", type=float, default=0.0)
    p.add_argument("--log-every", type=int, default=0,
                   help="emit rank-0 finite training diagnostics every N steps")
    p.add_argument("--parameter-finite-check-interval", type=int, default=0,
                   help="scan all parameters after every N optimizer steps")
    p.add_argument("--initial-validation-limit", type=int, default=None,
                   help="diagnostic-only cap; never use for a scientific run")
    p.add_argument("--freeze-backbone", action="store_true",
                   help="keep the backbone fixed/eval and optimize only the shared projection")
    p.add_argument("--projection-no-bias", action="store_true",
                   help="use a bias-free shared linear projection")
    p.add_argument("--projection-free", action="store_true",
                   help="omit the projection and optimize the backbone directly")
    p.add_argument("--skip-test", action="store_true",
                   help="train/select/export without evaluating the test split")
    p.add_argument("--hard-negative-mode", choices=tuple(KINDS_BY_MODE), default=None)
    p.add_argument("--hard-negative-weight", type=float, default=1.0)
    p.add_argument("--hard-negative-margin", type=float, default=.1)
    p.add_argument("--save-each-epoch", action="store_true",
                   help="export an exact HF backbone after every complete training epoch")
    p.add_argument("--seed", type=int, default=42); p.add_argument("--max-train-steps", type=int, default=None); p.add_argument("--attn-implementation", default="sdpa")
    p.add_argument("--limit-per-split", type=int, default=None, help="smoke-only deterministic cap")
    args = p.parse_args(); audit = json.loads(Path(args.audit).read_text())
    if args.max_grad_norm < 0: raise SystemExit("--max-grad-norm must be non-negative")
    if not 0 <= args.warmup_ratio < 1: raise SystemExit("--warmup-ratio must be in [0,1)")
    if args.log_every < 0 or args.parameter_finite_check_interval < 0:
        raise SystemExit("diagnostic intervals must be non-negative")
    if args.initial_validation_limit is not None and args.initial_validation_limit < 1:
        raise SystemExit("--initial-validation-limit must be positive")
    if not audit.get("training_ready") or audit.get("join_success_rate", 0) < .99: raise SystemExit("audit blocks training: structure join success must be >=99%")
    local_rank = int(os.environ.get("LOCAL_RANK", 0)); distributed = "RANK" in os.environ
    if torch.cuda.is_available(): torch.cuda.set_device(local_rank)
    if distributed: dist.init_process_group("nccl", timeout=datetime.timedelta(hours=2)); rank, world = dist.get_rank(), dist.get_world_size()
    else: rank, world = 0, 1
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"); torch.manual_seed(args.seed + rank)
    print(json.dumps({"rank": rank, "local_rank": local_rank, "world_size": world,
                      "cuda_device_count": torch.cuda.device_count(), "device": str(device)}), flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer or args.model, use_fast=not args.use_slow_tokenizer,
        trust_remote_code=args.trust_remote_code,
    )
    rows = _read(args.records)
    rows, reference_context_filter = apply_reference_context_filter(
        rows, args.reference_context_filter
    )
    if args.left_prefix or args.right_prefix:
        rows = [dict(row, mat2seq=args.left_prefix + row["mat2seq"],
                     description=args.right_prefix + row["description"]) for row in rows]
    if args.retokenize_lengths:
        retokenize_lengths(rows, tokenizer, ("mat2seq", "description"))
    if args.sequence_policy == "filter_window":
        kept, rejected = filter_to_context(rows, args.max_length, ("mat2seq", "description"))
        length_report = None
    else:
        kept, rejected = rows, []
        length_report = truncation_audit(
            rows, args.model_window_length or args.max_length,
            ("mat2seq", "description"),
        )
    splits = {name: [r for r in kept if r["split"] == name] for name in ("train", "validation", "test")}
    if args.limit_per_split:
        if args.hard_negative_mode:
            allowed = KINDS_BY_MODE[args.hard_negative_mode]
            eligible = [row for row in splits["train"]
                        if any(item.get("kind") in allowed for item in row.get("hard_negatives", []))]
            ordinary = [row for row in splits["train"] if row not in eligible]
            hard_cap = max(1, args.limit_per_split // 2)
            splits["train"] = (eligible[:hard_cap] + ordinary)[:args.limit_per_split]
        else:
            splits["train"] = splits["train"][:args.limit_per_split]
        splits["validation"] = splits["validation"][:args.limit_per_split]
        splits["test"] = splits["test"][:args.limit_per_split]
    validation_rows = (splits["validation"][:args.initial_validation_limit]
                       if args.initial_validation_limit else splits["validation"])
    model_window_length = args.model_window_length or args.max_length
    collator = (
        TruncatingCollator(tokenizer, model_window_length)
        if args.sequence_policy == "truncate"
        else EarlierBatchCollator(tokenizer, model_window_length)
    )
    train_collator = collator
    if args.hard_negative_mode:
        if args.sequence_policy != "filter_window":
            raise SystemExit("PolyHN currently requires the audited no-truncation filter policy")
        train_collator = PolyHNCollator(tokenizer, model_window_length, args.hard_negative_mode)
        allowed = KINDS_BY_MODE[args.hard_negative_mode]
        eligible_train = sum(any(item.get("kind") in allowed for item in row.get("hard_negatives", []))
                             for row in splits["train"])
        if eligible_train == 0:
            raise SystemExit("PolyHN mode requested but no training rows contain hard negatives")
    if args.freeze_backbone and args.projection_free:
        raise SystemExit("--freeze-backbone and --projection-free are mutually exclusive")
    if args.projection_free:
        raw_model = BackboneMeanEncoder(
            args.model, args.attn_implementation, pooling=args.pooling,
            trust_remote_code=args.trust_remote_code, adapter_path=args.adapter_path,
        ).to(device)
    else:
        raw_model = SharedTextEdgeEncoder(
            args.model, 256, args.attn_implementation,
            projection_bias=not args.projection_no_bias, pooling=args.pooling
            , trust_remote_code=args.trust_remote_code, adapter_path=args.adapter_path
        ).to(device)
    if args.freeze_backbone:
        raw_model.freeze_backbone()
    if args.gradient_checkpointing:
        if args.freeze_backbone:
            raise SystemExit("gradient checkpointing is not used with a frozen backbone")
        raw_model.enable_gradient_checkpointing()
    model = DDP(raw_model, device_ids=[local_rank]) if distributed else raw_model
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True); best_path = output / "best.pt"
    initial_score = None
    if rank == 0:
        training_kind = (
            "projection_free_backbone_contrastive_alignment" if args.projection_free
            else "frozen_backbone_contrastive_linear_probe" if args.freeze_backbone
            else "full_contrastive_finetuning"
        )
        projection = None if args.projection_free else {
            "type": "shared_linear", "input_dim": raw_model.backbone.config.hidden_size,
            "output_dim": 256, "bias": raw_model.projection.bias is not None
        }
        provenance = {
            "schema_version": 1,
            "training": training_kind,
            "model": str(Path(args.model).resolve()),
            "tokenizer": str(Path(args.tokenizer or args.model).resolve()),
            "tokenizer_backend": "slow" if args.use_slow_tokenizer else "fast",
            "pooling": args.pooling,
            "left_prefix": args.left_prefix,
            "right_prefix": args.right_prefix,
            "reference_context_filter": reference_context_filter,
            "trust_remote_code": args.trust_remote_code,
            "adapter_path": args.adapter_path,
            "hard_negative_mode": args.hard_negative_mode,
            "hard_negative_weight": args.hard_negative_weight,
            "hard_negative_margin": args.hard_negative_margin,
            "save_each_epoch": args.save_each_epoch,
            "projection": projection,
            "normalization": "l2",
            "backbone_frozen": args.freeze_backbone,
            "backbone_trainable_parameters": sum(p.numel() for p in raw_model.backbone.parameters() if p.requires_grad),
            "frozen_unused_backbone_parameters": raw_model.frozen_unused_backbone_parameters,
            "projection_trainable_parameters": 0 if args.projection_free else sum(p.numel() for p in raw_model.projection.parameters() if p.requires_grad),
            "temperature": args.temperature,
            "backbone_lr": 0.0 if args.freeze_backbone else args.backbone_lr,
            "projection_lr": None if args.projection_free else args.projection_lr,
            "max_grad_norm": args.max_grad_norm,
            "warmup_ratio": args.warmup_ratio,
            "pooling_accumulation_dtype": "float32",
            "contrastive_normalization_dtype": "float32",
            "non_finite_policy": "fail_closed",
            "initial_validation_limit": args.initial_validation_limit,
            "epochs": args.epochs,
            "seed": args.seed,
            "test_evaluation_enabled": not args.skip_test,
            "context_limit": args.max_length,
            "model_window_length": model_window_length,
            "sequence_policy": args.sequence_policy,
            "token_lengths_recomputed": args.retokenize_lengths,
            "collator_class": type(collator).__name__,
            "training_collator_class": type(train_collator).__name__,
            "eligible_hard_negative_train_rows": eligible_train if args.hard_negative_mode else 0,
        }
        if args.freeze_backbone and provenance["backbone_trainable_parameters"] != 0:
            raise RuntimeError("frozen-backbone invariant failed")
        (output / "training_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
        filter_report = {"max_length": args.max_length, "model_window_length": model_window_length,
                         "sequence_policy": args.sequence_policy,
                         "token_lengths_recomputed": args.retokenize_lengths,
                         "kept": len(kept), "filtered": len(rejected),
                         "filtered_by_split": {name: sum(r["split"] == name for r in rejected) for name in splits},
                         "filtered_rows": rejected, "truncation_audit": length_report}
        (output / "context_filter.json").write_text(json.dumps(filter_report, indent=2) + "\n")
        initial = evaluate(
            raw_model, validation_rows, collator, args.batch_size,
            args.eval_token_budget, device, use_bf16=args.bf16,
            effective_max_length=model_window_length if args.sequence_policy == "truncate" else None,
        )
        initial_score = float(initial["selection_mrr@10"])
        initial_name = (
            "initial_projection_free_validation_metrics.json" if args.projection_free
            else "initial_random_projection_validation_metrics.json" if args.freeze_backbone
            else "zero_shot_validation_metrics.json"
        )
        (output / initial_name).write_text(json.dumps(initial, indent=2) + "\n")
        initial_state = (raw_model.projection if args.freeze_backbone else raw_model)
        save_finite_state(initial_state, best_path)
    if distributed: dist.barrier()
    initial_state = [initial_score] if rank == 0 else [None]
    if distributed: dist.broadcast_object_list(initial_state, src=0)
    initial_score = float(initial_state[0])
    groups = (raw_model.parameter_groups(args.backbone_lr, args.weight_decay)
              if args.projection_free else
              raw_model.parameter_groups(args.backbone_lr, args.projection_lr, args.weight_decay))
    optimizer = torch.optim.AdamW(groups)
    lengths = [context_length(row, ("mat2seq", "description")) for row in splits["train"]]
    if args.sequence_policy == "truncate":
        lengths = [min(length, model_window_length) for length in lengths]
    sampler = DistributedLengthTokenBatchSampler(lengths, args.batch_size, args.token_budget, rank, world, args.seed)
    loader = DataLoader(Records(splits["train"]), batch_sampler=sampler, collate_fn=train_collator)
    total_steps = args.max_train_steps or len(loader) * args.epochs
    warmup_steps = int(round(total_steps * args.warmup_ratio))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    eval_every = max(1, math.ceil(len(loader) / 4))
    best, stale, step, stop = initial_score, 0, 0, False
    history = [{"step": 0, "epoch": 0, "validation": {"selection_mrr@10": initial_score}}]
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch); model.train()
        for batch in loader:
            batch = _move(batch, device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=args.bf16 and device.type == "cuda"):
                encoded = model(batch)
                if args.hard_negative_mode and len(encoded) == 3:
                    left, right, negative = encoded
                    clip_loss = symmetric_clip_loss(left, right, args.temperature, gather=True)
                    hn_loss = hard_negative_margin_loss(
                        left, right, negative, batch["negative_anchor_owners"],
                        args.temperature, args.hard_negative_margin, batch["negative_active"],
                    )
                    loss = clip_loss + args.hard_negative_weight * hn_loss
                else:
                    left, right = encoded
                    clip_loss = loss = symmetric_clip_loss(left, right, args.temperature, gather=True)
                    hn_loss = loss.detach().new_zeros(())
            left.retain_grad(); right.retain_grad()
            forward_finite = tensors_are_finite((*encoded, loss))
            if not all_ranks_true(forward_finite, device):
                write_numerical_failure(output, rank, step + 1, epoch + 1,
                                        "forward_or_loss", batch, loss=loss,
                                        module=raw_model)
                raise FloatingPointError("non-finite encoder output or contrastive loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            local_gradients_finite = tensors_are_finite(
                parameter.grad for parameter in raw_model.parameters()
                if parameter.grad is not None
            )
            if not all_ranks_true(local_gradients_finite, device):
                write_numerical_failure(
                    output, rank, step + 1, epoch + 1, "backward_pre_clip",
                    batch, loss=loss, module=raw_model,
                    representations=(("left", left), ("right", right)),
                )
                raise FloatingPointError("non-finite gradients before clipping")
            if args.max_grad_norm > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    raw_model.parameters(), args.max_grad_norm,
                    error_if_nonfinite=False,
                )
            else:
                squared = [parameter.grad.detach().float().norm().square()
                           for parameter in raw_model.parameters()
                           if parameter.grad is not None]
                grad_norm = torch.stack(squared).sum().sqrt() if squared else loss.new_zeros(())
            gradients_finite = math.isfinite(float(grad_norm.detach()))
            if not all_ranks_true(gradients_finite, device):
                write_numerical_failure(output, rank, step + 1, epoch + 1,
                                        "backward", batch, loss=loss,
                                        grad_norm=grad_norm.detach(), module=raw_model,
                                        representations=(("left", left), ("right", right)))
                raise FloatingPointError("non-finite gradient norm")
            optimizer.step(); scheduler.step(); step += 1
            if (args.parameter_finite_check_interval and
                    step % args.parameter_finite_check_interval == 0):
                parameters_finite = module_is_finite(raw_model)
                if not all_ranks_true(parameters_finite, device):
                    write_numerical_failure(output, rank, step, epoch + 1,
                                            "optimizer", batch, loss=loss,
                                            grad_norm=grad_norm.detach(), module=raw_model)
                    raise FloatingPointError("optimizer produced non-finite parameters")
            if rank == 0 and args.log_every and step % args.log_every == 0:
                print(json.dumps({
                    "step": step, "epoch": epoch + 1,
                    "loss": float(loss.detach()),
                    "grad_norm": float(grad_norm.detach()),
                    "learning_rate": scheduler.get_last_lr()[0],
                    "left_min_norm": float(left.detach().float().norm(dim=-1).min()),
                    "right_min_norm": float(right.detach().float().norm(dim=-1).min()),
                }), flush=True)
            if step % eval_every == 0:
                if distributed: dist.barrier()
                score = None
                if rank == 0:
                    metrics = evaluate(raw_model, validation_rows, collator, args.batch_size, args.eval_token_budget, device, use_bf16=args.bf16, effective_max_length=model_window_length if args.sequence_policy == "truncate" else None); score = metrics["selection_mrr@10"]
                    history.append({"step": step, "epoch": epoch + 1, "loss": loss.detach().item(),
                                    "clip_loss": clip_loss.detach().item(), "hard_negative_loss": hn_loss.detach().item(),
                                    "validation": metrics})
                    if score > best:
                        best, stale = score, 0
                        selected = raw_model.projection if args.freeze_backbone else raw_model
                        save_finite_state(selected, best_path)
                    else: stale += 1
                state = [best, stale] if rank == 0 else [None, None]
                if distributed: dist.broadcast_object_list(state, src=0)
                best, stale = state; stop = stale >= args.patience
                model.train()
            if args.max_train_steps and step >= args.max_train_steps and step % eval_every != 0:
                if distributed: dist.barrier()
                if rank == 0:
                    metrics = evaluate(raw_model, validation_rows, collator, args.batch_size, args.eval_token_budget, device, use_bf16=args.bf16, effective_max_length=model_window_length if args.sequence_policy == "truncate" else None)
                    best = metrics["selection_mrr@10"]; history.append({"step": step, "epoch": epoch + 1, "loss": loss.detach().item(), "validation": metrics})
                    selected = raw_model.projection if args.freeze_backbone else raw_model
                    save_finite_state(selected, best_path)
                state = [best, 0] if rank == 0 else [None, None]
                if distributed: dist.broadcast_object_list(state, src=0)
                best, stale = state
            if stop or (args.max_train_steps and step >= args.max_train_steps): break
        completed_epoch = not stop and not (args.max_train_steps and step >= args.max_train_steps)
        if args.save_each_epoch and completed_epoch:
            if distributed: dist.barrier()
            if rank == 0:
                epoch_output = output / "checkpoints" / f"epoch_{epoch + 1}"
                backbone_output = epoch_output / "hf_backbone"
                backbone_output.mkdir(parents=True, exist_ok=True)
                export_backbone(raw_model, tokenizer, backbone_output)
                (epoch_output / "checkpoint_metadata.json").write_text(json.dumps({
                    "schema_version": 1,
                    "epoch": epoch + 1,
                    "optimizer_step": step,
                    "exact_complete_epoch": True,
                    "hard_negative_mode": args.hard_negative_mode,
                    "validation_best_mrr@10_so_far": best,
                    "parent_model": str(Path(args.model).resolve()),
                }, indent=2) + "\n")
            if distributed: dist.barrier()
        if stop or (args.max_train_steps and step >= args.max_train_steps): break
    if distributed: dist.barrier()
    best_state = torch.load(best_path, map_location=device, weights_only=True)
    if args.freeze_backbone:
        raw_model.projection.load_state_dict(best_state)
    else:
        raw_model.load_state_dict(best_state)
    if rank == 0:
        (output / "validation_history.json").write_text(json.dumps(history, indent=2) + "\n")
        if not args.skip_test:
            test = evaluate(raw_model, splits["test"], collator, args.batch_size, args.eval_token_budget, device, diagnostics=True, use_bf16=args.bf16, effective_max_length=model_window_length if args.sequence_policy == "truncate" else None)  # one formal test stage
            (output / "test_metrics.json").write_text(json.dumps(test, indent=2) + "\n")
        if not args.freeze_backbone:
            export_backbone(raw_model, tokenizer, output / "hf_backbone")
        if not args.projection_free:
            torch.save(raw_model.projection.state_dict(), output / "projection.pt")
    if distributed: dist.destroy_process_group()


if __name__ == "__main__": main()
