"""Cache unprojected frozen-backbone embeddings for seeded retrieval probes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from .batching import (SequentialTokenBatchSampler, context_length,
                       filter_to_context, retokenize_lengths, truncation_audit)
from .long_sequence import EarlierBatchCollator, TruncatingCollator, pool_windows
from .model import SharedTextEdgeEncoder, pool_last_hidden
from .retrieval import mask_formulas
from .train_retrieval import Records, _move, _read


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@torch.no_grad()
def encode_unprojected(backbone, pooling, rows, collator, batch_size,
                       token_budget, device, bf16, effective_max_length=None):
    backbone.eval()
    left, right = [], []
    lengths = [context_length(row, ("mat2seq", "description")) for row in rows]
    if effective_max_length is not None:
        lengths = [min(value, effective_max_length) for value in lengths]
    sampler = SequentialTokenBatchSampler(lengths, batch_size, token_budget)
    for batch in DataLoader(Records(rows), batch_sampler=sampler, collate_fn=collator):
        batch = _move(batch, device)
        values = []
        for side in ("left", "right"):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=bf16 and device.type == "cuda"):
                hidden = backbone(
                    input_ids=batch[f"{side}_input_ids"],
                    attention_mask=batch[f"{side}_attention_mask"],
                ).last_hidden_state
                windows = pool_last_hidden(
                    hidden, batch[f"{side}_attention_mask"], pooling
                )
                pooled = pool_windows(
                    windows, batch[f"{side}_owners"], batch["num_samples"]
                )
            values.append(pooled.float().cpu())
        left.append(values[0]); right.append(values[1])
    return torch.cat(left), torch.cat(right)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True)
    parser.add_argument("--audit", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--pooling", choices=("masked_mean", "cls"), default="masked_mean")
    parser.add_argument("--left-prefix", default="")
    parser.add_argument("--right-prefix", default="")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--sequence-policy", choices=("filter_window", "truncate"), default="filter_window")
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--model-window-length", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--token-budget", type=int, default=8192)
    parser.add_argument("--retokenize-lengths", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--cache-formula-masked-test", action="store_true")
    parser.add_argument("--limit-per-split", type=int, default=None)
    args = parser.parse_args()

    audit = json.loads(Path(args.audit).read_text())
    minimum_join = float(audit.get("minimum_cache_join_success_rate", .99))
    if not audit.get("training_ready") or audit.get("join_success_rate", 0) < minimum_join:
        raise SystemExit("audit blocks caching")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer or args.model, trust_remote_code=args.trust_remote_code
    )
    rows = _read(args.records)
    if args.left_prefix or args.right_prefix:
        rows = [dict(row, mat2seq=args.left_prefix + row["mat2seq"],
                     description=args.right_prefix + row["description"]) for row in rows]
    if args.retokenize_lengths:
        retokenize_lengths(rows, tokenizer, ("mat2seq", "description"))
    model_window = args.model_window_length or args.max_length
    if args.sequence_policy == "filter_window":
        kept, rejected = filter_to_context(rows, args.max_length, ("mat2seq", "description"))
        truncation = None
    else:
        kept, rejected = rows, []
        truncation = truncation_audit(rows, model_window, ("mat2seq", "description"))
    splits = {name: [row for row in kept if row["split"] == name]
              for name in ("train", "validation", "test")}
    if args.limit_per_split:
        splits = {name: values[:args.limit_per_split] for name, values in splits.items()}
    collator = (TruncatingCollator(tokenizer, model_window)
                if args.sequence_policy == "truncate"
                else EarlierBatchCollator(tokenizer, model_window))
    wrapped = SharedTextEdgeEncoder(
        args.model, 256, args.attn_implementation, projection_bias=False,
        pooling=args.pooling, trust_remote_code=args.trust_remote_code,
        adapter_path=args.adapter_path,
    ).to(device).freeze_backbone()
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    split_manifest = {}
    for split, values in splits.items():
        if not values:
            continue
        left, right = encode_unprojected(
            wrapped.backbone, args.pooling, values, collator, args.batch_size,
            args.token_budget, device, args.bf16,
            model_window if args.sequence_policy == "truncate" else None,
        )
        left_path, right_path = output / f"{split}_left.pt", output / f"{split}_right.pt"
        torch.save(left, left_path); torch.save(right, right_path)
        metadata_path = output / f"{split}_metadata.jsonl"
        with metadata_path.open("w") as handle:
            for row in values:
                handle.write(json.dumps({
                    "material_id": row["material_id"], "formula": row.get("formula", ""),
                    "mat2seq_tokens": row["mat2seq_tokens"],
                    "description_tokens": row["description_tokens"],
                }) + "\n")
        entry = {"rows": len(values), "dimension": left.shape[1],
                 "left_sha256": _sha256(left_path), "right_sha256": _sha256(right_path),
                 "metadata_sha256": _sha256(metadata_path)}
        if split == "test" and args.cache_formula_masked_test:
            masked = [dict(row, mat2seq=mask_formulas(row["mat2seq"]),
                           description=mask_formulas(row["description"])) for row in values]
            masked_left, masked_right = encode_unprojected(
                wrapped.backbone, args.pooling, masked, collator, args.batch_size,
                args.token_budget, device, args.bf16,
                model_window if args.sequence_policy == "truncate" else None,
            )
            mlp, mrp = output / "test_formula_masked_left.pt", output / "test_formula_masked_right.pt"
            torch.save(masked_left, mlp); torch.save(masked_right, mrp)
            entry["formula_masked_left_sha256"] = _sha256(mlp)
            entry["formula_masked_right_sha256"] = _sha256(mrp)
        split_manifest[split] = entry
    manifest = {
        "schema_version": 1, "cache_kind": "unprojected_frozen_backbone_pooled_embeddings",
        "records": str(Path(args.records).resolve()), "records_sha256": _sha256(Path(args.records)),
        "model": str(Path(args.model).resolve()), "tokenizer": str(Path(args.tokenizer or args.model).resolve()),
        "pooling": args.pooling, "left_prefix": args.left_prefix, "right_prefix": args.right_prefix,
        "sequence_policy": args.sequence_policy, "max_length": args.max_length,
        "model_window_length": model_window, "bf16_backbone_inference": args.bf16,
        "projection_applied": False, "normalization_applied": False,
        "filtered": len(rejected), "truncation_audit": truncation, "splits": split_manifest,
    }
    (output / "cache_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
