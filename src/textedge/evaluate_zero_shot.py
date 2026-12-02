"""Projection-free TextEdge zero-shot retrieval on fixed validation/test splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from .batching import filter_to_context, retokenize_lengths, truncation_audit
from .long_sequence import EarlierBatchCollator, TruncatingCollator, WindowCollator
from .model import BackboneMeanEncoder, SharedTextEdgeEncoder
from .train_retrieval import _read, evaluate


def main():
    parser = argparse.ArgumentParser(
        description="Clean frozen-backbone TextEdge zero-shot retrieval"
    )
    parser.add_argument("--records", required=True)
    parser.add_argument("--audit", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--use-slow-tokenizer", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--left-prefix", default="")
    parser.add_argument("--right-prefix", default="")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--token-budget", type=int, default=8192)
    parser.add_argument("--window-overlap", type=int, default=512)
    parser.add_argument("--model-window-length", type=int, default=None)
    parser.add_argument(
        "--sequence-policy", choices=("filter_window", "truncate"),
        default="filter_window",
        help="legacy hard-filter/window behavior or one native window with tail truncation",
    )
    parser.add_argument("--pooling", choices=("masked_mean", "cls"), default="masked_mean")
    parser.add_argument(
        "--collator-implementation",
        choices=("current", "earlier_batch"),
        default="current",
        help="current sequence-policy collator or isolated pre-windowing compatibility path",
    )
    parser.add_argument("--retokenize-lengths", action="store_true")
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--projection", default=None,
                        help="optional bias-free shared projection state for a frozen probe")
    parser.add_argument("--limit-per-split", type=int, default=None)
    parser.add_argument("--save-query-metrics", action="store_true",
                        help="write per-material paired rank contributions for significance analysis")
    parser.add_argument(
        "--eval-splits", nargs="+", default=["validation", "test"],
        help="named record splits to evaluate (default preserves TextEdge behavior)",
    )
    args = parser.parse_args()

    audit = json.loads(Path(args.audit).read_text())
    manifest = json.loads(Path(args.manifest).read_text())
    if not audit.get("training_ready") or audit.get("join_success_rate", 0) < .99:
        raise SystemExit("audit blocks evaluation: structure join success must be >=99%")
    if not torch.cuda.is_available():
        raise SystemExit("clean zero-shot formal evaluation requires CUDA")

    tokenizer_path = args.tokenizer or args.model
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path, use_fast=not args.use_slow_tokenizer,
        trust_remote_code=args.trust_remote_code,
    )
    rows = _read(args.records)
    if args.left_prefix or args.right_prefix:
        rows = [dict(row, mat2seq=args.left_prefix + row["mat2seq"],
                     description=args.right_prefix + row["description"]) for row in rows]
    if args.retokenize_lengths:
        retokenize_lengths(rows, tokenizer, ("mat2seq", "description"))
    original_rows = rows
    if args.sequence_policy == "filter_window":
        rows, rejected = filter_to_context(
            rows, args.max_length, ("mat2seq", "description")
        )
        length_report = None
    else:
        rejected = []
        length_report = truncation_audit(
            rows, args.model_window_length or args.max_length,
            ("mat2seq", "description"),
        )
    splits = {
        name: [row for row in rows if row["split"] == name]
        for name in args.eval_splits
    }
    empty = [name for name, values in splits.items() if not values]
    if empty:
        raise SystemExit(f"requested evaluation splits are empty: {empty}")
    if args.limit_per_split:
        splits = {
            name: values[:args.limit_per_split] for name, values in splits.items()
        }

    device = torch.device("cuda:0")
    model_window_length = args.model_window_length or args.max_length
    if args.collator_implementation == "earlier_batch":
        if args.sequence_policy != "filter_window":
            raise SystemExit("earlier_batch requires filter_window so over-context rows fail closed")
        collator = EarlierBatchCollator(tokenizer, model_window_length)
    else:
        collator = (
            TruncatingCollator(tokenizer, model_window_length)
            if args.sequence_policy == "truncate"
            else EarlierBatchCollator(tokenizer, model_window_length)
        )
    if args.projection:
        model = SharedTextEdgeEncoder(
            args.model, 256, args.attn_implementation, projection_bias=False,
            pooling=args.pooling,
            trust_remote_code=args.trust_remote_code, adapter_path=args.adapter_path,
        ).to(device)
        model.projection.load_state_dict(
            torch.load(args.projection, map_location=device, weights_only=True)
        )
        model.freeze_backbone()
    else:
        model = BackboneMeanEncoder(
            args.model, args.attn_implementation, pooling=args.pooling
            , trust_remote_code=args.trust_remote_code, adapter_path=args.adapter_path
        ).to(device)
    model.requires_grad_(False)
    model.eval()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    provenance = {
        "schema_version": 1,
        "evaluation": "frozen_backbone_linear_probe" if args.projection else "clean_frozen_backbone_zero_shot",
        "model": str(Path(args.model).resolve()),
        "tokenizer": str(Path(tokenizer_path).resolve()),
        "tokenizer_backend": "slow" if args.use_slow_tokenizer else "fast",
        "records": str(Path(args.records).resolve()),
        "records_sha256": manifest["records_sha256"],
        "pooling": args.pooling,
        "left_prefix": args.left_prefix,
        "right_prefix": args.right_prefix,
        "trust_remote_code": args.trust_remote_code,
        "adapter_path": args.adapter_path,
        "projection": str(Path(args.projection).resolve()) if args.projection else None,
        "positive_definition": "same_material_id",
        "normalization": "l2",
        "optimizer": None,
        "parameter_updates": 0,
        "max_length": args.max_length,
        "model_window_length": model_window_length,
        "sequence_policy": args.sequence_policy,
        "collator_implementation": args.collator_implementation,
        "collator_class": type(collator).__name__,
        "token_lengths_recomputed": args.retokenize_lengths,
        "filtered": len(rejected),
        "filtered_by_split": {
            name: sum(row["split"] == name for row in rejected)
            for name in sorted({row["split"] for row in rejected} | set(args.eval_splits))
        },
        "evaluated_rows": {name: len(values) for name, values in splits.items()},
        "limit_per_split": args.limit_per_split,
        "query_metrics_exported": args.save_query_metrics,
        "input_rows": len(original_rows),
        "truncation_audit": length_report,
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")

    for split_name, split_rows in splits.items():
        result = evaluate(
            model, split_rows, collator, args.batch_size,
            args.token_budget, device, diagnostics=split_name == "test",
            use_bf16=args.bf16,
            return_query_details=args.save_query_metrics,
            effective_max_length=(
                model_window_length if args.sequence_policy == "truncate" else None
            ),
        )
        metrics, query_details = result if args.save_query_metrics else (result, None)
        (output / f"{split_name}_metrics.json").write_text(
            json.dumps(metrics, indent=2) + "\n"
        )
        if query_details is not None:
            (output / f"{split_name}_query_metrics.jsonl").write_text(
                "\n".join(json.dumps(row, sort_keys=True) for row in query_details) + "\n"
            )


if __name__ == "__main__":
    main()
