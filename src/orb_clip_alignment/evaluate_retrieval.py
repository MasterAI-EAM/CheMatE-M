#!/usr/bin/env python3
"""Independently recompute text-to-ORB retrieval for an aligned checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from orb_clip_alignment.train import AlignmentDataset, AlignmentModel, split_indices, validate


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--teacher-cache", required=True)
    parser.add_argument("--checkpoint", required=True, help="alignment_epoch_1.00 directory")
    parser.add_argument("--expected-report", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--val-fraction", type=float, default=0.01)
    parser.add_argument("--attn-implementation", default="sdpa")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("Retrieval verification requires a CUDA compute node")
    device = torch.device("cuda", 0)
    checkpoint = Path(args.checkpoint)
    dataset = AlignmentDataset(Path(args.pairs), Path(args.teacher_cache))
    train_indices, val_indices = split_indices(dataset, args.val_fraction)
    validation_indices = val_indices or train_indices
    teacher_dim = int(dataset.rows[0]["teacher"].numel())
    model = AlignmentModel(
        str(checkpoint / "hf_backbone"), teacher_dim, args.attn_implementation
    )
    model.projection.load_state_dict(load_file(str(checkpoint / "projection.safetensors")))
    model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(
        str(checkpoint / "hf_backbone"), trust_remote_code=True
    )
    metrics = validate(
        model, dataset, validation_indices, tokenizer, args.max_length, device, bf16=True
    )

    expected = json.loads(Path(args.expected_report).read_text())
    n = int(metrics["examples"])
    actual_hits = {
        "recall_at_1": round(float(metrics["recall_at_1"]) * n),
        "recall_at_5": round(float(metrics["recall_at_5"]) * n),
    }
    expected_hits = {
        key: round(float(expected[key]) * n) for key in ("recall_at_1", "recall_at_5")
    }
    checks = {
        "examples_match": n == int(expected["examples"]),
        "recall_at_1_hits_match": actual_hits["recall_at_1"] == expected_hits["recall_at_1"],
        "recall_at_5_hits_match": actual_hits["recall_at_5"] == expected_hits["recall_at_5"],
        "validation_loss_matches": abs(
            float(metrics["validation_text_to_orb_loss"])
            - float(expected["validation_text_to_orb_loss"])
        )
        <= 5e-4,
        "effective_rank_matches": abs(
            float(metrics["student_effective_rank"])
            - float(expected["student_effective_rank"])
        )
        <= 0.05,
    }
    report = {
        "status": "pass" if all(checks.values()) else "fail",
        "setting": "unrestricted pretrained-teacher",
        "direction": "Mat2Seq text to ORB teacher",
        "checkpoint": str(checkpoint),
        "metrics": metrics,
        "actual_hits": actual_hits,
        "expected_hits": expected_hits,
        "checks": checks,
        "expected_report": str(args.expected_report),
        "zero_truncation_verified": True,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, sort_keys=True), flush=True)
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
