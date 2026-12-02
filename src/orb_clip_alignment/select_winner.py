#!/usr/bin/env python3
"""Rank aligned checkpoints from fold-0 parent deltas and FE/BG five-fold ties."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, pstdev


TASKS = ("form_energy", "band_gap", "gvrh", "kvrh", "dielectric", "phonons", "perovskites", "jdft2d", "is_metal")
PAIRS = {
    "aligned_epoch025": "parent_epoch025",
    "aligned_epoch050": "parent_epoch050",
    "aligned_epoch100": "parent_epoch100",
}


def metric(path: Path, task: str, fold: int) -> float:
    row = json.loads((path / f"fold_{fold}" / "fold_metrics.json").read_text())
    return float(row["roc_auc"] if task == "is_metal" else row["mae"])


def improvement(aligned: float, parent: float, classification: bool) -> float:
    direction = aligned - parent if classification else parent - aligned
    return direction / max(abs(parent), 1e-12)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--close-tolerance", type=float, default=0.002)
    args = parser.parse_args()
    root = Path(args.results_root)
    candidates = []
    for aligned, parent in PAIRS.items():
        deltas = []
        absolute = {}
        for task in TASKS:
            a = metric(root / aligned / task, task, 0)
            p = metric(root / parent / task, task, 0)
            base = metric(root / "modernbert_base" / task, task, 0)
            absolute[task] = {
                "aligned": a,
                "parent": p,
                "modernbert_base": base,
                "relative_to_base": improvement(a, base, task == "is_metal"),
            }
            deltas.append(improvement(a, p, task == "is_metal"))
        fe_bg = []
        for task in ("form_energy", "band_gap"):
            fe_bg.extend(metric(root / aligned / task, task, fold) for fold in range(5))
        candidates.append(
            {
                "model": aligned,
                "parent": parent,
                "fold0_mean_relative_improvement": mean(deltas),
                "degraded_tasks": sum(value < 0 for value in deltas),
                "fold0_improvements": dict(zip(TASKS, deltas, strict=True)),
                "absolute_fold0": absolute,
                "fe_bg_fivefold_mean_mae": mean(fe_bg),
                "fe_bg_fivefold_std_mae": pstdev(fe_bg),
            }
        )
    candidates.sort(key=lambda row: row["fold0_mean_relative_improvement"], reverse=True)
    leaders = [row for row in candidates if candidates[0]["fold0_mean_relative_improvement"] - row["fold0_mean_relative_improvement"] <= args.close_tolerance]
    if len(leaders) > 1:
        leaders.sort(key=lambda row: (row["fe_bg_fivefold_mean_mae"], row["degraded_tasks"], row["fe_bg_fivefold_std_mae"]))
    report = {
        "setting": "unrestricted pretrained-teacher",
        "selection_rule": "nine-task fold-0 mean relative parent improvement; close ties use FE/BG five-fold mean, degradation count, then std",
        "close_tolerance": args.close_tolerance,
        "winner": leaders[0]["model"],
        "candidates": candidates,
    }
    Path(args.output).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    Path(args.output).with_suffix(".md").write_text(
        "# ORB–Mat2Seq checkpoint selection\n\n"
        "Setting: **unrestricted pretrained-teacher**. Selection used all nine fold-0 "
        "Structure-input tasks relative to each aligned model's own parent.\n\n"
        f"Winner: **{report['winner']}**.\n"
    )
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
