#!/usr/bin/env python3
"""Rebuild complete five-fold Matbench archives for the selected aligned model."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "evaluation" / "eval_runner"))
from eval_matbench_compact_finetune import (  # noqa: E402
    aggregate,
    call_test_data,
    get_task,
    safe_slug,
    series_to_records,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.model not in cfg["models"]:
        raise SystemExit(f"Unknown model: {args.model}")
    root = Path(args.results_root)
    rebuilt = []
    for alias, task_cfg in cfg["tasks"].items():
        task = get_task(task_cfg["matbench_name"])
        output = root / safe_slug(args.model) / safe_slug(alias)
        records = []
        for fold in range(5):
            with (output / f"fold_{fold}" / "predictions.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            metrics = json.loads((output / f"fold_{fold}" / "fold_metrics.json").read_text())
            x_test, y_test = call_test_data(task, fold)
            expected_ids, _, expected_labels = series_to_records(x_test, y_test)
            if [row["mbid"] for row in rows] != expected_ids:
                raise RuntimeError(f"ID order mismatch: {alias}/fold_{fold}")
            observed = np.asarray([float(row["true"]) for row in rows])
            if not np.allclose(observed, np.asarray(expected_labels, dtype=float), atol=1e-6, rtol=1e-5):
                raise RuntimeError(f"Label order mismatch: {alias}/fold_{fold}")
            if task_cfg["task_type"] == "classification":
                predictions = [int(row["pred_label"]) for row in rows]
            else:
                predictions = [float(row["prediction"]) for row in rows]
            task.record(fold, predictions)
            records.append(metrics)
        archive = output / f"matbench_{safe_slug(task_cfg['matbench_name'])}.json.gz"
        task.to_file(str(archive))
        aggregate(records, output, task_cfg["task_type"])
        rebuilt.append(str(archive))
    report = {"model": args.model, "setting": "unrestricted pretrained-teacher", "archives": rebuilt}
    (root / args.model / "archive_rebuild_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
