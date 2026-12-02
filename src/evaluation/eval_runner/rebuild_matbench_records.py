#!/usr/bin/env python3
"""Rebuild complete Matbench task archives from ordered per-fold predictions."""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml

from eval_matbench_compact_finetune import (
    aggregate,
    call_test_data,
    get_task,
    safe_slug,
    series_to_records,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--folds", default="0,1,2,3,4")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with Path(args.config).open() as handle:
        cfg = yaml.safe_load(handle)
    output_root = Path(args.output_root)
    folds = [int(value) for value in args.folds.split(",") if value.strip()]

    for model_name in cfg["models"]:
        for task_alias, task_cfg in cfg["tasks"].items():
            task_name = str(task_cfg["matbench_name"])
            task_type = str(task_cfg["task_type"])
            task = get_task(task_name)
            output_dir = output_root / safe_slug(model_name) / safe_slug(task_alias)
            records: List[Dict] = []

            for fold in folds:
                predictions_path = output_dir / f"fold_{fold}" / "predictions.csv"
                metrics_path = output_dir / f"fold_{fold}" / "fold_metrics.json"
                with predictions_path.open(newline="") as handle:
                    rows = list(csv.DictReader(handle))
                with metrics_path.open() as handle:
                    metrics = json.load(handle)

                x_test, y_test = call_test_data(task, fold)
                expected_ids, _, expected_labels = series_to_records(x_test, y_test)
                observed_ids = [row["mbid"] for row in rows]
                if task_type == "classification":
                    observed_labels = np.asarray([int(row["true"]) for row in rows])
                    predictions = [int(row["pred_label"]) for row in rows]
                    expected_array = np.asarray(expected_labels, dtype=int)
                    labels_match = np.array_equal(observed_labels, expected_array)
                else:
                    observed_labels = np.asarray([float(row["true"]) for row in rows])
                    predictions = [float(row["prediction"]) for row in rows]
                    expected_array = np.asarray(expected_labels, dtype=float)
                    labels_match = np.allclose(
                        observed_labels,
                        expected_array,
                        rtol=1e-5,
                        atol=1e-6,
                    )
                if observed_ids != expected_ids:
                    raise RuntimeError(
                        f"Prediction ID order mismatch: {model_name}/{task_alias}/fold_{fold}"
                    )
                if not labels_match:
                    raise RuntimeError(
                        f"Prediction label order mismatch: {model_name}/{task_alias}/fold_{fold}"
                    )
                if not bool(metrics.get("matbench_recorded")):
                    raise RuntimeError(
                        f"Fold was not recorded successfully: {model_name}/{task_alias}/fold_{fold}"
                    )
                task.record(fold, predictions)
                records.append(metrics)

            archive = output_dir / f"matbench_{safe_slug(task_name)}.json.gz"
            task.to_file(str(archive))
            aggregate(records, output_dir, task_type)
            recorded = {
                key: len(value["data"])
                for key, value in task.results.items()
            }
            print(
                json.dumps(
                    {
                        "model": model_name,
                        "task": task_alias,
                        "archive": str(archive),
                        "recorded_rows": recorded,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
