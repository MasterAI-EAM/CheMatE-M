"""Fail-closed audit of significance coverage for every retrieval protocol."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def json_file(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def csv_rows(path: Path) -> int:
    with path.open(newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def seeded(name: str, root: Path, expected_models: int,
           expected_families: int) -> dict:
    status = json_file(root / "status.json")
    if status.get("status") != "SEEDED_TUKEY_COMPLETE":
        raise ValueError(f"{name} is not complete")
    models = status.get("models", [])
    comparisons = expected_models * (expected_models - 1) // 2
    expected_tukey = expected_families * comparisons
    observed_tukey = csv_rows(root / "tukey_hsd.csv")
    if len(models) != expected_models or status.get("anova_families") != expected_families:
        raise ValueError(f"{name} model/family coverage mismatch")
    if observed_tukey != expected_tukey:
        raise ValueError(f"{name} Tukey rows {observed_tukey} != {expected_tukey}")
    return {
        "protocol": name, "statistical_unit": "20 independent probe seeds",
        "method": "ANOVA + seed-blocked repeated-measures ANOVA + all-pair Tukey HSD",
        "models": len(models), "all_pair_comparisons": comparisons,
        "families": expected_families, "result_rows": observed_tukey,
        "status": "complete", "artifact": str(root.resolve()),
    }


def paired(name: str, root: Path, expected_models: int,
           expected_comparisons: int) -> dict:
    coverage = json_file(root / "coverage.json")
    payload = json_file(root / "pairwise_results.json")
    if coverage.get("status") != "ALL_MODEL_PAIRWISE_SIGNIFICANCE_COMPLETE":
        raise ValueError(f"{name} coverage is not complete")
    if payload.get("status") != "ALL_MODEL_PAIRWISE_SIGNIFICANCE_COMPLETE":
        raise ValueError(f"{name} combined results are not complete")
    if (coverage.get("model_count"), coverage.get("comparison_count")) != (
            expected_models, expected_comparisons):
        raise ValueError(f"{name} model/comparison coverage mismatch")
    comparisons = {row.get("comparison") for row in payload.get("rows", [])}
    if len(comparisons) != expected_comparisons:
        raise ValueError(f"{name} result comparison coverage mismatch")
    return {
        "protocol": name, "statistical_unit": "paired query/material",
        "method": "paired randomization + paired bootstrap + McNemar + global Holm",
        "models": expected_models, "all_pair_comparisons": expected_comparisons,
        "families": None, "result_rows": len(payload["rows"]),
        "status": "complete", "artifact": str(root.resolve()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--textedge-seeded", required=True, type=Path)
    parser.add_argument("--matbind-trained", required=True, type=Path)
    parser.add_argument("--material", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--expected-models", type=int, default=17)
    args = parser.parse_args()
    expected_models = args.expected_models
    expected_pairs = expected_models * (expected_models - 1) // 2
    protocols = [
        seeded("TextEdge-trained probe: TextEdge + MatBind disjoint/full",
               args.textedge_seeded, expected_models, 45),
        seeded("MatBind-trained probe", args.matbind_trained, expected_models, 15),
        paired("CLaC + MatText head-free", args.material,
               expected_models, expected_pairs),
    ]
    output = {
        "status": "ALL_RETRIEVAL_SIGNIFICANCE_COVERAGE_COMPLETE",
        "benchmark_families": 4,
        "primary_retrieval_tasks": 8,
        "protocols": protocols,
        "scope_note": (
            "ChemRxiv is outside the formal study scope. Native CLaSP/MatBind "
            "multimodal checkpoints are reported separately and are not members of "
            "the shared text-backbone model population."
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "coverage.json").write_text(json.dumps(output, indent=2) + "\n")
    lines = [
        "# Retrieval significance coverage", "",
        "Status: `ALL_RETRIEVAL_SIGNIFICANCE_COVERAGE_COMPLETE`", "",
        "| Protocol | Models | All pairs | Statistical unit | Method |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    for row in protocols:
        lines.append(
            f"| {row['protocol']} | {row['models']} | {row['all_pair_comparisons']} | "
            f"{row['statistical_unit']} | {row['method']} |"
        )
    lines += ["", output["scope_note"], ""]
    (args.output_dir / "COVERAGE.md").write_text("\n".join(lines))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
