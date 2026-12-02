#!/usr/bin/env python3
"""Exclude official Mat2Seq structures overlapping either Matbench regression task."""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import warnings
from collections import defaultdict
from pathlib import Path

from mat2seq_payload import iter_records as records


def load(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as handle:
        return pickle.load(handle)


def key(structure):
    return structure.composition.reduced_formula


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--released-cifs", nargs="+", required=True)
    parser.add_argument("--output-ids", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()

    from matbench.bench import MatbenchBenchmark
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Structure

    benchmark = MatbenchBenchmark(
        subset=["matbench_mp_e_form", "matbench_mp_gap"], autoload=True
    )
    targets = defaultdict(list)
    target_ids = set()
    for task in benchmark.tasks:
        for structure_id, structure in task.df.iloc[:, 0].items():
            target_ids.add(str(structure_id))
            targets[key(structure)].append(structure)

    matcher = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5)
    excluded = set()
    exact_id = 0
    structural = 0
    parse_failures = 0
    parse_failure_ids = []
    seen = 0
    for source in args.released_cifs:
        for record_id, value in records(load(Path(source))):
            seen += 1
            if record_id in target_ids:
                excluded.add(record_id)
                exact_id += 1
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    structure = (
                        Structure.from_str(value, fmt="cif")
                        if isinstance(value, str)
                        else value
                    )
            except Exception:
                # An unparseable structure cannot be proven clean or converted
                # for MLM, so fail closed by excluding it and recording the ID.
                excluded.add(record_id)
                parse_failures += 1
                parse_failure_ids.append(record_id)
                continue
            if any(matcher.fit(structure, candidate) for candidate in targets.get(key(structure), ())):
                excluded.add(record_id)
                structural += 1

    Path(args.output_ids).write_text("\n".join(sorted(excluded)) + "\n")
    Path(args.report).write_text(json.dumps({
        "schema_version": 1,
        "tasks": ["matbench_mp_e_form", "matbench_mp_gap"],
        "official_rows_scanned": seen,
        "excluded_unique": len(excluded),
        "exact_id_matches": exact_id,
        "structure_matcher_matches": structural,
        "parse_failures_excluded": parse_failures,
        "parse_failure_ids": parse_failure_ids,
        "structure_matcher": {"ltol": 0.2, "stol": 0.3, "angle_tol": 5},
    }, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
