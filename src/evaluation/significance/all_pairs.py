"""Shared all-model pair enumeration for sharded significance analyses."""

from __future__ import annotations

import csv
from itertools import combinations
from pathlib import Path


def registry_names(path: Path) -> list[str]:
    with path.open(newline="") as handle:
        reader = csv.reader((line for line in handle if not line.startswith("#")),
                            delimiter="\t")
        names = [row[0] for row in reader if row]
    if len(names) != len(set(names)):
        raise ValueError("model registry contains duplicate names")
    return names


def all_pairs(names: list[str]) -> list[tuple[str, str]]:
    return list(combinations(names, 2))
