#!/usr/bin/env python3
"""Compute reproducible quality statistics for a Hugging Face MLM corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean

from datasets import Dataset, DatasetDict, load_from_disk


def percentile(sorted_values: list[int], fraction: float) -> int:
    if not sorted_values:
        return 0
    index = round((len(sorted_values) - 1) * fraction)
    return sorted_values[index]


def normalized_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def digest(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def load_dataset(path: Path, split: str | None) -> Dataset:
    loaded = load_from_disk(str(path))
    if isinstance(loaded, DatasetDict):
        if split is None:
            raise ValueError(f"{path} is a DatasetDict; pass --split")
        return loaded[split]
    return loaded


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--split")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--token-count-column", default="token_count")
    parser.add_argument("--document-id-column")
    parser.add_argument("--source-column", default="source")
    parser.add_argument("--fields-column", default="fields")
    parser.add_argument("--license-column", default="license")
    parser.add_argument("--created-column", default="created")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-count", type=int, default=12)
    args = parser.parse_args()

    dataset = load_dataset(args.dataset, args.split)
    if args.text_column not in dataset.column_names:
        raise ValueError(f"Missing text column {args.text_column!r}: {dataset.column_names}")

    flags = Counter()
    exact_hashes = Counter()
    normalized_hashes = Counter()
    sources = Counter()
    fields = Counter()
    licenses = Counter()
    years = Counter()
    documents = Counter()
    character_counts: list[int] = []
    token_counts: list[int] = []
    samples = []

    for index, row in enumerate(dataset):
        text = row.get(args.text_column) or ""
        normalized = normalized_text(text)
        character_counts.append(len(text))
        exact_hashes[digest(text)] += 1
        normalized_hashes[digest(normalized)] += 1

        if args.token_count_column in dataset.column_names:
            token_count = int(row[args.token_count_column])
            token_counts.append(token_count)
            flags["at_or_above_8192_tokens"] += token_count >= 8192
        if args.source_column in dataset.column_names:
            sources[str(row[args.source_column])] += 1
        if args.fields_column in dataset.column_names:
            for field in row[args.fields_column] or []:
                fields[str(field)] += 1
        if args.license_column in dataset.column_names:
            licenses[str(row[args.license_column])] += 1
        if args.created_column in dataset.column_names:
            match = re.match(r"(\d{4})", str(row[args.created_column] or ""))
            years[match.group(1) if match else "unknown"] += 1
        if args.document_id_column and args.document_id_column in dataset.column_names:
            documents[str(row[args.document_id_column])] += 1

        alpha_fraction = sum(char.isalpha() for char in text) / max(1, len(text))
        flags["empty"] += not normalized
        flags["short_lt_200_chars"] += len(text) < 200
        flags["long_gt_20000_chars"] += len(text) > 20_000
        flags["mostly_nonalpha"] += alpha_fraction < 0.35
        flags["html"] += bool(re.search(r"<(?:p|div|h[1-6]|table|span|math|br)\b", text, re.I))
        flags["latex"] += bool(
            re.search(r"\\(?:begin|end|mathrm|text|frac|mathbf|cite|ref)\b|\$[^$]+\$", text)
        )
        flags["markdown"] += bool(re.search(r"(?m)^#{1,6}\s|```|\[[^]]+\]\([^)]*\)", text))
        flags["replacement_character"] += "\ufffd" in text
        flags["material_annotation_tags"] += "[mat]" in text or "[/mat]" in text
        flags["sequence_annotation_tags"] += "[seq]" in text or "[/seq]" in text
        flags["serialized_structure_tags"] += bool(
            re.search(r"</?(?:cif_m2s|mp_m2s|crystal|structure)>", text, re.I)
        )

        if len(samples) < args.sample_count:
            samples.append(
                {
                    "index": index,
                    "document_id": row.get(args.document_id_column) if args.document_id_column else None,
                    "source": row.get(args.source_column),
                    "text": text[:500].replace("\n", " "),
                }
            )

    sorted_chars = sorted(character_counts)
    sorted_tokens = sorted(token_counts)

    def distribution(values: list[int], sorted_values: list[int]) -> dict[str, int | float]:
        if not values:
            return {}
        return {
            "sum": sum(values),
            "min": min(values),
            "p25": percentile(sorted_values, 0.25),
            "p50": percentile(sorted_values, 0.50),
            "p75": percentile(sorted_values, 0.75),
            "p90": percentile(sorted_values, 0.90),
            "p95": percentile(sorted_values, 0.95),
            "p99": percentile(sorted_values, 0.99),
            "max": max(values),
            "mean": mean(values),
        }

    report = {
        "dataset": str(args.dataset),
        "rows": len(dataset),
        "columns": dataset.column_names,
        "unique_documents": len(documents) if documents else None,
        "chunks_per_document": distribution(list(documents.values()), sorted(documents.values()))
        if documents
        else {},
        "characters": distribution(character_counts, sorted_chars),
        "tokens": distribution(token_counts, sorted_tokens),
        "quality_flags": {
            key: {"count": count, "fraction": count / max(1, len(dataset))}
            for key, count in sorted(flags.items())
        },
        "exact_duplicate_rows": sum(count - 1 for count in exact_hashes.values() if count > 1),
        "normalized_duplicate_rows": sum(
            count - 1 for count in normalized_hashes.values() if count > 1
        ),
        "source_rows": dict(sources.most_common()),
        "field_rows": dict(fields.most_common()),
        "license_rows": dict(licenses.most_common()),
        "year_rows": dict(sorted(years.items())),
        "samples": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "samples"}, indent=2))


if __name__ == "__main__":
    main()
