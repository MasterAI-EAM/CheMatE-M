#!/usr/bin/env python3
"""Build a provenance-preserving materials-science MLM corpus from peS2o."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

from datasets import Dataset, DatasetDict, IterableDataset, load_dataset, load_from_disk
from transformers import AutoTokenizer


BOILERPLATE_PATTERNS = (
    re.compile(r"^references$", re.I),
    re.compile(r"^acknowledg(?:e)?ments?$", re.I),
    re.compile(r"^conflicts? of interest", re.I),
    re.compile(r"^competing interests?", re.I),
    re.compile(r"^supporting information", re.I),
)
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
WHITESPACE = re.compile(r"[ \t]+")


def stable_fraction(value: str) -> float:
    integer = int.from_bytes(hashlib.blake2b(value.encode(), digest_size=8).digest(), "big")
    return integer / float(2**64)


def normalized_digest(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip().lower()
    return hashlib.blake2b(normalized.encode(), digest_size=16).hexdigest()


def normalize_license(value: object) -> str:
    normalized = str(value or "unknown").strip().lower().replace("_", "-")
    compact = re.sub(r"[^a-z0-9]", "", normalized)
    aliases = {
        "ccby": "cc-by",
        "ccbysa": "cc-by-sa",
        "cc0": "cc0",
        "pd": "public-domain",
        "publicdomain": "public-domain",
    }
    return aliases.get(compact, normalized)


def clean_paragraphs(text: str) -> list[str]:
    paragraphs = []
    for raw in re.split(r"\n\s*\n+", text.replace("\r\n", "\n")):
        paragraph = WHITESPACE.sub(" ", raw).strip()
        if not paragraph:
            continue
        if any(pattern.match(paragraph) for pattern in BOILERPLATE_PATTERNS):
            break
        alpha_fraction = sum(char.isalpha() for char in paragraph) / max(1, len(paragraph))
        if len(paragraph) < 40 or alpha_fraction < 0.35:
            continue
        paragraphs.append(paragraph)
    return paragraphs


def split_text_to_limit(text: str, tokenizer, max_tokens: int) -> Iterable[tuple[str, int]]:
    remaining = text.strip()
    while remaining:
        count = len(tokenizer(remaining, add_special_tokens=False)["input_ids"])
        if count <= max_tokens:
            yield remaining, count
            return

        target_tokens = max_tokens
        if count <= 2 * max_tokens and count - max_tokens < 128:
            target_tokens = count // 2
        low, high = 1, len(remaining)
        while low < high:
            midpoint = (low + high + 1) // 2
            midpoint_count = len(
                tokenizer(remaining[:midpoint], add_special_tokens=False)["input_ids"]
            )
            if midpoint_count <= target_tokens:
                low = midpoint
            else:
                high = midpoint - 1
        cut = low
        whitespace_cut = remaining.rfind(" ", max(1, int(cut * 0.8)), cut)
        if whitespace_cut > 0:
            cut = whitespace_cut
        piece = remaining[:cut].strip()
        piece_tokens = len(tokenizer(piece, add_special_tokens=False)["input_ids"])
        if not piece or piece_tokens > max_tokens:
            raise ValueError("Could not split text within the token limit")
        yield piece, piece_tokens
        remaining = remaining[cut:].strip()


def split_oversized(text: str, tokenizer, max_tokens: int) -> Iterable[tuple[str, int]]:
    sentences = SENTENCE_BOUNDARY.split(text)
    current: list[str] = []
    current_tokens = 0

    def emit(group: list[str]) -> Iterable[tuple[str, int]]:
        yield from split_text_to_limit(" ".join(group), tokenizer, max_tokens)

    for sentence in sentences:
        count = len(tokenizer(sentence, add_special_tokens=False)["input_ids"])
        if count > max_tokens:
            if current:
                yield from emit(current)
                current, current_tokens = [], 0
            yield from split_text_to_limit(sentence, tokenizer, max_tokens)
            continue
        if current and current_tokens + count > max_tokens:
            yield from emit(current)
            current, current_tokens = [], 0
        current.append(sentence)
        current_tokens += count
    if current:
        yield from emit(current)


def chunk_document(paragraphs: list[str], tokenizer, max_tokens: int) -> Iterable[tuple[str, int]]:
    separator_budget = len(tokenizer("\n\n", add_special_tokens=False)["input_ids"]) + 2

    def emit(group: list[str]) -> Iterable[tuple[str, int]]:
        chunk = "\n\n".join(group)
        exact_tokens = len(tokenizer(chunk, add_special_tokens=False)["input_ids"])
        if exact_tokens <= max_tokens:
            yield chunk, exact_tokens
        elif len(group) > 1:
            midpoint = len(group) // 2
            yield from emit(group[:midpoint])
            yield from emit(group[midpoint:])
        else:
            yield from split_oversized(chunk, tokenizer, max_tokens)

    current: list[str] = []
    current_tokens = 0
    for paragraph in paragraphs:
        count = len(tokenizer(paragraph, add_special_tokens=False)["input_ids"])
        pieces = (
            [(paragraph, count)]
            if count <= max_tokens
            else list(split_oversized(paragraph, tokenizer, max_tokens))
        )
        for piece, piece_tokens in pieces:
            candidate_tokens = current_tokens + piece_tokens
            if current:
                candidate_tokens += separator_budget
            if current and candidate_tokens > max_tokens:
                yield from emit(current)
                current = [piece]
                current_tokens = piece_tokens
            else:
                current.append(piece)
                current_tokens = candidate_tokens
    if current:
        yield from emit(current)


def field_values(metadata: dict) -> set[str]:
    values = set()
    for key in ("s2fieldsofstudy", "extfieldsofstudy"):
        for value in metadata.get(key) or []:
            values.add(str(value).strip().lower())
    return values


def open_source(args) -> Dataset | IterableDataset:
    if args.local_dataset:
        loaded = load_from_disk(str(args.local_dataset))
        if isinstance(loaded, DatasetDict):
            return loaded[args.input_split]
        return loaded
    return load_dataset(
        args.dataset,
        split=args.input_split,
        streaming=args.streaming,
        token=args.hf_token,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", help="Hugging Face dataset id")
    source.add_argument("--local-dataset", type=Path)
    parser.add_argument("--input-split", default="train")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", default="answerdotai/ModernBERT-base")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--id-column", default="id")
    parser.add_argument("--metadata-column", default="metadata")
    parser.add_argument("--required-field", default="Materials Science")
    parser.add_argument("--allowed-license", action="append", default=[])
    parser.add_argument("--allow-missing-license", action="store_true")
    parser.add_argument("--min-document-words", type=int, default=200)
    parser.add_argument("--min-chunk-tokens", type=int, default=128)
    parser.add_argument("--max-chunk-tokens", type=int, default=4094)
    parser.add_argument("--validation-fraction", type=float, default=0.01)
    parser.add_argument("--max-documents", type=int)
    parser.add_argument("--progress-every", type=int, default=25_000)
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--hf-token", default=None)
    parser.add_argument("--save-to-disk", action="store_true")
    args = parser.parse_args()

    if not 0 < args.validation_fraction < 1:
        raise ValueError("--validation-fraction must be between zero and one")
    allowed_licenses = {normalize_license(value) for value in args.allowed_license}
    required_field = args.required_field.strip().lower()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, token=args.hf_token)
    dataset = open_source(args)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_dir = args.output_dir / "jsonl"
    jsonl_dir.mkdir(exist_ok=True)
    partial_paths = {
        split: jsonl_dir / f"{split}.jsonl.gz.partial"
        for split in ("train", "validation")
    }
    handles = {
        split: gzip.open(partial_paths[split], "wt", encoding="utf-8")
        for split in ("train", "validation")
    }

    stats = Counter()
    license_counts = Counter()
    field_counts = Counter()
    seen_documents = set()
    seen_chunks = set()
    accepted_documents = 0
    try:
        for row in dataset:
            stats["documents_seen"] += 1
            if args.progress_every and stats["documents_seen"] % args.progress_every == 0:
                print(
                    f"PROGRESS documents_seen={stats['documents_seen']} "
                    f"accepted_documents={accepted_documents} "
                    f"train_chunks={stats['train_chunks']} "
                    f"validation_chunks={stats['validation_chunks']}",
                    flush=True,
                )
            document_id = str(row.get(args.id_column) or f"row-{stats['documents_seen']}")
            text = str(row.get(args.text_column) or "")
            metadata = row.get(args.metadata_column) or {}
            fields = field_values(metadata)
            for field in fields:
                field_counts[field] += 1
            if required_field and required_field not in fields:
                stats["rejected_field"] += 1
                continue

            license_name = normalize_license(metadata.get("oa_license"))
            license_counts[license_name] += 1
            if allowed_licenses and license_name not in allowed_licenses:
                if not (args.allow_missing_license and license_name == "unknown"):
                    stats["rejected_license"] += 1
                    continue
            if len(text.split()) < args.min_document_words:
                stats["rejected_short_document"] += 1
                continue

            document_hash = normalized_digest(text)
            if document_hash in seen_documents:
                stats["rejected_duplicate_document"] += 1
                continue
            seen_documents.add(document_hash)
            paragraphs = clean_paragraphs(text)
            if not paragraphs:
                stats["rejected_no_clean_paragraphs"] += 1
                continue

            split = (
                "validation"
                if stable_fraction(document_id) < args.validation_fraction
                else "train"
            )
            chunks_written = 0
            for chunk_id, (chunk, token_count) in enumerate(
                chunk_document(paragraphs, tokenizer, args.max_chunk_tokens)
            ):
                if token_count < args.min_chunk_tokens:
                    stats["rejected_short_chunk"] += 1
                    continue
                chunk_hash = normalized_digest(chunk)
                if chunk_hash in seen_chunks:
                    stats["rejected_duplicate_chunk"] += 1
                    continue
                seen_chunks.add(chunk_hash)
                record = {
                    "text": chunk,
                    "token_count": token_count + tokenizer.num_special_tokens_to_add(pair=False),
                    "document_id": document_id,
                    "chunk_id": chunk_id,
                    "source": row.get("source") or args.dataset or str(args.local_dataset),
                    "license": license_name,
                    "created": row.get("created") or "",
                    "fields": sorted(fields),
                }
                handles[split].write(json.dumps(record, ensure_ascii=False) + "\n")
                stats[f"{split}_chunks"] += 1
                stats[f"{split}_tokens"] += record["token_count"]
                chunks_written += 1
            if chunks_written:
                accepted_documents += 1
                stats[f"{split}_documents"] += 1
            if args.max_documents and accepted_documents >= args.max_documents:
                break
    finally:
        for handle in handles.values():
            handle.close()

    for split, partial_path in partial_paths.items():
        os.replace(partial_path, jsonl_dir / f"{split}.jsonl.gz")

    manifest = {
        "source": args.dataset or str(args.local_dataset),
        "input_split": args.input_split,
        "tokenizer": args.tokenizer,
        "required_field": args.required_field,
        "allowed_licenses": sorted(allowed_licenses),
        "allow_missing_license": args.allow_missing_license,
        "min_document_words": args.min_document_words,
        "min_chunk_tokens": args.min_chunk_tokens,
        "max_chunk_tokens": args.max_chunk_tokens,
        "validation_fraction": args.validation_fraction,
        "stats": dict(stats),
        "license_counts_before_filter": dict(license_counts.most_common()),
        "field_counts": dict(field_counts.most_common()),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=True) + "\n"
    )

    if args.save_to_disk:
        prepared = load_dataset(
            "json",
            data_files={
                split: str(jsonl_dir / f"{split}.jsonl.gz")
                for split in ("train", "validation")
            },
        )
        prepared.save_to_disk(str(args.output_dir / "hf_dataset"))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
