#!/usr/bin/env python3
# Normalise a contrastive dataset into anchor / positive_1 / negative_* HF format.
import argparse
import ast
import csv
from pathlib import Path

from datasets import Dataset, load_from_disk


def parse_args():
    parser = argparse.ArgumentParser(description="Normalise a contrastive dataset into anchor/positive_1/negative_* HF format.")
    parser.add_argument("--input", required=True, help="input HF dataset dir or CSV file")
    parser.add_argument("--output-dir", required=True, help="where the cleaned HF dataset is saved")
    parser.add_argument("--expected-rows", type=int, default=None, help="optional exact row-count check")
    parser.add_argument("--num-negatives", type=int, default=2, help="exact number of negatives expected per row")
    parser.add_argument("--output-csv", default=None, help="optional CSV export of the cleaned dataset")
    return parser.parse_args()


def _load_rows(input_path: Path):
    if input_path.is_dir(): # saved HF dataset
        dataset = load_from_disk(str(input_path))
        return list(dataset), "hf"
    if input_path.is_file() and input_path.suffix.lower() == ".csv":
        with input_path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle)), "csv"
    raise ValueError(f"[_load_rows] Unsupported input path: {input_path}")


def _coerce_negatives(value):
    if isinstance(value, list):
        return value
    if isinstance(value, str): # CSV stores the negatives list as a stringified python literal
        parsed = ast.literal_eval(value)
        if isinstance(parsed, list):
            return parsed
    raise ValueError(f"[_coerce_negatives] Could not parse negatives from value of type {type(value).__name__}")


def _normalize_row(row: dict, num_negatives: int, row_index: int):
    anchor = row.get("anchor")
    if not isinstance(anchor, str) or not anchor:
        raise ValueError(f"Row {row_index}: missing or empty anchor")

    positive = row.get("positive_1", row.get("positive"))
    if not isinstance(positive, str) or not positive:
        raise ValueError(f"Row {row_index}: missing or empty positive")

    if "negative" in row:
        negatives = _coerce_negatives(row["negative"])
    else: # negatives spread across negative_1, negative_2, ... columns
        negatives = [row[key] for key in sorted(k for k in row if k.startswith("negative_"))]

    if len(negatives) != num_negatives:
        raise ValueError(f"Row {row_index}: expected {num_negatives} negatives, got {len(negatives)}")

    cleaned = {"anchor": anchor, "positive_1": positive}
    for index, negative in enumerate(negatives, start=1):
        if not isinstance(negative, str) or not negative:
            raise ValueError(f"Row {row_index}: missing or empty negative_{index}")
        cleaned[f"negative_{index}"] = negative
    return cleaned


def _write_csv(rows: list[dict], output_csv: Path):
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    rows, source_kind = _load_rows(input_path)
    cleaned_rows = [_normalize_row(row, num_negatives=args.num_negatives, row_index=index) for index, row in enumerate(rows)]

    if args.expected_rows is not None and len(cleaned_rows) != args.expected_rows:
        raise ValueError(f"[main] Expected {args.expected_rows} rows, found {len(cleaned_rows)} rows")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    dataset = Dataset.from_list(cleaned_rows)
    dataset.save_to_disk(str(output_dir))

    if args.output_csv:
        _write_csv(cleaned_rows, Path(args.output_csv).expanduser().resolve())

    print(f"source_kind={source_kind}")
    print(f"rows={len(cleaned_rows)}")
    print(f"columns={dataset.column_names}")
    print(f"saved_to={output_dir}")
    if args.output_csv:
        print(f"csv_saved_to={Path(args.output_csv).expanduser().resolve()}")


if __name__ == "__main__":
    main()
