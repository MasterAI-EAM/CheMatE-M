"""Build CLaC-MP and CLaC-JARVIS from the released GPT Narratives tables."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

from mat2seq_integration.official_adapter import OfficialMat2SeqAdapter, UPSTREAM_COMMIT


DATASET_REVISION = "072455faea40001d1eaa15d9b6d41dea8a406f99"
EXPECTED = {
    "mp": "b313e45a469e5bb213d51da8711db43cc68866c36c806766824e37ebab5e3343",
    "jarvis": "f763a6a1fcefab6e52e1cf247c95adc59396c443c9d0d2750d42d4a84e4e514c",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_key(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def select_mp_population(frame: pd.DataFrame, population: str, seed: int) -> pd.DataFrame:
    """Select either the disclosed test reconstruction or every released MP row."""
    if population == "full_released":
        return frame
    if population != "paper_test_reconstruction":
        raise ValueError(f"unknown MP population: {population}")
    mask = frame["_source_index"].map(
        lambda value: int(stable_key(seed, f"mp:{value}"), 16) % 10 == 0
    )
    return frame[mask]


def token_count(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])


def atoms_to_structure(atoms: dict):
    from pymatgen.core import Structure

    def native(value):
        if isinstance(value, dict):
            return {key: native(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [native(item) for item in value]
        if hasattr(value, "tolist"):
            return native(value.tolist())
        return value

    return Structure(
        lattice=native(atoms["lattice_mat"]), species=native(atoms["elements"]),
        coords=native(atoms["coords"]), coords_are_cartesian=bool(atoms["cartesian"]),
        to_unit_cell=True,
    )


def normalized(value: object) -> str:
    return " ".join(str(value).split()).casefold()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=("mp", "jarvis"))
    parser.add_argument("--parquet", required=True, type=Path)
    parser.add_argument("--mat2seq-repository", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--split-seed", type=int, default=3407)
    parser.add_argument(
        "--mp-population", choices=("paper_test_reconstruction", "full_released"),
        default="paper_test_reconstruction",
    )
    parser.add_argument("--paper-pool-seed", type=int, default=20250224)
    parser.add_argument("--paper-pool-size", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    source_hash = sha256(args.parquet)
    if source_hash != EXPECTED[args.domain]:
        raise ValueError(f"released {args.domain} GPT Narratives checksum mismatch")
    checkout = subprocess.check_output(
        ["git", "-C", str(args.mat2seq_repository), "rev-parse", "HEAD"], text=True
    ).strip()
    if checkout != UPSTREAM_COMMIT:
        raise ValueError(f"Mat2Seq checkout {checkout} != pinned {UPSTREAM_COMMIT}")
    frame = pd.read_parquet(args.parquet)
    frame = frame.assign(_source_index=frame.index.map(str))
    formula_column = "reduced_formula" if args.domain == "mp" else "formula"
    required = {"atoms", "gpt_text", formula_column}
    if not required <= set(frame.columns):
        raise ValueError(f"CLaC source lacks columns {sorted(required - set(frame.columns))}")
    frame = frame.sort_values("_source_index", kind="stable")
    source_rows = len(frame)
    if args.domain == "mp":
        # CLaC reports an 8:1:1 split but does not release row assignments.
        # Use an immutable ID-hash reconstruction and disclose that it is not
        # claimed to be the authors' unreleased random assignment.
        frame = select_mp_population(frame, args.mp_population, args.split_seed)
        split_protocol = (
            "all released MP GPT-Narratives rows; full-released-population extension"
            if args.mp_population == "full_released" else
            "released-data reconstruction: SHA256 ID hash, 10% test"
        )
    else:
        # JARVIS is the database-OOD population in CLaC, not training data.
        split_protocol = "all released JARVIS GPT-Narratives rows (database OOD)"
    if args.limit is not None:
        frame = frame.iloc[:args.limit]

    adapter = OfficialMat2SeqAdapter(args.mat2seq_repository)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    rows, failures, blank_text = [], [], 0
    for source_row in frame.to_dict(orient="records"):
        source_index = str(source_row["_source_index"])
        material_id = f"{args.domain}:{source_index}"
        text = str(source_row["gpt_text"]).strip()
        if not text or text.casefold() in {"nan", "none"}:
            blank_text += 1
            continue
        try:
            structure = atoms_to_structure(source_row["atoms"])
            mat2seq = adapter.structure_to_text(structure)
        except Exception as exc:
            failures.append({"material_id": material_id,
                             "error": f"{type(exc).__name__}: {exc}"})
            continue
        formula = str(source_row[formula_column]).strip()
        rows.append({
            "material_id": material_id, "split": "test",
            "mat2seq": mat2seq, "description": text,
            "formula": formula or structure.composition.reduced_formula,
            "mat2seq_tokens": token_count(tokenizer, mat2seq),
            "description_tokens": token_count(tokenizer, text),
            "provenance": {
                "benchmark": f"CLaC-{args.domain.upper()} released GPT Narratives",
                "dataset_revision": DATASET_REVISION,
                "source_file_sha256": source_hash,
                "source_row_index": source_index,
                "mat2seq_upstream_commit": checkout,
                "mat2seq_adapter_sha256": adapter.adapter_sha256(),
            },
        })

    if args.paper_pool_size < 2:
        raise ValueError("paper candidate pool must contain at least two rows")
    ordered = sorted(range(len(rows)), key=lambda index: stable_key(
        args.paper_pool_seed, rows[index]["material_id"]
    ))
    complete = len(ordered) // args.paper_pool_size * args.paper_pool_size
    keep = set(ordered[:complete])
    rows = [row for index, row in enumerate(rows) if index in keep]
    pool_order = sorted(range(len(rows)), key=lambda index: stable_key(
        args.paper_pool_seed, rows[index]["material_id"]
    ))
    for position, row_index in enumerate(pool_order):
        rows[row_index]["paper_pool_id"] = f"pool-{position // args.paper_pool_size:05d}"

    ids = [row["material_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("constructed CLaC material IDs are not unique")
    text_counts = Counter(normalized(row["description"]) for row in rows)
    formula_counts = Counter(row["formula"] for row in rows if row["formula"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = args.output_dir / "records.jsonl"
    with records.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    audit = {
        "schema_version": 1,
        "training_ready": bool(rows) and (len(failures) + blank_text) / max(len(frame), 1) <= .01,
        "join_success_rate": 1 - (len(failures) + blank_text) / max(len(frame), 1),
        "source_rows": source_rows,
        "selected_rows_before_conversion": len(frame),
        "test_rows_after_complete_pool_filter": len(rows),
        "unique_material_ids": len(set(ids)),
        "paper_pool_size": args.paper_pool_size,
        "paper_pool_count": len(rows) // args.paper_pool_size,
        "incomplete_pool_rows_dropped": len(frame) - len(failures) - blank_text - complete,
        "blank_text_rows": blank_text,
        "conversion_failures": failures,
        "normalized_duplicate_text_rows": sum(value - 1 for value in text_counts.values()),
        "same_composition_eligible_rows": sum(value for value in formula_counts.values()
                                                if value >= 2),
        "contamination_warning": (
            "MP-domain structures can overlap structure-language pretraining; source release omits MP IDs"
            if args.domain == "mp" else
            "JARVIS is database-OOD relative to CLaC training; project-model overlap still requires fingerprint audit"
        ),
        "protocol": {
            "split": split_protocol,
            "left": "official Mat2Seq conversion of released atoms",
            "right": "released gpt_text narrative",
            "positive_definition": "same unique released row",
            "paper_metric": f"fixed hash-shuffled candidate batches of {args.paper_pool_size}",
            "population_extension": args.domain == "mp" and args.mp_population == "full_released",
            "task_training_or_selection": False,
        },
    }
    (args.output_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    manifest = {
        "schema_version": 1,
        "dataset_id": "yjeong/GPT-Narratives-for-Materials",
        "dataset_revision": DATASET_REVISION,
        "domain": args.domain,
        "source_file": str(args.parquet.resolve()),
        "source_file_sha256": source_hash,
        "records_sha256": sha256(records),
        "mat2seq_upstream_commit": checkout,
        "split_seed": args.split_seed,
        "mp_population": args.mp_population if args.domain == "mp" else None,
        "paper_pool_seed": args.paper_pool_seed,
        "paper_pool_size": args.paper_pool_size,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(audit, indent=2))
    if not audit["training_ready"]:
        raise SystemExit("CLaC builder retained fewer than 99% before complete-pool filtering")


if __name__ == "__main__":
    main()
