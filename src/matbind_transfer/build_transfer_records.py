"""Build the MatBind paper validation pool with our official Mat2Seq view.

The target texts and material split come from pinned MatBind files. Structures
are represented by Mat2Seq strings already rendered from the fixed MP-2022
snapshot with the pinned upstream Mat2Seq converter.  This is therefore an
adaptation of MatBind's structure--text benchmark, not a claim that our text
encoder implements MatBind's CGCNN structure tower.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def norm(value: object) -> str:
    return " ".join(str(value).split()).casefold()


def read_textedge(path: Path) -> list[dict]:
    records = []
    with path.open() as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                records.append(row)
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--official-audit", type=Path, required=True)
    parser.add_argument("--textedge-records", type=Path, required=True)
    parser.add_argument("--textedge-manifest", type=Path, required=True)
    parser.add_argument("--mp-snapshot", type=Path, required=True)
    parser.add_argument("--expected-mp-sha256", required=True)
    parser.add_argument("--mat2seq-repository", type=Path, required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    official_audit = json.loads(args.official_audit.read_text())
    merge_order = official_audit["protocol"]["merge_order"]
    frames = {
        "crystal_structure.parquet": pd.read_parquet(
            args.data_dir / "crystal_structure.parquet", columns=["material_id"]
        ),
        "text.parquet": pd.read_parquet(
            args.data_dir / "text.parquet", columns=["material_id", "text"]
        ),
    }
    merged = frames[merge_order[0]]
    for filename in merge_order[1:]:
        merged = merged.merge(frames[filename], on="material_id", how="outer")
    structure_ids = set(frames["crystal_structure.parquet"].material_id.astype(str))
    merged["has_structure"] = merged.material_id.astype(str).isin(structure_ids)
    central_modality = official_audit["protocol"]["central_modality"]
    if central_modality == "text":
        eligible = merged.dropna(subset=["text"])
    elif central_modality == "crystal_structure":
        eligible = merged[merged.has_structure]
    else:
        raise ValueError(f"unsupported central modality: {central_modality}")
    shuffled = eligible.sample(frac=1.0, random_state=42)
    train, validation = train_test_split(shuffled, train_size=.95, random_state=42)
    paired_train = train[train.has_structure & train.text.notna()]
    paired_validation = validation[validation.has_structure & validation.text.notna()]
    expected_counts = official_audit["counts"]
    actual_counts = (len(train), len(validation), len(paired_train), len(paired_validation))
    audited_counts = (
        expected_counts["train_central"],
        expected_counts["validation_central"],
        expected_counts["train_crystal_text_pairs"],
        expected_counts["validation_crystal_text_pairs"],
    )
    if actual_counts != audited_counts:
        raise RuntimeError(f"reconstructed counts {actual_counts} != audited {audited_counts}")

    source = read_textedge(args.textedge_records)
    if sha256(args.mp_snapshot) != args.expected_mp_sha256:
        raise ValueError("MP snapshot checksum mismatch")
    validation_ids = set(paired_validation.material_id.astype(str))
    snapshot_frame = pd.read_json(args.mp_snapshot)
    structures = {}
    for material_id, entry in zip(snapshot_frame.material_id, snapshot_frame.entry):
        material_id = str(material_id)
        if material_id in validation_ids:
            if material_id in structures:
                raise ValueError(f"duplicate MP snapshot material_id: {material_id}")
            structures[material_id] = entry["structure"]
    from mat2seq_integration.official_adapter import OfficialMat2SeqAdapter, UPSTREAM_COMMIT
    from pymatgen.core import Structure
    import subprocess

    checkout = subprocess.check_output(
        ["git", "-C", str(args.mat2seq_repository), "rev-parse", "HEAD"], text=True
    ).strip()
    if checkout != UPSTREAM_COMMIT:
        raise ValueError(f"Mat2Seq checkout {checkout} != pinned {UPSTREAM_COMMIT}")
    adapter = OfficialMat2SeqAdapter(args.mat2seq_repository)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    output_rows = []
    missing = []
    failures = []
    for row in paired_validation.itertuples(index=False):
        material_id = str(row.material_id)
        structure_dict = structures.get(material_id)
        if structure_dict is None:
            missing.append(material_id)
            continue
        try:
            structure = Structure.from_dict(structure_dict)
            mat2seq = adapter.structure_to_text(structure)
            description = str(row.text)
            output_rows.append({
                "material_id": material_id,
                "split": "test",
                "mat2seq": mat2seq,
                "description": description,
                "formula": structure.composition.reduced_formula,
                "mat2seq_tokens": len(tokenizer(
                    mat2seq, add_special_tokens=True, truncation=False
                )["input_ids"]),
                "description_tokens": len(tokenizer(
                    description, add_special_tokens=True, truncation=False
                )["input_ids"]),
                "provenance": {
                    "benchmark": "MatBind released structure-text validation-as-test",
                    "matbind_data_revision": "31d03e029b72a4723e9610f4a6866d4f6f44908f",
                    "matbind_code_commit": "113bfbe9ced36068f0f6426aa7d6a2c508c2fb10",
                    "mp_snapshot_sha256": args.expected_mp_sha256,
                    "mat2seq_upstream_commit": checkout,
                },
            })
        except Exception as exc:
            failures.append({"material_id": material_id, "error": f"{type(exc).__name__}: {exc}"})

    paired_val_ids = set(paired_validation.material_id.astype(str))
    te_train_ids = {
        str(row["material_id"]) for row in source if row["split"] == "train"
    }
    te_train_descriptions = {
        norm(row["description"]) for row in source if row["split"] == "train"
    }
    val_descriptions = set(map(norm, paired_validation.text))
    success_rate = len(output_rows) / len(paired_validation)
    audit = {
        "schema_version": 1,
        "official_validation_pairs": len(paired_validation),
        "joined_mat2seq_rows": len(output_rows),
        "join_success_rate": success_rate,
        "training_ready": success_rate >= .99,
        "missing_material_ids": missing,
        "conversion_failures": failures,
        "textedge_training_contamination": {
            "material_id_overlap": len(paired_val_ids & te_train_ids),
            "material_id_fraction": len(paired_val_ids & te_train_ids) / len(paired_val_ids),
            "exact_normalized_description_overlap": len(val_descriptions & te_train_descriptions),
            "description_fraction": len(val_descriptions & te_train_descriptions) / len(val_descriptions),
        },
        "protocol": {
            "candidate_pool": "released MatBind validation-as-test crystal-text intersection",
            "positive_definition": "same material_id",
            "split_seed": 42,
            "split_train_fraction": .95,
            "merge_order": merge_order,
            "central_modality": central_modality,
            "paper_count_mismatch_disclosed": not all(official_audit["paper_counts_match"].values()),
            "matbind_text_processing": "unaltered official Robocrystallographer text; model tokenizer applied at evaluation",
            "structure_processing": "pinned official Mat2Seq converter over fixed MP 2023-02-07 snapshot",
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records_path = args.output_dir / "records.jsonl"
    records_path.write_text("".join(json.dumps(row) + "\n" for row in output_rows))
    (args.output_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    textedge_manifest = json.loads(args.textedge_manifest.read_text())
    manifest = {
        "schema_version": 1,
        "records_sha256": sha256(records_path),
        "official_audit_sha256": sha256(args.official_audit),
        "textedge_records_sha256": textedge_manifest["records_sha256"],
        "mp_snapshot_sha256": sha256(args.mp_snapshot),
        "text_parquet_sha256": sha256(args.data_dir / "text.parquet"),
        "crystal_structure_parquet_sha256": sha256(args.data_dir / "crystal_structure.parquet"),
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(audit, indent=2))
    if success_rate < .99:
        raise SystemExit("Mat2Seq join below 99%; evaluation blocked")


if __name__ == "__main__":
    main()
