"""Join official TextEdge rows to MP structures and render official Mat2Seq."""

from __future__ import annotations
import argparse, csv, hashlib, json, subprocess
from collections import Counter
from pathlib import Path


def _read(path):
    path = Path(path)
    if path.suffix == ".jsonl": return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    import pandas as pd
    return pd.read_csv(path).to_dict("records")


def _sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def _norm(text): return " ".join(str(text).split()).casefold()


def cif_data_formula(payload):
    """Return the formula encoded in a pymatgen-generated CIF data_ title."""
    for line in str(payload).splitlines():
        if line.startswith("data_"):
            return line[len("data_"):].strip()
    return None


def build(args):
    from mat2seq_integration.official_adapter import OfficialMat2SeqAdapter, UPSTREAM_COMMIT
    from pymatgen.core import Structure
    from transformers import AutoTokenizer
    if args.release_archive:
        textedge_sha = _sha(args.release_archive)
        if textedge_sha != args.expected_textedge_sha256: raise ValueError("TextEdge release checksum does not match")
        official = []
        split_checksums = {}
        for spec in args.split_files:
            split, filename = spec.split("=", 1); split_checksums[split] = _sha(filename)
            with open(filename, newline="") as handle:
                for row in csv.DictReader(handle): row[args.split_column] = split; official.append(row)
        structures, structures_sha = None, textedge_sha
    else:
        textedge_sha, structures_sha = _sha(args.textedge), _sha(args.structures)
        if textedge_sha != args.expected_textedge_sha256: raise ValueError("TextEdge checksum does not match the fixed release")
        if structures_sha != args.expected_structures_sha256: raise ValueError("structure checksum does not match the fixed release")
        official = _read(args.textedge); structures = {str(r[args.structure_id_column]): r for r in _read(args.structures)}
        split_checksums = {}
    checkout = subprocess.check_output(["git", "-C", args.mat2seq_repository, "rev-parse", "HEAD"], text=True).strip()
    if checkout != UPSTREAM_COMMIT: raise ValueError(f"Mat2Seq checkout {checkout} != pinned {UPSTREAM_COMMIT}")
    adapter = OfficialMat2SeqAdapter(args.mat2seq_repository); tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    expected = {"train", "validation", "test"}; actual = {str(r[args.split_column]) for r in official}
    if actual != expected: raise ValueError(f"official split values must be {sorted(expected)}, got {sorted(actual)}")
    successes, failures = [], []
    for row in official:
        material_id = str(row[args.id_column]); structure_row = structures.get(material_id) if structures is not None else row
        try:
            if structure_row is None: raise KeyError("missing_structure")
            payload = structure_row[args.structure_column]
            if args.require_cif_data_formula_match:
                expected_formula = str(row.get(args.formula_column, "")).strip()
                observed_formula = cif_data_formula(payload)
                if observed_formula != expected_formula:
                    raise ValueError(
                        "structure_formula_mismatch: "
                        f"row={expected_formula!r}, cif_data={observed_formula!r}"
                    )
            structure = Structure.from_str(payload, fmt="cif") if isinstance(payload, str) else Structure.from_dict(payload)
            mat2seq = adapter.structure_to_text(structure)
            description = str(row[args.description_column])
            record = {"material_id": material_id, "split": str(row[args.split_column]), "mat2seq": mat2seq,
                      "description": description, "formula": str(row.get(args.formula_column, "")),
                      "band_gap": row.get(args.band_gap_column), "volume": row.get(args.volume_column),
                      "gap_type": row.get(args.gap_type_column),
                      "mat2seq_tokens": len(tokenizer(mat2seq, add_special_tokens=True, truncation=False)["input_ids"]),
                      "description_tokens": len(tokenizer(description, add_special_tokens=True, truncation=False)["input_ids"]),
                      "provenance": {"textedge_version": args.textedge_version, "structure_version": args.structure_version,
                                     "textedge_sha256": textedge_sha, "structures_sha256": structures_sha,
                                     "mat2seq_upstream_commit": checkout, "adapter_sha256": adapter.adapter_sha256()}}
            successes.append(record)
        except Exception as exc:
            failures.append({"material_id": material_id, "split": str(row[args.split_column]), "error": f"{type(exc).__name__}: {exc}"})
    rate = len(successes) / len(official) if official else 0
    def duplicates(key):
        counts = Counter(_norm(row[key]) for row in successes)
        return sum(v - 1 for v in counts.values() if v > 1)
    audit = {"schema_version": 1, "official_rows": len(official), "joined_rows": len(successes), "join_success_rate": rate,
             "training_ready": rate >= .99, "split_counts": Counter(r["split"] for r in successes), "split_sha256": split_checksums,
             "conversion_failures": failures, "duplicate_mat2seq": duplicates("mat2seq"),
             "duplicate_descriptions": duplicates("description"), "duplicate_compositions": duplicates("formula"),
             "token_lengths": {key: {"min": min((r[key] for r in successes), default=0), "max": max((r[key] for r in successes), default=0)}
                               for key in ("mat2seq_tokens", "description_tokens")}}
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    (output / "audit.json").write_text(json.dumps(audit, indent=2, default=dict) + "\n")
    (output / "records.jsonl").write_text("\n".join(json.dumps(r) for r in successes) + "\n")
    (output / "manifest.json").write_text(json.dumps({"textedge_version": args.textedge_version, "structure_version": args.structure_version,
                                                      "textedge_sha256": textedge_sha, "structures_sha256": structures_sha,
                                                      "records_sha256": _sha(output / "records.jsonl")}, indent=2) + "\n")
    if rate < .99: raise SystemExit("structure join below 99%; formal training is blocked; see audit.json")


def main():
    p = argparse.ArgumentParser(description="Build audited TextEdge Mat2Seq-description pairs")
    p.add_argument("--textedge"); p.add_argument("--structures"); p.add_argument("--output-dir", required=True)
    p.add_argument("--release-archive"); p.add_argument("--split-files", nargs="*", default=[])
    p.add_argument("--mat2seq-repository", required=True); p.add_argument("--tokenizer", required=True)
    p.add_argument("--textedge-version", required=True); p.add_argument("--structure-version", required=True)
    p.add_argument("--expected-textedge-sha256", required=True); p.add_argument("--expected-structures-sha256")
    p.add_argument("--id-column", default="material_id"); p.add_argument("--structure-id-column", default="material_id")
    p.add_argument("--split-column", default="split"); p.add_argument("--description-column", default="description")
    p.add_argument("--structure-column", default="structure"); p.add_argument("--formula-column", default="formula")
    p.add_argument("--band-gap-column", default="band_gap"); p.add_argument("--volume-column", default="volume")
    p.add_argument("--gap-type-column", default="gap_type")
    p.add_argument("--require-cif-data-formula-match", action="store_true",
                   help="fail closed when an embedded CIF data_ formula differs from its row formula")
    build(p.parse_args())


if __name__ == "__main__": main()
