"""Create a MatBind test subset disjoint from TextEdge contrastive training IDs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--textedge-records", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    train_ids = set()
    with args.textedge_records.open() as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if row["split"] == "train":
                    train_ids.add(str(row["material_id"]))
    rows = [json.loads(line) for line in args.records.read_text().splitlines() if line.strip()]
    disjoint = [row for row in rows if str(row["material_id"]) not in train_ids]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records_path = args.output_dir / "records.jsonl"
    records_path.write_text("".join(json.dumps(row) + "\n" for row in disjoint))
    audit = {
        "schema_version": 1,
        "training_ready": True,
        "join_success_rate": 1.0,
        "source_rows": len(rows),
        "rows": len(disjoint),
        "excluded_textedge_train_material_ids": len(rows) - len(disjoint),
        "textedge_train_material_id_overlap": 0,
        "purpose": "independent transfer diagnostic; excludes every MP ID used by TextEdge CL training",
    }
    (args.output_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    manifest = {
        "schema_version": 1,
        "records_sha256": sha256(records_path),
        "source_records_sha256": sha256(args.records),
        "textedge_records_sha256": sha256(args.textedge_records),
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
