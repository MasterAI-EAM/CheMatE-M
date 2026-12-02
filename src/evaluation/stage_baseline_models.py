"""Stage immutable public baseline snapshots and validate the shared matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModel, AutoTokenizer


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_registry(path: Path) -> list[dict]:
    fields = (
        "name", "model_path", "tokenizer_path", "context_length",
        "common_pooling", "native_pooling", "hf_repo", "revision", "group",
        "tokenizer_backend", "attention_backend",
    )
    rows = []
    with path.open() as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            values = line.rstrip("\n").split("\t")
            if len(values) != len(fields):
                raise ValueError(f"registry row has {len(values)} fields, expected {len(fields)}")
            rows.append(dict(zip(fields, values)))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--group", default="external_new")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()

    selected = [row for row in read_registry(Path(args.registry)) if row["group"] == args.group]
    if not selected:
        raise SystemExit(f"no registry entries for group={args.group}")
    output = []
    for row in selected:
        destination = Path(row["model_path"])
        if args.download:
            snapshot_download(
                repo_id=row["hf_repo"], revision=row["revision"],
                local_dir=destination,
            )
        if not destination.is_dir():
            raise FileNotFoundError(destination)
        config = AutoConfig.from_pretrained(destination, local_files_only=True)
        use_fast = row["tokenizer_backend"] != "slow"
        tokenizer = AutoTokenizer.from_pretrained(
            destination, local_files_only=True, use_fast=use_fast
        )
        model = AutoModel.from_pretrained(destination, local_files_only=True)
        hidden_size = int(config.hidden_size)
        if hidden_size != 768:
            raise ValueError(f"{row['name']} hidden_size={hidden_size}; Table-2 requires 768")
        if model.get_input_embeddings() is None:
            raise ValueError(f"{row['name']} has no input embeddings")
        files = {}
        for path in sorted(destination.iterdir()):
            if path.is_file() and path.name not in {".lock"}:
                files[path.name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
        output.append({
            "name": row["name"], "hf_repo": row["hf_repo"],
            "revision": row["revision"], "path": str(destination),
            "hidden_size": hidden_size, "vocab_size": len(tokenizer),
            "context_length": int(row["context_length"]), "files": files,
            "tokenizer_backend": row["tokenizer_backend"],
            "attention_backend": row["attention_backend"],
        })
        del model
    manifest = Path(args.manifest)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"status": "BASELINE_MODELS_STAGED", "models": output}, indent=2) + "\n")
    print(json.dumps({"status": "BASELINE_MODELS_STAGED", "models": len(output)}))


if __name__ == "__main__":
    main()
