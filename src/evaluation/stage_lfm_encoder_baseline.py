"""Stage and validate the immutable LFM2.5 encoder baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModel, AutoTokenizer


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()

    destination = Path(args.destination)
    snapshot_download(
        repo_id=args.repo,
        revision=args.revision,
        local_dir=destination,
    )
    config = AutoConfig.from_pretrained(
        destination, local_files_only=True, trust_remote_code=True
    )
    tokenizer = AutoTokenizer.from_pretrained(
        destination, local_files_only=True, trust_remote_code=True
    )
    model = AutoModel.from_pretrained(
        destination, local_files_only=True, trust_remote_code=True
    ).eval()
    if int(config.hidden_size) != 1024:
        raise RuntimeError(f"unexpected hidden size: {config.hidden_size}")
    if int(config.max_position_embeddings) != 128000:
        raise RuntimeError(
            f"unexpected context length: {config.max_position_embeddings}"
        )
    if model.get_input_embeddings() is None:
        raise RuntimeError("LFM encoder exposes no input embeddings")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the staging gate")

    batch = tokenizer(
        ["A crystalline material has an ordered periodic structure."],
        return_tensors="pt",
    )
    model = model.to("cuda")
    batch = {key: value.to("cuda") for key, value in batch.items()}
    with torch.no_grad():
        output = model(**batch)
    hidden = output.last_hidden_state
    if hidden.ndim != 3 or hidden.shape[-1] != 1024:
        raise RuntimeError(f"unexpected encoder output shape: {tuple(hidden.shape)}")

    files = {}
    for path in sorted(destination.iterdir()):
        if path.is_file() and path.name != ".lock":
            files[path.name] = {
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
    manifest = {
        "status": "LFM_ENCODER_BASELINE_STAGED",
        "repo": args.repo,
        "revision": args.revision,
        "path": str(destination),
        "hidden_size": int(config.hidden_size),
        "context_length": int(config.max_position_embeddings),
        "vocab_size": len(tokenizer),
        "tokenizer_class": type(tokenizer).__name__,
        "model_class": type(model).__name__,
        "cuda_forward_shape": list(hidden.shape),
        "files": files,
    }
    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": manifest["status"], "path": str(destination)}))


if __name__ == "__main__":
    main()
