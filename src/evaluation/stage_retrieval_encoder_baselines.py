"""Stage public retrieval encoders, resolving mutable Hub names to immutable SHAs."""

from __future__ import annotations
import argparse, csv, inspect, json, shutil
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoModel, AutoTokenizer


def rows(path: Path):
    with path.open() as handle:
        return list(csv.DictReader((line for line in handle if not line.startswith("#")), delimiter="\t",
            fieldnames=("name", "hf_repo", "model_path", "context", "pooling", "left_prefix",
                        "right_prefix", "trust_remote_code", "adapter_repo", "adapter_path")))


def make_remote_code_snapshot_local(destination: Path):
    """Remove Hub repo prefixes from auto_map after the exact snapshot is local."""
    config_path = destination / "config.json"
    config = json.loads(config_path.read_text())
    changed = False
    for key, value in config.get("auto_map", {}).items():
        if isinstance(value, str) and "--" in value:
            config["auto_map"][key] = value.split("--", 1)[1]
            changed = True
    if changed:
        config_path.write_text(json.dumps(config, indent=2) + "\n")


def materialize_remote_code(repo: str, revision: str, destination: Path):
    config = json.loads((destination / "config.json").read_text())
    modules = {value.split("--")[-1].split(".")[0]
               for value in config.get("auto_map", {}).values() if isinstance(value, str)}
    if modules and not all((destination / f"{module}.py").is_file() for module in modules):
        online = AutoModel.from_pretrained(repo, revision=revision, trust_remote_code=True)
        sources = {Path(inspect.getfile(online.__class__)), Path(inspect.getfile(online.config.__class__))}
        for source in sources:
            shutil.copy2(source, destination / source.name)
        del online


def main():
    p = argparse.ArgumentParser(); p.add_argument("--registry", required=True); p.add_argument("--manifest", required=True)
    p.add_argument("--scope", choices=("plain", "adapter", "all"), default="all")
    args = p.parse_args(); api = HfApi(); manifest = []
    selected = rows(Path(args.registry))
    if args.scope == "plain": selected = [row for row in selected if not row["adapter_repo"]]
    if args.scope == "adapter": selected = [row for row in selected if row["adapter_repo"]]
    for row in selected:
        trust = row["trust_remote_code"].lower() == "true"
        revision = api.model_info(row["hf_repo"]).sha
        snapshot_download(row["hf_repo"], revision=revision, local_dir=row["model_path"])
        if row["hf_repo"] == "nomic-ai/nomic-embed-text-v1.5":
            code_revision = api.model_info("nomic-ai/nomic-bert-2048").sha
            snapshot_download("nomic-ai/nomic-bert-2048", revision=code_revision,
                              local_dir=row["model_path"], allow_patterns=["*.py"])
        if trust:
            materialize_remote_code(row["hf_repo"], revision, Path(row["model_path"]))
        make_remote_code_snapshot_local(Path(row["model_path"]))
        tokenizer = AutoTokenizer.from_pretrained(row["model_path"], trust_remote_code=trust, local_files_only=True)
        kwargs = {"trust_remote_code": trust, "local_files_only": True}
        adapter_revision = None
        if row["adapter_repo"]:
            adapter_revision = api.model_info(row["adapter_repo"]).sha
            snapshot_download(row["adapter_repo"], revision=adapter_revision, local_dir=row["adapter_path"])
            from adapters import AutoAdapterModel
            model = AutoAdapterModel.from_pretrained(row["model_path"], **kwargs)
            model.load_adapter(row["adapter_path"], set_active=True)
        else:
            model = AutoModel.from_pretrained(row["model_path"], **kwargs)
        manifest.append({**row, "resolved_revision": revision,
                         "remote_code_revision": code_revision if row["hf_repo"] == "nomic-ai/nomic-embed-text-v1.5" else None,
                         "adapter_resolved_revision": adapter_revision,
                         "hidden_size": int(model.config.hidden_size), "vocab_size": len(tokenizer)})
        del model
    out = Path(args.manifest); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"status": "STAGED_AND_LOAD_VALIDATED", "models": manifest}, indent=2) + "\n")


if __name__ == "__main__": main()
