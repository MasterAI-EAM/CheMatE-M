"""Stage immutable public sources and record Parquet schemas/checksums."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download


SOURCES = (
    {
        "name": "clac_mp",
        "repo_id": "yjeong/GPT-Narratives-for-Materials",
        "revision": "072455faea40001d1eaa15d9b6d41dea8a406f99",
        "filename": "mp_3d_2020_gpt_narratives.parquet",
        "expected_sha256": "b313e45a469e5bb213d51da8711db43cc68866c36c806766824e37ebab5e3343",
    },
    {
        "name": "clac_jarvis",
        "repo_id": "yjeong/GPT-Narratives-for-Materials",
        "revision": "072455faea40001d1eaa15d9b6d41dea8a406f99",
        "filename": "dft_3d_gpt_narratives.parquet",
        "expected_sha256": "f763a6a1fcefab6e52e1cf247c95adc59396c443c9d0d2750d42d4a84e4e514c",
    },
    {
        "name": "mattext_pretrain30k_train",
        "repo_id": "n0w0f/MatText",
        "revision": "1b31583fd9198f73d2fbd5287d2048205f4a3a03",
        "filename": "data/pretrain30k-00000-of-00001-87b888e9f1d85d6d.parquet",
        "expected_sha256": "709c0c95bd83dc87dd9e8523a609eddbb3f9d152f675748b60e3fc2f8629dfc4",
    },
    {
        "name": "mattext_test",
        "repo_id": "n0w0f/MatText",
        "revision": "1b31583fd9198f73d2fbd5287d2048205f4a3a03",
        "filename": "data/test-00000-of-00001-a4954599cbd00b11.parquet",
        "expected_sha256": "1efba0b08e9e2a48bed1254779d68696e2de66871764c725c614843c141d219a",
    },
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    entries = {}
    for source in SOURCES:
        local = Path(hf_hub_download(
            repo_id=source["repo_id"], repo_type="dataset",
            revision=source["revision"], filename=source["filename"],
            local_dir=args.output_dir,
        ))
        digest = sha256(local)
        if source["expected_sha256"] and digest != source["expected_sha256"]:
            raise ValueError(f"checksum mismatch for {source['name']}")
        parquet = pq.ParquetFile(local)
        entries[source["name"]] = {
            **source,
            "path": str(local.resolve()),
            "size_bytes": local.stat().st_size,
            "sha256": digest,
            "rows": parquet.metadata.num_rows,
            "row_groups": parquet.metadata.num_row_groups,
            "schema": str(parquet.schema_arrow),
        }
    manifest = {"schema_version": 1, "sources": entries}
    (args.output_dir / "source_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
