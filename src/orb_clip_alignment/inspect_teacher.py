#!/usr/bin/env python3
"""Print the exact ORB provenance values that must be pinned before caching."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path

from orb_models.forcefield import pretrained

from orb_clip_alignment.cache_teacher import (
    TEACHER_NAME,
    hash_file,
    hash_state_dict,
    installed_revision,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output")
    args = parser.parse_args()
    teacher, adapter = getattr(pretrained, TEACHER_NAME)(device="cuda", compile=False)
    cache_root = Path(os.environ["CACHED_PATH_CACHE_ROOT"])
    cached_files = [path for path in cache_root.rglob("*") if path.is_file() and path.stat().st_size > 1024]
    payload = {
        "teacher_name": TEACHER_NAME,
        "orb_models_version": importlib.metadata.version("orb-models"),
        "orb_models_revision": installed_revision(),
        "model_state_sha256": hash_state_dict(teacher),
        "model_cache_files": [
            {"path": str(path), "bytes": path.stat().st_size, "sha256": hash_file(path)}
            for path in sorted(cached_files)
        ],
        "adapter_class": f"{type(adapter).__module__}.{type(adapter).__name__}",
        "adapter_public_attributes": {
            key: repr(value)
            for key, value in sorted(vars(adapter).items())
            if not key.startswith("_")
        },
    }
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    if args.output:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered + "\n")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
