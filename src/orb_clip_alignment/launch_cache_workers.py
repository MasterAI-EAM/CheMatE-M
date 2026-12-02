#!/usr/bin/env python3
"""Launch four isolated ORB cache workers inside one four-GPU allocation."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-shards", type=int, default=4)
    parser.add_argument("--provenance")
    parser.add_argument("cache_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cache_args = args.cache_args[1:] if args.cache_args[:1] == ["--"] else args.cache_args
    if args.provenance:
        provenance = json.loads(Path(args.provenance).read_text())
        cache_args.extend(
            [
                "--expected-orb-models-version",
                str(provenance["orb_models_version"]),
                "--expected-orb-models-revision",
                str(provenance["orb_models_revision"]),
                "--expected-model-state-sha256",
                str(provenance["model_state_sha256"]),
                "--graph-params-json",
                json.dumps(provenance["adapter_public_attributes"], sort_keys=True),
            ]
        )
    processes = []
    for shard in range(args.num_shards):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(shard)
        env["XDG_CACHE_HOME"] = f"/tmp/orb_clip_xdg_{shard}"
        env["WARP_CACHE_PATH"] = f"/tmp/orb_clip_warp_{shard}"
        Path(env["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)
        Path(env["WARP_CACHE_PATH"]).mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            "-m",
            "orb_clip_alignment.cache_teacher",
            *cache_args,
            "--num-shards",
            str(args.num_shards),
            "--shard-index",
            str(shard),
        ]
        processes.append((shard, subprocess.Popen(command, env=env)))
    failed = []
    for shard, process in processes:
        code = process.wait()
        if code:
            failed.append((shard, code))
    if failed:
        print(f"cache workers failed: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
