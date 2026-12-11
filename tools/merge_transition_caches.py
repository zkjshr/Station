import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from station_rl.person_transition_cache import merge_transition_caches, transition_cache_content_digests
from tools.train_person_transition import _load_cache

CODE_FILES = [
    "python/station_rl/person_transition_cache.py",
    "python/station_rl/intent_response_data.py",
    "tools/merge_transition_caches.py",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed-roles", type=Path)
    args = parser.parse_args()
    if args.out.suffix != ".npz":
        raise ValueError("--out must be an .npz path")
    caches = []
    input_records = []
    for path in args.inputs:
        data = _load_cache(path)
        metadata = json.loads(path.with_suffix(".meta.json").read_text())
        caches.append((data, metadata))
        input_records.append({"path": str(path),
                              "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    roles = json.loads(args.seed_roles.read_text()) if args.seed_roles is not None else None
    data, metadata = merge_transition_caches(caches, seed_roles=roles)
    metadata["input_caches"] = input_records
    metadata["code_sha256"] = {
        name: hashlib.sha256((REPO / name).read_bytes()).hexdigest() for name in CODE_FILES}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **data)
    args.out.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
    digests = transition_cache_content_digests(args.out)
    metadata["array_sha256"] = digests["arrays"]
    metadata["metadata_sha256"] = digests["metadata"]
    metadata["content_sha256"] = digests["content"]
    metadata["file_sha256"] = hashlib.sha256(args.out.read_bytes()).hexdigest()
    args.out.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("MERGED_TRANSITION_CACHE_DONE", args.out, "rows", len(data["base"]),
          "groups", len(data["grid_nx"]), "content_sha256", metadata["content_sha256"],
          "file_sha256", metadata["file_sha256"], flush=True)


if __name__ == "__main__":
    main()
