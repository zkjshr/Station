import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from station_rl.person_transition_cache import (
    revise_event_evaluation_cache,
    transition_cache_content_digests,
    transition_cache_content_sha256,
)
from tools.train_person_transition import _load_cache

CODE_FILES = [
    "python/station_rl/person_transition_cache.py",
    "python/station_rl/person_transition_data.py",
    "python/station_rl/person_response_data.py",
    "python/station_rl/intent_response_data.py",
    "tools/train_person_transition.py",
    "tools/revise_event_evaluation.py",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.input.resolve() == args.out.resolve():
        raise ValueError("input cache must not be overwritten")
    if args.out.exists() or args.out.with_suffix(".meta.json").exists():
        raise FileExistsError("revision output already exists; choose a new path")
    data = _load_cache(args.input)
    metadata = json.loads(args.input.with_suffix(".meta.json").read_text())
    revised, metadata = revise_event_evaluation_cache(data, metadata)
    metadata["input_cache"] = {
        "path": str(args.input),
        "file_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "content_sha256": transition_cache_content_sha256(args.input),
    }
    metadata["code_sha256"] = {
        name: hashlib.sha256((REPO / name).read_bytes()).hexdigest() for name in CODE_FILES}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **revised)
    args.out.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
    digests = transition_cache_content_digests(args.out)
    metadata["array_sha256"] = digests["arrays"]
    metadata["metadata_sha256"] = digests["metadata"]
    metadata["content_sha256"] = digests["content"]
    metadata["file_sha256"] = hashlib.sha256(args.out.read_bytes()).hexdigest()
    args.out.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("EVENT_EVALUATION_REVISION_DONE", args.out,
          "content_sha256", metadata["content_sha256"], flush=True)


if __name__ == "__main__":
    main()
