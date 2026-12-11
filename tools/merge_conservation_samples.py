import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--delta", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with np.load(args.base, allow_pickle=False) as base, np.load(args.delta, allow_pickle=False) as delta:
        n = len(base["X"])
        merged = {key: base[key] for key in base.files}
        for key in ("exit_features", "evac_target", "future_alive"):
            if key not in delta or len(delta[key]) != n:
                raise ValueError(f"delta length mismatch: {key}")
            if not np.isfinite(delta[key]).all():
                raise ValueError(f"non-finite delta: {key}")
            merged[key] = delta[key]
    np.savez_compressed(args.out, **merged)
    meta_source = args.delta.with_suffix(".meta.json")
    meta = json.loads(meta_source.read_text())
    meta["conservation_schema"] = 1
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"CONSERVATION_SAMPLES_MERGED rows={n}")


if __name__ == "__main__":
    main()
