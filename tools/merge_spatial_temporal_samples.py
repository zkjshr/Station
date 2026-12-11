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
        for key in ("neighbor_features", "history_features"):
            if key not in delta or len(delta[key]) != n:
                raise ValueError(f"delta length mismatch: {key}")
            if not np.isfinite(delta[key]).all():
                raise ValueError(f"non-finite delta: {key}")
            merged[key] = delta[key]
    np.savez_compressed(args.out, **merged)
    meta = json.loads(args.delta.with_suffix(".meta.json").read_text())
    meta["spatial_temporal_schema"] = 1
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"SPATIAL_TEMPORAL_SAMPLES_MERGED rows={n}")


if __name__ == "__main__":
    main()
