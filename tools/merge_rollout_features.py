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
        if not any(key in delta for key in ("X", "exit_offsets", "grid_neighbors", "grid_connect", "grid_cell")):
            raise ValueError("delta has no supported feature arrays")
        if "X" in delta and delta["X"].shape != base["X"].shape:
            raise ValueError("rollout feature shape mismatch")
        if "X" in delta and not np.isfinite(delta["X"]).all():
            raise ValueError("non-finite rollout features")
        if "exit_offsets" in delta:
            if delta["exit_offsets"].shape != (len(base["X"]), 4, 2):
                raise ValueError("exit offset shape mismatch")
            if not np.isfinite(delta["exit_offsets"]).all():
                raise ValueError("non-finite exit offsets")
        for key in ("grid_neighbors", "grid_connect"):
            if key in delta:
                if delta[key].shape != (len(base["X"]), 4) or not np.isfinite(delta[key]).all():
                    raise ValueError(f"grid topology shape mismatch: {key}")
        if "grid_cell" in delta and (
                delta["grid_cell"].shape != (len(base["X"]),)
                or not np.isfinite(delta["grid_cell"]).all() or np.any(delta["grid_cell"] <= 0)):
            raise ValueError("invalid grid cell sizes")
        merged = {key: base[key] for key in base.files}
        for key in delta.files:
            merged[key] = delta[key]
    np.savez_compressed(args.out, **merged)
    meta = json.loads(args.delta.with_suffix(".meta.json").read_text())
    if "X" in delta.files:
        meta["rollout_feature_schema"] = 2
    if "exit_offsets" in delta.files:
        meta["exit_offset_schema"] = 1
    if "grid_neighbors" in delta.files:
        meta["grid_topology_schema"] = 1
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("ROLLOUT_FEATURES_MERGED", merged["X"].shape)


if __name__ == "__main__":
    main()
