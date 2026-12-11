import argparse
import json
from pathlib import Path

import numpy as np


def prepare_npz(source, output, max_ped=500):
    source = Path(source)
    output = Path(output)
    if max_ped <= 0:
        raise ValueError("max_ped 必须为正")
    with np.load(source, allow_pickle=True) as archive:
        arrays = {key: archive[key] for key in archive.files}
    exits = np.asarray(arrays["cells_exits"], dtype=np.float32).copy()
    exits[..., [3, 5]] *= np.float32(max_ped)
    arrays["cells_exits"] = exits
    n = len(arrays["length"])
    arrays["scale_per_ep"] = np.full(n, np.log(float(max_ped) / 1000.0),
                                    dtype=np.float32)
    arrays["src_tier"] = np.array([f"p{max_ped}"] * n, dtype=object)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **arrays)
    meta_path = source.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta["cell"] = "train_spawn"
    meta["training_transform"] = {
        "queue_throughput": "fraction_to_people",
        "evac_frac": "unchanged_fraction",
        "max_pedestrians": int(max_ped),
        "source": str(source),
    }
    output.with_suffix(".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", action="append", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-ped", type=int, default=500)
    args = parser.parse_args()
    for source in args.npz:
        output = Path(args.out_dir) / Path(source).name
        prepare_npz(source, output, max_ped=args.max_ped)
        print("PREPARED", source, output, flush=True)


if __name__ == "__main__":
    main()
