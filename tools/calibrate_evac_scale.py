import argparse
from pathlib import Path
import pickle
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
from station_rl.evac_calibration import calibrate_checkpoint
from tools.train_conservative_field import _subset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--steps", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    with np.load(args.data, allow_pickle=False) as raw:
        samples = {key: raw[key] for key in raw.files}
    val = _subset(samples, "val")
    mask = val["requested_horizon"] <= 2.0
    val = {key: value[mask] for key, value in val.items()
           if isinstance(value, np.ndarray) and value.ndim > 0 and len(value) == len(mask)}
    with args.steps.open("rb") as handle:
        steps = pickle.load(handle)
    scale = calibrate_checkpoint(args.model, args.out, val, steps, args.device)
    print("EVAC_SCALE", scale.tolist())


if __name__ == "__main__":
    main()
