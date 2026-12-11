import argparse
import json
import pickle
from pathlib import Path
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
from station_rl.intent_response_data import seed_split
from station_rl.spatial_temporal_model import build_spatial_temporal_model, rollout_selection_metrics
from station_rl.evac_calibration import apply_checkpoint_evac_scale


def _rows(data, mask):
    metadata = {"feature_names", "family_names", "arm_names", "source_files"}
    return {key: (value if key in metadata else value[mask])
            for key, value in data.items()
            if key in metadata or (isinstance(value, np.ndarray) and value.ndim > 0 and len(value) == len(mask))}


def evaluate_matrix(model_path, data_path, steps_path, out_path, split="test", device="cpu"):
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model = build_spatial_temporal_model(
        len(checkpoint["feature_names"]), hidden=checkpoint["config"]["hidden"],
        architecture=checkpoint["config"].get("architecture", "spatial_temporal"))
    model.load_state_dict(checkpoint["state_dict"])
    apply_checkpoint_evac_scale(model, checkpoint)
    model.eval()
    with np.load(data_path, allow_pickle=False) as raw:
        samples = {key: raw[key] for key in raw.files}
    with Path(steps_path).open("rb") as handle:
        steps = pickle.load(handle)
    split_mask = np.asarray([seed_split(int(seed)) == split for seed in samples["seed"]])
    selected = _rows(samples, split_mask)
    mean, std = checkpoint["mean"].numpy(), checkpoint["std"].numpy()

    def evaluate(data):
        with torch.no_grad():
            return rollout_selection_metrics(model, data, steps, mean, std, device)

    family_names = [str(value) for value in samples["family_names"]]
    result = {
        "model": str(model_path), "data": str(data_path), "steps": str(steps_path),
        "split": split, "overall": evaluate(selected), "families": {},
    }
    for family_index, family in enumerate(family_names):
        family_mask = split_mask & (samples["family"] == family_index)
        result["families"][family] = evaluate(_rows(samples, family_mask))
    groups = set(int(value) for value in np.unique(selected["group"]))
    result["coverage"] = {
        "groups": len(groups),
        "four_step_groups": sum(int(steps.get(group, {}).get("steps", 0)) == 4 for group in groups),
        "evaluated_groups": result["overall"]["count"] if result["overall"] else 0,
        "family_count": len(family_names),
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--steps", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    result = evaluate_matrix(args.model, args.data, args.steps, args.out, args.split, args.device)
    print("ROLLOUT_MATRIX", result["coverage"])
    for family, metrics in result["families"].items():
        if metrics:
            print(f"{family}: score={metrics['score']:.4f}, alive={metrics['alive_mae']:.3f}, exit={metrics['exit_evac_mae']:.3f}, zero={metrics['zero_exit_evac_mae']:.3f}")


if __name__ == "__main__":
    main()
