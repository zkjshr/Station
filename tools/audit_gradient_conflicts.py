import argparse
import itertools
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
from station_rl.conservative_field_model import conservative_loss
from station_rl.evac_calibration import apply_checkpoint_evac_scale
from station_rl.field_response_model import _batch_indices
from station_rl.gradient_audit import gradient_cosine, loss_gradients, parameter_norm
from station_rl.spatial_temporal_model import (
    build_spatial_temporal_model, _tensors, rollout_consistency_loss,
)
from tools.train_conservative_field import _subset

TASKS = ("destination", "velocity", "density", "evac", "alive")


def _rows(data, mask):
    metadata = {"feature_names", "family_names", "arm_names", "source_files"}
    return {key: value if key in metadata else value[mask]
            for key, value in data.items()
            if key in metadata or (isinstance(value, np.ndarray) and value.ndim > 0 and len(value) == len(mask))}


def _losses(model, batch):
    output = model(
        batch["x"], batch["current"], batch["neighbor_features"], batch["history_features"],
        batch["exit_features"], batch["area"], batch["group"], batch["exit_offsets"],
        batch["grid_neighbors"], batch["grid_connect"], batch["grid_cell"], batch["dt"])
    return conservative_loss(
        output, batch["current"], batch["future"], batch["area"], batch["group"],
        batch["responded"], batch["evac_target"], response_weight=0.0)


def _audit_gradients(model, batch, parameters):
    return loss_gradients(_losses(model, batch), parameters)


def _row(gradients):
    row = {f"norm/{task}": parameter_norm(gradients[task]) for task in TASKS}
    for first, second in itertools.combinations(TASKS, 2):
        row[f"cos/{first}/{second}"] = gradient_cosine(gradients[first], gradients[second])
    return row


def _summarize(rows, prefix):
    def value(row, key, field="mean"):
        item = row[key]
        return item[field] if isinstance(item, dict) else item

    summary = {}
    for task in TASKS:
        values = np.asarray([value(row, f"{prefix}norm/{task}") for row in rows])
        summary[f"norm/{task}"] = {"mean": float(values.mean()), "median": float(np.median(values))}
    for first, second in itertools.combinations(TASKS, 2):
        key = f"{prefix}cos/{first}/{second}"
        values = np.asarray([value(row, key) for row in rows])
        negative = np.asarray([value(row, key, "negative_fraction") if isinstance(row[key], dict)
                               else float(row[key] < -0.05) for row in rows])
        strong_negative = np.asarray([value(row, key, "strong_negative_fraction") if isinstance(row[key], dict)
                                      else float(row[key] < -0.2) for row in rows])
        summary[f"cos/{first}/{second}"] = {
            "mean": float(values.mean()), "median": float(np.median(values)),
            "negative_fraction": float(negative.mean()),
            "strong_negative_fraction": float(strong_negative.mean()),
        }
    return summary


def audit_model(model_path, data_path, steps_path, out_path, batches_per_stratum=2):
    saved = torch.load(model_path, map_location="cpu", weights_only=True)
    model = build_spatial_temporal_model(
        len(saved["feature_names"]), hidden=saved["config"]["hidden"],
        architecture=saved["config"].get("architecture", "spatial_temporal"))
    model.load_state_dict(saved["state_dict"])
    apply_checkpoint_evac_scale(model, saved)
    model.eval()
    with np.load(data_path, allow_pickle=False) as raw:
        samples = {key: raw[key] for key in raw.files}
    val = _subset(samples, "val")
    parameter_groups = {
        "trunk": list(model.trunk.parameters()),
        "output_head": list(model.output_head.parameters()),
        "exit_evac_head": list(model.exit_evac_head.parameters()),
    }
    rows = []
    for family_index, family in enumerate(samples["family_names"]):
        for horizon in (0.5, 1.0, 2.0):
            mask = (val["family"] == family_index) & (val["requested_horizon"] == horizon)
            data = _rows(val, mask)
            batches = list(_batch_indices(data["group"], 16))[:batches_per_stratum]
            for subset_name, parameters in parameter_groups.items():
                gradient_rows = []
                for indices in batches:
                    batch = _tensors(data, indices, saved["mean"].numpy(), saved["std"].numpy(), "cpu")
                    gradient_rows.append(_row(_audit_gradients(model, batch, parameters)))
                rows.append({
                    "family": str(family), "horizon": horizon, "subset": subset_name,
                    "batch_count": len(batches), **_summarize(gradient_rows, ""),
                })
    with Path(steps_path).open("rb") as handle:
        steps = pickle.load(handle)
    rollout_rows = []
    model.train()
    for family_name in ("multi_seq", "time35_single19"):
        family_index = list(samples["family_names"]).index(family_name)
        groups = [int(group) for group in np.unique(val["group"][val["family"] == family_index])
                  if group in steps and steps[group]["steps"] == 4][:2]
        for group in groups:
            indices = np.flatnonzero(val["group"] == group)
            batch = _tensors(val, indices, saved["mean"].numpy(), saved["std"].numpy(), "cpu")
            losses = rollout_consistency_loss(
                model, batch, np.arange(len(indices)), saved["mean"].numpy(),
                saved["std"].numpy(), steps, "cpu", response_weight=0.0)
            gradients = loss_gradients(losses, parameter_groups["trunk"])
            rollout_rows.append({"family": family_name, "group": group, **_row(gradients)})
    model.eval()
    result = {
        "model": str(model_path), "data": str(data_path), "steps": str(steps_path),
        "device": "cpu", "batches_per_stratum": batches_per_stratum,
        "direct_summary": _summarize(rows, ""),
        "rows": rows, "rollout_rows": rollout_rows,
        "rollout_summary": _summarize(rollout_rows, "") if rollout_rows else None,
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
    parser.add_argument("--batches-per-stratum", type=int, default=2)
    args = parser.parse_args()
    result = audit_model(args.model, args.data, args.steps, args.out, args.batches_per_stratum)
    print("GRADIENT_AUDIT_WRITTEN", args.out, "rows", len(result["rows"]), "rollout", len(result["rollout_rows"]))
    for pair, metrics in result["direct_summary"].items():
        if pair.startswith("cos/"):
            print(pair, metrics)


if __name__ == "__main__":
    main()
