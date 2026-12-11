import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
from station_rl.field_response_data import normalise_cells
from station_rl.online_rollout import rollout
from station_rl.sign_response import load_rows
from station_rl.spatial_temporal_model import build_spatial_temporal_model
from station_rl.evac_calibration import apply_checkpoint_evac_scale


def _metrics(predicted_cells, actual_cells, predicted_alive):
    actual = normalise_cells(actual_cells)
    predicted = normalise_cells(predicted_cells)
    n_exits = actual.shape[1] - 4
    actual_alive = float((actual[:, -1] * float(actual_cells["grid"]["cell"]) ** 2
                          * np.asarray(actual_cells["walkable"])).sum())
    destination_mask = ((actual[:, -1] * float(actual_cells["grid"]["cell"]) ** 2
                         * np.asarray(actual_cells["walkable"])) > 1e-6) & (actual[:, :n_exits].sum(axis=1) > 0.5)
    return {
        "destination_tv": float(0.5 * np.abs(predicted[destination_mask, :n_exits] - actual[destination_mask, :n_exits]).sum(axis=1).mean()) if destination_mask.any() else 0.0,
        "speed_mae": float(np.abs(predicted[:, 4] - actual[:, 4]).mean()),
        "density_mae": float(np.abs(predicted[:, -1] - actual[:, -1]).mean()),
        "alive_mae": abs(predicted_alive - actual_alive),
    }


def evaluate(model_path, data_path, out_path, seed=7, steps=4, device="cpu"):
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model = build_spatial_temporal_model(
        len(checkpoint["feature_names"]), hidden=checkpoint["config"]["hidden"],
        architecture=checkpoint["config"].get("architecture", "spatial_temporal"))
    model.load_state_dict(checkpoint["state_dict"])
    apply_checkpoint_evac_scale(model, checkpoint)
    with np.load(data_path, allow_pickle=False) as raw:
        data = {key: raw[key] for key in raw.files}
    candidates = np.flatnonzero(
        (data["seed"] == seed) & data["is_intervention"] & (data["event_index"] >= 0))
    by_source = {}
    for index in candidates:
        group = int(data["group"][index])
        source = int(data["source"][index])
        current_t = float(data["current_t"][index])
        if source not in by_source or current_t < by_source[source]["current_t"]:
            by_source[source] = {"group": group, "current_t": current_t}
    results = []
    for source, item in sorted(by_source.items()):
        indices = np.flatnonzero(data["group"] == item["group"])
        source_path = str(data["source_files"][source])
        rows = load_rows(source_path)
        current_t = item["current_t"]
        current_index = int(np.argmin([abs(float(row["t"]) - current_t) for row in rows]))
        if abs(float(rows[current_index]["t"]) - current_t) > 1e-3:
            raise ValueError(f"current observation missing: {source_path}@{current_t}")
        initial = {
            "cells": rows[current_index]["cells"], "current_t": current_t,
            "history_features": data["history_features"][indices].copy(),
            "last_action_times": {},
        }
        events = rows[current_index].get("action_events", [])
        initial["last_action_times"] = {
            event["sign_id"]: float(event.get("effective_t", event["t"]))
            for event in events
            if float(event.get("effective_t", event["t"])) < current_t - 1e-6
        }
        states = rollout(
            model, initial, checkpoint["mean"].numpy(), checkpoint["std"].numpy(),
            steps=steps, events=events, horizon=0.5, device=device)
        current_cells = rows[current_index]["cells"]
        record = {"source_file": source_path, "current_t": current_t, "steps": []}
        for state in states:
            next_t = state["current_t"]
            actual_index = int(np.argmin([abs(float(row["t"]) - next_t) for row in rows]))
            actual_t = float(rows[actual_index]["t"])
            if abs(actual_t - next_t) > 0.11:
                record["steps"].append({"requested_t": next_t, "skipped": "no_real_observation_within_0.11s"})
                continue
            model_metrics = _metrics(state["cells"], rows[actual_index]["cells"], state["alive"])
            actual_alive = float((normalise_cells(rows[actual_index]["cells"])[:, -1] * 25.0
                                  * np.asarray(rows[actual_index]["cells"]["walkable"])).sum())
            current_alive = float((normalise_cells(current_cells)[:, -1]
                                   * float(current_cells["grid"]["cell"]) ** 2
                                   * np.asarray(current_cells["walkable"])).sum())
            baseline_metrics = _metrics(current_cells, rows[actual_index]["cells"], current_alive)
            record["steps"].append({"requested_t": next_t, "actual_t": actual_t,
                                    "model": model_metrics, "persistence": baseline_metrics})
        results.append(record)
    output = {"model": str(model_path), "data": str(data_path), "seed": seed,
              "horizon": 0.5, "steps": steps, "episodes": results}
    Path(out_path).write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    result = evaluate(args.model, args.data, args.out, args.seed, args.steps, args.device)
    for episode in result["episodes"]:
        print(Path(episode["source_file"]).parts[-3:], episode["current_t"])
        for step in episode["steps"]:
            if "skipped" in step:
                print(f"  requested_t={step['requested_t']}: {step['skipped']}")
                continue
            a, b = step["model"], step["persistence"]
            print(f"  t={step['actual_t']}: tv={a['destination_tv']:.4f}/{b['destination_tv']:.4f}, speed={a['speed_mae']:.4f}/{b['speed_mae']:.4f}, density={a['density_mae']:.4f}/{b['density_mae']:.4f}, alive={a['alive_mae']:.3f}/{b['alive_mae']:.3f}")


if __name__ == "__main__":
    main()
