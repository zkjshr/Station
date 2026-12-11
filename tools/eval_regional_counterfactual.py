import argparse
import hashlib
import json
from pathlib import Path
import shlex
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from station_rl.regional_field_model import (
    predict_regional_fields, rollout_regional_fields, same_state_action_pairs, subset_regional_data)
from tools.train_regional_field import load_regional_model, regional_training_scope

CODE_FILES = [
    "python/station_rl/regional_field_data.py", "python/station_rl/regional_field_eval.py",
    "python/station_rl/regional_response_data.py", "python/station_rl/test_regional_response_data.py",
    "python/station_rl/intervention_events.py", "python/station_rl/regional_field_model.py",
    "tools/train_regional_field.py", "tools/eval_regional_counterfactual.py",
    "tools/eval_second_event_source_eligible.py", "python/station_rl/test_regional_counterfactual.py",
    "python/station_rl/test_multi_action_response_data.py", "python/station_rl/test_multi_action_transfer.py",
]


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluation_provenance():
    return {
        "command": shlex.join([sys.executable, *sys.argv]),
        "code_sha256": {name: _sha256(REPO / name) for name in CODE_FILES},
    }


def _accumulator():
    return {name: 0.0 for name in [
        "count_error", "count_base", "count_pred_abs", "count_true_abs", "count_bias",
        "density_error", "density_base", "destination_error", "destination_base",
        "count_values", "density_values", "destination_values"]} | {
        "pairs": set(), "sources": set(), "true_count": [], "predicted_count": []}


def _finish(row):
    def ratio(error, base):
        return row[error] / row[base] if row[base] > 0.0 else None
    true = np.concatenate(row["true_count"]) if row["true_count"] else np.asarray([])
    pred = np.concatenate(row["predicted_count"]) if row["predicted_count"] else np.asarray([])
    correlation = float(np.corrcoef(true, pred)[0, 1]) if len(true) > 1 and np.std(true) > 0 and np.std(pred) > 0 else None
    pairs = len(row["pairs"])
    episodes = len(row["sources"])
    return {
        "pairs": pairs, "episodes": episodes,
        "support_ok": bool(pairs >= 20 and episodes >= 3),
        "count_effect_mae": row["count_error"] / max(row["count_values"], 1),
        "density_effect_mae": row["density_error"] / max(row["density_values"], 1),
        "destination_effect_mae": row["destination_error"] / max(row["destination_values"], 1),
        "count_effect_error_ratio": ratio("count_error", "count_base"),
        "density_effect_error_ratio": ratio("density_error", "density_base"),
        "destination_effect_error_ratio": ratio("destination_error", "destination_base"),
        "effect_magnitude_ratio": ratio("count_pred_abs", "count_true_abs"),
        "count_effect_bias": row["count_bias"] / max(row["count_values"], 1),
        "count_effect_correlation": correlation,
    }


def summarize_effect_records(records):
    layers = {}
    for record_index, record in enumerate(records):
        horizon = float(record["horizon"])
        masks = {
            "overall": np.ones(len(record["true_count"]), dtype=bool),
            f"h={horizon:g}": np.ones(len(record["true_count"]), dtype=bool),
        }
        for name in ["near_sign", "far_sign", "near_exit", "far_exit"]:
            if name in record:
                masks[name] = np.asarray(record[name], dtype=bool)
        for name, mask in masks.items():
            if not mask.any():
                continue
            row = layers.setdefault(name, _accumulator())
            for field in ["count", "density", "destination"]:
                true = record[f"true_{field}"][mask]
                pred = record[f"predicted_{field}"][mask]
                row[f"{field}_error"] += float(np.abs(pred - true).sum())
                row[f"{field}_base"] += float(np.abs(true).sum())
                row[f"{field}_values"] += int(true.size)
            row["count_pred_abs"] += float(np.abs(record["predicted_count"][mask]).sum())
            row["count_true_abs"] += float(np.abs(record["true_count"][mask]).sum())
            row["count_bias"] += float((record["predicted_count"][mask] - record["true_count"][mask]).sum())
            row["true_count"].append(record["true_count"][mask].reshape(-1))
            row["predicted_count"].append(record["predicted_count"][mask].reshape(-1))
            row["pairs"].add(record_index)
            row["sources"].add(int(record["source"]))
    return {name: _finish(row) for name, row in layers.items()}


def _records(data, pairs, predictions):
    records = []
    for intervention, static in pairs:
        area = data[f"group_area_{intervention}"]
        exits = int(data["group_exit_count"][intervention])
        int_future, static_future = data[f"group_future_{intervention}"], data[f"group_future_{static}"]
        int_pred, static_pred = predictions[intervention], predictions[static]
        int_count, static_count = int_future[:, -1] * area, static_future[:, -1] * area
        int_pred_count, static_pred_count = int_pred[:, -1] * area, static_pred[:, -1] * area
        nx = int(data["group_grid_nx"][intervention])
        cell = float(data["group_grid_cell"][intervention])
        indices = np.arange(len(area))
        centers = np.column_stack([
            float(data["group_grid_ox"][intervention]) + (indices % nx + 0.5) * cell,
            float(data["group_grid_oz"][intervention]) + (indices // nx + 0.5) * cell])
        sign_pos = data[f"group_signs_{intervention}"][:, :2]
        exit_pos = data[f"group_exits_{intervention}"][:, :2]
        sign_distance = np.linalg.norm(centers[:, None, :] - sign_pos[None, :, :], axis=2).min(axis=1)
        exit_distance = np.linalg.norm(centers[:, None, :] - exit_pos[None, :, :], axis=2).min(axis=1)
        int_assigned = 1.0 - data.get(f"group_future_unassigned_{intervention}", np.zeros(len(area)))[:, None]
        static_assigned = 1.0 - data.get(f"group_future_unassigned_{static}", np.zeros(len(area)))[:, None]
        records.append({
            "true_count": int_count - static_count,
            "predicted_count": int_pred_count - static_pred_count,
            "true_density": int_future[:, -1] - static_future[:, -1],
            "predicted_density": int_pred[:, -1] - static_pred[:, -1],
            "true_destination": (int_future[:, :exits] * int_count[:, None] * int_assigned
                                 - static_future[:, :exits] * static_count[:, None] * static_assigned),
            "predicted_destination": (int_pred[:, :exits] * int_pred_count[:, None]
                                      - static_pred[:, :exits] * static_pred_count[:, None]),
            "horizon": float(data["group_requested_horizon"][intervention]),
            "source": int(data["group_source"][intervention]),
            "near_sign": sign_distance <= 10.0, "far_sign": sign_distance > 10.0,
            "near_exit": exit_distance <= 10.0, "far_exit": exit_distance > 10.0,
        })
    return records


def evaluate(data, model_path, split, allow_multi_event=False, rollout_step=None):
    mask = (data["group_split"] == split) & regional_training_scope(data, allow_multi_event)
    subset = subset_regional_data(data, mask)
    pairs = same_state_action_pairs(subset)
    _, model = load_regional_model(model_path)
    if rollout_step is None:
        predictions = predict_regional_fields(model, subset)
    else:
        pair_mask = np.zeros(len(subset["group_current_t"]), dtype=bool)
        for intervention, static in pairs:
            pair_mask[intervention] = True
            pair_mask[static] = True
        predictions = rollout_regional_fields(
            model, subset, step=rollout_step, group_mask=pair_mask)
    summary = summarize_effect_records(_records(subset, pairs, predictions))
    overall = summary.get("overall", {})
    diagnostic_pass = bool(overall.get("support_ok") and all(
        overall.get(key) is not None and overall[key] < 1.0 for key in [
            "count_effect_error_ratio", "density_effect_error_ratio", "destination_effect_error_ratio"]))
    by_seed = {}
    for seed in sorted({int(subset["group_seed"][group]) for group, _ in pairs}):
        selected = [(group, static) for group, static in pairs
                    if int(subset["group_seed"][group]) == seed]
        by_seed[str(seed)] = summarize_effect_records(_records(subset, selected, predictions))
    return {
        "model_sha256": _sha256(model_path), "same_state_pairs": len(pairs),
        "prediction_mode": "direct" if rollout_step is None else "regional_rollout",
        "rollout_step": rollout_step,
        "metrics": summary, "by_seed": by_seed, "diagnostic_pass": diagnostic_pass,
        "limitations": ["contacted diagnostic data", "static/no-contact noise gate not evaluated",
                        "online/open-loop and unseen layout not evaluated"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True, help="NAME=MODEL_PATH")
    parser.add_argument("--split", choices=["train", "val", "test", "diagnostic"], required=True)
    parser.add_argument("--allow-multi-event", action="store_true")
    parser.add_argument("--rollout-step", type=float)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    split = {"train": 0, "val": 1, "test": 2, "diagnostic": -1}[args.split]
    with np.load(args.data, allow_pickle=False) as raw:
        data = {key: raw[key] for key in raw.files}
    result = {"cache": str(args.data), "cache_sha256": _sha256(args.data),
              "split": args.split, "event_scope": "all_events" if args.allow_multi_event else "static_and_single_event_only",
              "prediction_mode": "direct" if args.rollout_step is None else "regional_rollout",
              "rollout_step": args.rollout_step,
              "candidates": {}, **evaluation_provenance()}
    for value in args.model:
        name, _, path = value.partition("=")
        result["candidates"][name] = evaluate(
            data, Path(path), split, args.allow_multi_event, args.rollout_step)
        print(name, "diagnostic_pass", result["candidates"][name]["diagnostic_pass"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("REGIONAL_COUNTERFACTUAL_DONE", args.out, flush=True)


if __name__ == "__main__":
    main()
