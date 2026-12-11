import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from station_rl.regional_field_model import predict_regional_fields
from tools.train_regional_field import load_regional_model
from tools.eval_regional_counterfactual import (
    _records, summarize_effect_records, evaluation_provenance)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _pair_key(data, group):
    source = int(data["group_source"][group])
    scenario = PurePosixPath(str(data["source_files"][source])).parents[2].name
    return (
        scenario, int(data["group_seed"][group]), int(data["group_family"][group]),
        round(float(data["group_current_t"][group]), 6),
        round(float(data["group_requested_horizon"][group]), 6),
        int(data["group_layout_id"][group]), int(data["group_spawn_id"][group]),
        int(data["group_replica"][group]),
    )


def second_event_pairs(data, current_t=36.0):
    baseline = {}
    groups = len(data["group_current_t"])
    for group in range(groups):
        if not np.isclose(data["group_current_t"][group], current_t):
            continue
        arm = str(data["arm_names"][int(data["group_arm"][group])])
        if arm != "first_only":
            continue
        key = _pair_key(data, group)
        if key in baseline:
            raise ValueError(f"duplicate first_only group: {key}")
        baseline[key] = group
    pairs = []
    for group in range(groups):
        if not np.isclose(data["group_current_t"][group], current_t):
            continue
        arm = str(data["arm_names"][int(data["group_arm"][group])])
        if arm != "intervention":
            continue
        key = _pair_key(data, group)
        if key not in baseline:
            continue
        control = baseline[key]
        if not np.array_equal(data[f"group_current_{group}"], data[f"group_current_{control}"]):
            raise ValueError(f"second-event current states differ: {group}, {control}")
        pairs.append((group, control))
    if not pairs:
        raise ValueError("no same-state second-event pairs")
    return pairs


def _label_audit(data, pairs):
    short = [group for group, _ in pairs
             if np.isclose(data["group_requested_horizon"][group], 0.5)]
    fields = {
        "short_eligible": "group_action_eligible_set_",
        "short_early": "group_responder_early_",
        "short_source": "group_action_eligible_source_",
        "short_unassigned": "group_action_eligible_unassigned_",
    }
    return {name: sum(float(data[f"{prefix}{group}"].sum()) for group in short)
            for name, prefix in fields.items()}


def evaluate(data, model_path, current_t=36.0):
    pairs = second_event_pairs(data, current_t)
    mask = np.zeros(len(data["group_current_t"]), dtype=bool)
    for intervention, control in pairs:
        mask[intervention] = True
        mask[control] = True
    _, model = load_regional_model(model_path)
    predictions = predict_regional_fields(model, data, group_mask=mask)
    metrics = summarize_effect_records(_records(data, pairs, predictions))
    overall = metrics["overall"]
    ratio_gate = all(overall.get(key) is not None and overall[key] < 1.0 for key in [
        "count_effect_error_ratio", "density_effect_error_ratio", "destination_effect_error_ratio"])
    seeds = sorted({int(data["group_seed"][group]) for group, _ in pairs})
    scenarios = sorted({_pair_key(data, group)[0] for group, _ in pairs})
    by_seed = {}
    by_scenario = {}
    for seed in seeds:
        selected = [(group, control) for group, control in pairs
                    if int(data["group_seed"][group]) == seed]
        by_seed[str(seed)] = summarize_effect_records(_records(data, selected, predictions))["overall"]
    for scenario in scenarios:
        selected = [(group, control) for group, control in pairs
                    if _pair_key(data, group)[0] == scenario]
        by_scenario[scenario] = summarize_effect_records(_records(data, selected, predictions))["overall"]
    return {
        "model": str(model_path), "model_sha256": _sha256(model_path),
        "metrics": metrics, "by_seed": by_seed, "by_scenario": by_scenario,
        "ratio_gate_pass": ratio_gate,
        "diagnostic_pass": bool(ratio_gate and overall["support_ok"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True, help="NAME=MODEL_PATH")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--current-t", type=float, default=36.0)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with np.load(args.data, allow_pickle=False) as raw:
        data = {key: raw[key] for key in raw.files}
    pairs = second_event_pairs(data, args.current_t)
    episodes = len({int(data["group_source"][group]) for group, _ in pairs})
    result = {
        "cache": str(args.data), "cache_sha256": _sha256(args.data),
        "current_t": args.current_t,
        "pairing": {
            "baseline_arm": "first_only", "pairs": len(pairs),
            "same_state_gate": True, "support_ok": len(pairs) >= 20 and episodes >= 3,
            "support_note": f"{len(pairs)} pairs and {episodes} episodes; >=20 pairs and >=3 episodes required",
            "key": ["source_scenario", "seed", "family", "current_t", "requested_horizon",
                    "layout_id", "spawn_id", "replica"],
        },
        "label_audit": _label_audit(data, pairs), "candidates": {},
        "limits": [
            "zero-training source-response ablation on frozen backbones",
            "offline same-state second-event evaluation, not online rollout",
            "support and per-seed results must be reported separately",
        ],
        **evaluation_provenance(),
    }
    for value in args.model:
        name, separator, path = value.partition("=")
        if not separator or not name or not path:
            raise ValueError("--model requires NAME=MODEL_PATH")
        result["candidates"][name] = evaluate(data, Path(path), args.current_t)
        print(name, json.dumps(result["candidates"][name]["metrics"]["overall"]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("SECOND_EVENT_EVALUATION_DONE", args.out, flush=True)


if __name__ == "__main__":
    main()
