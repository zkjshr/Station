import argparse
import hashlib
import json
from pathlib import Path
import shlex
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from station_rl.regional_field_data import validate_regional_cache, assigned_destination_state
from station_rl.regional_field_eval import evaluate_regional_predictions
from station_rl.regional_field_model import (
    RegionalFieldModel, make_regional_field_model, predict_regional_fields,
    subset_regional_data, train_regional_field_model, train_frozen_destination_response,
    train_frozen_responder_mass)

CODE_FILES = [
    "python/station_rl/regional_field_data.py", "python/station_rl/regional_field_eval.py",
    "python/station_rl/regional_response_data.py", "python/station_rl/test_regional_response_data.py",
    "python/station_rl/regional_field_model.py", "python/station_rl/test_regional_field.py",
    "python/station_rl/test_regional_field_model.py", "tools/train_regional_field.py",
    "tools/eval_regional_counterfactual.py", "python/station_rl/test_regional_counterfactual.py",
]
GATE_LAYERS = ["overall", "post", "h=0.5", "h=1", "h=2",
               "post|h=0.5", "post|h=1", "post|h=2"]


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_regional_model(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = make_regional_field_model(saved["config"])
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return saved, model


def _compare(model, persistence):
    layers = {}
    for layer, values in model.items():
        if layer not in persistence:
            continue
        reference = persistence[layer]
        layers[layer] = {}
        for metric in ["count_mae", "density_mae", "velocity_mae"]:
            denominator = reference[metric]
            layers[layer][metric.replace("_mae", "_ratio")] = (
                values[metric] / denominator
                if denominator is not None and denominator > 0.0 and values[metric] is not None else None)
        layers[layer]["same_cells"] = values["cells"] == reference["cells"]
        layers[layer]["same_velocity_values"] = values["velocity_values"] == reference["velocity_values"]
    gates = {}
    for layer in GATE_LAYERS:
        if layer not in layers:
            gates[layer] = {"evaluated": False, "pass": False}
            continue
        comparison = layers[layer]
        support = bool(model[layer]["support_ok"] and comparison["same_cells"]
                       and comparison["same_velocity_values"])
        ratios = [comparison[f"{metric}_ratio"] for metric in ["count", "density", "velocity"]]
        gates[layer] = {
            "evaluated": True, "support_ok": support,
            "count_ratio": comparison["count_ratio"],
            "density_ratio": comparison["density_ratio"],
            "velocity_ratio": comparison["velocity_ratio"],
            "pass": bool(support and all(value is not None and value <= 1.05 for value in ratios)),
        }
    return layers, gates, all(row["pass"] for row in gates.values())


def _evaluate(model, data, device):
    predictions = predict_regional_fields(model, data, device=device)
    model_metrics = evaluate_regional_predictions(data, predictions.__getitem__)
    persistence = evaluate_regional_predictions(
        data, lambda group: assigned_destination_state(
            data[f"group_current_{group}"], data.get(f"group_current_unassigned_{group}")))
    comparisons, gates, passed = _compare(model_metrics, persistence)
    finite = all(np.all(np.isfinite(state)) and np.all(state[:, -1] >= 0.0)
                 for state in predictions.values())
    return {
        "model": model_metrics, "persistence": persistence,
        "comparisons": comparisons, "gates": gates, "pass": bool(passed and finite),
        "finite_nonnegative_state": finite,
    }


def regional_training_scope(data, allow_multi_event=False):
    if allow_multi_event:
        return np.ones(len(data["group_event_count"]), dtype=bool)
    return np.asarray(data["group_event_count"] <= 1, dtype=bool)


def ensure_new_output(out):
    existing = [name for name in ["model.pt", "metrics.json", "history.json", "config.json"]
                if (out / name).is_file()]
    if existing:
        raise FileExistsError(f"refusing to overwrite existing regional artifacts: {existing}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-groups", type=int, default=16)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--evacuation-link", choices=["sigmoid", "cdf"], default="sigmoid")
    parser.add_argument("--density-time-gate", action="store_true")
    parser.add_argument("--action-effect-weight", type=float, default=0.0)
    parser.add_argument("--destination-effect-weight", type=float, default=0.0)
    parser.add_argument("--transport", action="store_true")
    parser.add_argument("--local-action", action="store_true")
    parser.add_argument("--local-destination-response", action="store_true")
    parser.add_argument("--allow-multi-event", action="store_true")
    parser.add_argument("--initialize-from", type=Path)
    parser.add_argument("--frozen-destination-base", type=Path)
    parser.add_argument("--local-responder-mass", action="store_true")
    parser.add_argument("--deterministic-eligible-responder", action="store_true")
    parser.add_argument("--short-conservative-fallback", action="store_true")
    parser.add_argument("--explicit-unassigned", action="store_true")
    parser.add_argument("--response-before-transport", action="store_true")
    parser.add_argument("--destination-cohort-transport", action="store_true")
    parser.add_argument("--receiver-capacity", action="store_true")
    parser.add_argument("--receiver-density", type=float, default=1.76)
    parser.add_argument("--route-conditioned-flux", action="store_true")
    parser.add_argument("--learn-route-flux", action="store_true")
    parser.add_argument("--nav-route-prior", action="store_true")
    parser.add_argument("--route-sharpness", type=float, default=2.0)
    parser.add_argument("--exit-sink", action="store_true")
    parser.add_argument("--exit-specific-flow", type=float, default=1.3)
    parser.add_argument("--exit-zone-depth", type=float, default=2.0)
    parser.add_argument("--action-invariant-alive", action="store_true")
    parser.add_argument("--rollout-weight", type=float, default=0.0)
    parser.add_argument("--rollout-horizons", nargs="+", type=float, default=[2.0, 4.0])
    parser.add_argument("--rollout-step", type=float, default=1.0)
    parser.add_argument("--eligible-conditioned-responder", action="store_true")
    parser.add_argument("--frozen-responder-base", type=Path)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    if args.frozen_responder_base and args.frozen_destination_base:
        raise ValueError("frozen responder and destination bases are mutually exclusive")
    if args.local_responder_mass and args.eligible_conditioned_responder:
        raise ValueError("responder mass and eligible-conditioned responder are mutually exclusive")
    if args.response_before_transport and not args.explicit_unassigned:
        raise ValueError("response_before_transport requires explicit_unassigned")
    if (args.destination_cohort_transport or args.receiver_capacity or args.route_conditioned_flux) and not args.explicit_unassigned:
        raise ValueError("cohort transport requires explicit_unassigned")
    if args.route_conditioned_flux and not args.destination_cohort_transport:
        raise ValueError("route_conditioned_flux requires destination_cohort_transport")
    if args.receiver_capacity and not args.destination_cohort_transport:
        raise ValueError("receiver_capacity requires destination_cohort_transport")
    if args.exit_sink and not args.destination_cohort_transport:
        raise ValueError("exit_sink requires destination_cohort_transport")
    if args.rollout_weight > 0.0 and not args.response_before_transport:
        raise ValueError("recursive rollout training requires response_before_transport")
    if ((args.local_responder_mass or args.eligible_conditioned_responder)
            and not args.frozen_responder_base and not args.eval_only):
        raise ValueError("local_responder_mass requires frozen_responder_base")
    with np.load(args.data, allow_pickle=False) as raw:
        data = {key: raw[key] for key in raw.files}
    validate_regional_cache(data)
    metadata = json.loads(args.data.with_suffix(".meta.json").read_text())
    ensure_new_output(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.eval_only:
        if args.model is None:
            raise ValueError("--eval-only requires --model")
        saved, model = load_regional_model(args.model)
        model_path = args.model
        config = dict(saved["config"], event_scope="static_and_single_event_only", history_input=False)
        history = []
        epoch, best_val = saved["epoch"], saved["best_val_loss"]
    else:
        if not (data["group_split"] >= 0).all():
            raise ValueError("training requires explicit train/val/test group roles")
        scope = regional_training_scope(data, args.allow_multi_event)
        train = subset_regional_data(data, (data["group_split"] == 0) & scope)
        val = subset_regional_data(data, (data["group_split"] == 1) & scope)
        config = {
            "epochs": args.epochs, "batch_groups": args.batch_groups,
            "hidden": args.hidden, "learning_rate": args.learning_rate,
            "seed": args.seed, "device": args.device,
            "feature_mode": "regional_field_v1", "history_input": False,
            "evacuation_link": args.evacuation_link,
            "density_time_gate": args.density_time_gate,
            "action_effect_weight": args.action_effect_weight,
            "destination_effect_weight": args.destination_effect_weight,
            "transport": args.transport,
            "local_action": args.local_action,
            "local_destination_response": args.local_destination_response,
            "local_responder_mass": args.local_responder_mass,
            "deterministic_eligible_responder": args.deterministic_eligible_responder,
            "short_conservative_fallback": args.short_conservative_fallback,
            "explicit_unassigned": args.explicit_unassigned,
            "response_before_transport": args.response_before_transport,
            "destination_cohort_transport": args.destination_cohort_transport,
            "receiver_capacity": args.receiver_capacity,
            "receiver_density": args.receiver_density,
            "route_conditioned_flux": args.route_conditioned_flux,
            "learn_route_flux": args.learn_route_flux,
            "nav_route_prior": args.nav_route_prior,
            "route_sharpness": args.route_sharpness,
            "exit_sink": args.exit_sink,
            "exit_specific_flow": args.exit_specific_flow,
            "exit_zone_depth": args.exit_zone_depth,
            "action_invariant_alive": args.action_invariant_alive,
            "rollout_weight": args.rollout_weight,
            "rollout_horizons": args.rollout_horizons,
            "rollout_step": args.rollout_step,
            "eligible_conditioned_responder": args.eligible_conditioned_responder,
            "event_scope": "all_events" if args.allow_multi_event else "static_and_single_event_only",
            "initialize_from": str(args.initialize_from) if args.initialize_from else None,
        }
        initial_model = None
        if args.initialize_from:
            base_saved = torch.load(args.initialize_from, map_location="cpu", weights_only=True)
            initial_model = make_regional_field_model(config)
            initial_model.load_state_dict(base_saved["state_dict"], strict=True)
        if args.frozen_responder_base:
            if not (args.transport and args.local_action
                    and (args.local_responder_mass or args.eligible_conditioned_responder)):
                raise ValueError("frozen responder training requires transport, local action and responder flags")
            if args.action_effect_weight or args.destination_effect_weight:
                raise ValueError("frozen responder training uses only responder_mass_loss")
            base_saved = torch.load(args.frozen_responder_base, map_location="cpu", weights_only=True)
            if not (base_saved["config"].get("transport") and base_saved["config"].get("local_action")):
                raise ValueError("frozen responder base must be a P1-L transport model")
            checkpoint = train_frozen_responder_mass(base_saved, train, val, config)
            config.update({
                "frozen_responder_base": True,
                "base_model": str(args.frozen_responder_base),
                "base_model_sha256": _sha256(args.frozen_responder_base),
            })
        elif args.frozen_destination_base:
            if not (args.transport and args.local_action and args.local_destination_response):
                raise ValueError("frozen destination training requires transport, local action and response flags")
            if args.action_effect_weight:
                raise ValueError("frozen destination training requires action_effect_weight=0")
            base_saved = torch.load(args.frozen_destination_base, map_location="cpu", weights_only=True)
            if not (base_saved["config"].get("transport") and base_saved["config"].get("local_action")):
                raise ValueError("frozen destination base must be a P1-L transport model")
            checkpoint = train_frozen_destination_response(base_saved, train, val, config)
            config.update({
                "frozen_destination_base": True,
                "base_model": str(args.frozen_destination_base),
                "base_model_sha256": _sha256(args.frozen_destination_base),
            })
        else:
            config["frozen_destination_base"] = False
            checkpoint = train_regional_field_model(train, val, config, initial_model=initial_model)
        model = checkpoint["model"]
        history = checkpoint["history"]
        epoch, best_val = checkpoint["epoch"], checkpoint["best_val_loss"]
        saved = {
            "state_dict": checkpoint["state_dict"], "config": config,
            "epoch": epoch, "best_val_loss": best_val,
            "cache_sha256": _sha256(args.data),
        }
        model_path = args.out / "model.pt"
        torch.save(saved, model_path)
        saved, reloaded = load_regional_model(model_path)
        probe_mask = np.zeros(len(val["group_current_t"]), dtype=bool)
        probe_mask[:min(16, len(probe_mask))] = True
        original = predict_regional_fields(model, val, device="cpu", group_mask=probe_mask)
        restored = predict_regional_fields(reloaded, val, device="cpu", group_mask=probe_mask)
        if original.keys() != restored.keys() or any(
                not np.array_equal(original[key], restored[key]) for key in original):
            raise RuntimeError("reloaded regional field model differs")
        model = reloaded
    results = {
        "dataset": {"cache": str(args.data), "cache_sha256": _sha256(args.data), "metadata": metadata},
        "model": {"path": str(model_path), "sha256": _sha256(model_path)},
        "config": config, "evaluation_device": args.device,
        "checkpoint": {"epoch": int(epoch), "best_val_loss": float(best_val)},
        "command": shlex.join([sys.executable, *sys.argv]),
        "code_sha256": {name: _sha256(REPO / name) for name in CODE_FILES},
        "splits": {},
    }
    for split, name in [(0, "train"), (1, "val"), (2, "test"), (-1, "diagnostic")]:
        mask = (data["group_split"] == split) & regional_training_scope(data, args.allow_multi_event)
        if mask.any():
            results["splits"][name] = _evaluate(
                model, subset_regional_data(data, mask), args.device)
    (args.out / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    (args.out / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for name, result in results["splits"].items():
        print(name, "regional_gate", result["pass"], flush=True)
    print("REGIONAL_FIELD_EVAL_ONLY_DONE" if args.eval_only else "REGIONAL_FIELD_TRAINING_DONE", flush=True)


if __name__ == "__main__":
    main()
