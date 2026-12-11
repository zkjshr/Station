import argparse
import json
import pickle
from pathlib import Path
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from station_rl.conservative_field_model import ConservativeFieldMLP
from station_rl.field_response_eval import evaluate_predictions, mechanism_verdict, persistence_predictions
from station_rl.field_response_model import _batch_indices
from station_rl.spatial_temporal_model import build_spatial_temporal_model, train_spatial_temporal_model
from station_rl.evac_calibration import apply_checkpoint_evac_scale
from tools.train_conservative_field import _specific_metrics, _subset
from tools.train_conservative_field import _predict as predict_reference
from tools.train_field_response import _assert_finite, _clean, _plot


def _predict(model, data, mean, std, batch_groups, device):
    device = torch.device(device)
    model = model.to(device)
    n = len(data["X"])
    result = {
        "destination": np.empty((n, 4), dtype=np.float32),
        "speed": np.empty(n, dtype=np.float32), "vx": np.empty(n, dtype=np.float32),
        "vz": np.empty(n, dtype=np.float32), "density": np.empty(n, dtype=np.float32),
        "alive": [], "predicted_evac": [], "groups": [],
    }
    model.eval()
    with torch.no_grad():
        for indices in _batch_indices(data["group"], batch_groups):
            x = torch.from_numpy((data["X"][indices] - mean) / std).float().to(device)
            current = torch.from_numpy(data["current"][indices]).float().to(device)
            neighbor = torch.from_numpy(data["neighbor_features"][indices]).float().to(device)
            history = torch.from_numpy(data["history_features"][indices]).float().to(device)
            exits = torch.from_numpy(data["exit_features"][indices]).float().to(device)
            area = torch.from_numpy(data["walkable_area"][indices]).float().to(device)
            group = torch.from_numpy(data["group"][indices]).long().to(device)
            output = model(x, current, neighbor, history, exits, area, group,
                           torch.from_numpy(data["exit_offsets"][indices]).float().to(device)
                           if "exit_offsets" in data else None,
                           torch.from_numpy(data["grid_neighbors"][indices]).long().to(device)
                           if "grid_neighbors" in data else None,
                           torch.from_numpy(data["grid_connect"][indices]).float().to(device)
                           if "grid_connect" in data else None,
                           torch.from_numpy(data["grid_cell"][indices]).float().to(device)
                           if "grid_cell" in data else None,
                           torch.from_numpy(data["horizon"][indices]).float().to(device))
            result["destination"][indices] = torch.softmax(output["destination_logits"], dim=1).cpu().numpy()
            for key in ("speed", "vx", "vz", "density"):
                result[key][indices] = output[key].cpu().numpy()
            result["alive"].append(output["alive"].cpu().numpy())
            result["predicted_evac"].append(output["predicted_evac"].cpu().numpy())
            result["groups"].append(np.unique(data["group"][indices]))
    result["alive"] = np.concatenate(result["alive"])
    result["predicted_evac"] = np.concatenate(result["predicted_evac"])
    result["groups"] = np.concatenate(result["groups"])
    return result


def _horizon_subset(data, max_horizon):
    if max_horizon is None:
        return data
    mask = data["requested_horizon"] <= float(max_horizon)
    result = {key: value[mask] for key, value in data.items()
              if isinstance(value, np.ndarray) and value.ndim > 0 and len(value) == len(mask)}
    for key in ("feature_names", "family_names", "arm_names", "source_files"):
        result[key] = data[key]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference-model", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--architecture", choices=("spatial_temporal", "exit_conditioned", "flux_conditioned", "local_absorption"), default="spatial_temporal")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-groups", type=int, default=8)
    parser.add_argument("--max-horizon", type=float)
    parser.add_argument("--rollout-steps", type=Path)
    parser.add_argument("--rollout-weight", type=float, default=0.0)
    parser.add_argument("--evac-weight", type=float, default=1.0)
    parser.add_argument("--alive-weight", type=float, default=0.1)
    parser.add_argument("--density-weight", type=float, default=1.0)
    parser.add_argument("--density-change-weight", type=float, default=0.0)
    parser.add_argument("--selection-exit-weight", type=float, default=0.0)
    parser.add_argument("--hard-gate-selection", action="store_true")
    parser.add_argument("--save-epochs", action="store_true")
    parser.add_argument("--decoupled-evac", action="store_true")
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    if not args.cache_only:
        raise ValueError("use --cache-only")
    data_path, out = args.data.resolve(), args.out.resolve()
    meta = json.loads(data_path.with_suffix(".meta.json").read_text())
    rollout_schema = meta.get("rollout_feature_schema")
    if rollout_schema is not None and rollout_schema != 2:
        raise ValueError("rollout feature schema2 required")
    if rollout_schema is None and meta.get("spatial_temporal_schema") != 1:
        raise ValueError("spatial temporal schema1 required")
    feature_mode = "rollout" if rollout_schema == 2 else "observed"
    with np.load(data_path, allow_pickle=False) as raw:
        samples = {key: raw[key] for key in raw.files}
    train, val, test = (_horizon_subset(_subset(samples, split), args.max_horizon)
                        for split in ("train", "val", "test"))
    if args.architecture in ("exit_conditioned", "flux_conditioned", "local_absorption") and "exit_offsets" not in samples:
        raise ValueError("exit-conditioned training requires aligned exit_offsets")
    if args.architecture == "flux_conditioned" and any(
            key not in samples for key in ("grid_neighbors", "grid_connect", "grid_cell")):
        raise ValueError("flux_conditioned training requires aligned grid topology")
    out.mkdir(parents=True, exist_ok=True)
    config = {"epochs": args.epochs, "batch_groups": args.batch_groups, "hidden": 96,
              "learning_rate": .001, "seed": args.seed, "device": args.device,
              "architecture": args.architecture,
              "responded_weight": 4.0, "evac_weight": args.evac_weight, "alive_weight": args.alive_weight,
              "selection_exit_weight": args.selection_exit_weight, "density_weight": args.density_weight,
              "density_change_weight": args.density_change_weight,
              "hard_gate_selection": args.hard_gate_selection, "save_epoch_states": args.save_epochs,
              "decoupled_evac": args.decoupled_evac,
              "max_horizon": args.max_horizon, "feature_mode": feature_mode,
              "rollout_weight": args.rollout_weight,
              "rollout_steps_path": str(args.rollout_steps) if args.rollout_steps else ""}
    rollout_steps = None
    if args.rollout_steps:
        with args.rollout_steps.open("rb") as handle:
            rollout_steps = pickle.load(handle)
    checkpoint = train_spatial_temporal_model(train, val, config, rollout_steps=rollout_steps)
    model = checkpoint["model"]
    model_path = out / "model.pt"
    payload = {"state_dict": checkpoint["state_dict"], "mean": torch.from_numpy(checkpoint["mean"]),
               "std": torch.from_numpy(checkpoint["std"]),
               "feature_names": [str(value) for value in samples["feature_names"]],
               "config": config, "epoch": checkpoint["epoch"], "best_val_loss": checkpoint["best_val_loss"],
               "best_selection_score": checkpoint["best_selection_score"],
               "selection_metrics": checkpoint["selection_metrics"],
               "hard_gate_pass": checkpoint["hard_gate_pass"],
               "sample_sha256": meta["source_fingerprint"]["sha256"], "spatial_temporal_schema": 1,
               "rollout_feature_schema": rollout_schema, "feature_mode": feature_mode}
    torch.save(payload, model_path)
    if args.save_epochs:
        epoch_dir = out / "epochs"
        epoch_dir.mkdir(exist_ok=True)
        for epoch, state in checkpoint["epoch_states"].items():
            epoch_payload = dict(payload, state_dict=state, epoch=epoch,
                                 selection_metrics=checkpoint["history"][epoch]["selection_metrics"],
                                 hard_gate_pass=checkpoint["history"][epoch]["hard_gate"]["pass"]
                                 if checkpoint["history"][epoch]["hard_gate"] else None)
            torch.save(epoch_payload, epoch_dir / f"epoch_{epoch:02d}.pt")
    (out / "history.json").write_text(json.dumps(checkpoint["history"], indent=2) + "\n")
    saved = torch.load(model_path, map_location="cpu", weights_only=True)
    reloaded = build_spatial_temporal_model(
        len(saved["feature_names"]), hidden=saved["config"]["hidden"],
        architecture=saved["config"].get("architecture", "spatial_temporal"))
    reloaded.load_state_dict(saved["state_dict"])
    apply_checkpoint_evac_scale(reloaded, saved)
    reference_saved = torch.load(args.reference_model.resolve(), map_location="cpu", weights_only=True)
    reference_model = ConservativeFieldMLP(len(reference_saved["feature_names"]), hidden=reference_saved["config"]["hidden"])
    reference_model.load_state_dict(reference_saved["state_dict"])
    short_horizons = (0.5, 1.0) if args.max_horizon else (0.5, 1.0, 2.0)
    results = {"dataset": {"sample_sha256": meta["source_fingerprint"]["sha256"],
                            "spatial_temporal_schema": 1, "rollout_feature_schema": rollout_schema,
                            "rows": len(samples["X"]), "feature_mode": feature_mode},
               "config": config, "checkpoint": {"epoch": checkpoint["epoch"],
                                                 "best_val_loss": checkpoint["best_val_loss"],
                                                 "best_selection_score": checkpoint["best_selection_score"],
                                                 "selection_metrics": checkpoint["selection_metrics"],
                                                 "hard_gate_pass": checkpoint["hard_gate_pass"],
                                                 "selection_baseline": checkpoint["selection_baseline"]}}
    for split, data in (("val", val), ("test", test)):
        prediction = _predict(model, data, checkpoint["mean"], checkpoint["std"], args.batch_groups, args.device)
        cpu_prediction = _predict(model, data, checkpoint["mean"], checkpoint["std"], args.batch_groups, "cpu")
        cpu_reload = _predict(reloaded, data, saved["mean"].numpy(), saved["std"].numpy(), args.batch_groups, "cpu")
        for key in ("destination", "speed", "vx", "vz", "density", "alive", "predicted_evac"):
            if not np.array_equal(cpu_prediction[key], cpu_reload[key]):
                raise RuntimeError(f"CPU reload mismatch: {key}")
        absolute = evaluate_predictions(data, prediction)
        baseline = evaluate_predictions(data, persistence_predictions(data))
        reference_prediction = predict_reference(
            reference_model, data, reference_saved["mean"].numpy(), reference_saved["std"].numpy(),
            args.batch_groups, args.device)
        reference_absolute = evaluate_predictions(data, reference_prediction)
        specific = _specific_metrics(data, prediction)
        short_ok = all(
            absolute[f"h={h:g}"]["density_mae"] <= 1.05 * baseline[f"h={h:g}"]["density_mae"]
            and absolute[f"h={h:g}"]["density_mae"] <= 1.05 * reference_absolute[f"h={h:g}"]["density_mae"]
            for h in short_horizons)
        alive_ok = (
            absolute["overall"]["conservation_mae"] < baseline["overall"]["conservation_mae"]
            and absolute["overall"]["conservation_mae"] <= 1.05 * reference_absolute["overall"]["conservation_mae"])
        results[split] = {
            "model": absolute, "persistence": baseline, "reference_model": reference_absolute,
            "specific": specific, "absolute_verdict": mechanism_verdict(absolute, baseline),
            "verdict": {"pass": bool(short_ok and alive_ok), "short_density_ok": short_ok,
                        "alive_ok": alive_ok, "person_causal_claim": False},
            "reload_recompute_exact": True, "reload_recompute_device": "cpu",
        }
    _assert_finite(results)
    (out / "metrics.json").write_text(json.dumps(_clean(results), ensure_ascii=False, indent=2) + "\n")
    if not args.no_plot:
        _plot(checkpoint["history"], results, out / "training.png")
    lines = [f"图结构+短历史守恒场（seed={args.seed}, device={args.device}）",
             "reference=ConservativeFieldMLP；persistence=当前场保持。",
             "短时门同时要求不超过reference和persistence的1.05倍。",
             f"checkpoint={results['checkpoint']}"]
    for split in ("val", "test"):
        result = results[split]
        lines.append(f"{split}: verdict={result['verdict']}, specific={result['specific']}")
        for h in short_horizons:
            key = f"h={h:g}"
            lines.append(f"  {key}: density model={result['model'][key]['density_mae']:.4f}, reference={result['reference_model'][key]['density_mae']:.4f}, persistence={result['persistence'][key]['density_mae']:.4f}")
        for name in ("model", "persistence", "reference_model"):
            row = result[name]["overall"]
            lines.append(f"  {name}: density={row['density_mae']:.4f}, conservation={row['conservation_mae']:.4f}, speed={row['speed_mae']:.4f}")
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print("\n".join(lines), flush=True)
    print("SPATIAL_TEMPORAL_TRAINING_DONE", flush=True)


if __name__ == "__main__":
    main()
