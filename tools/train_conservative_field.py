import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from station_rl.conservative_field_model import ConservativeFieldMLP, train_conservative_model
from station_rl.field_response_eval import evaluate_predictions, mechanism_verdict, persistence_predictions
from station_rl.field_response_model import FieldResponseMLP, _batch_indices
from station_rl.intent_response_data import seed_split
from tools.train_field_response import _assert_finite, _clean, _plot


def _subset(data, split):
    mask = np.asarray([seed_split(int(seed)) == split for seed in data["seed"]])
    result = {key: value[mask] for key, value in data.items()
              if isinstance(value, np.ndarray) and value.ndim > 0 and len(value) == len(mask)}
    for key in ("feature_names", "family_names", "arm_names", "source_files"):
        result[key] = data[key]
    return result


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
            exit_features = torch.from_numpy(data["exit_features"][indices]).float().to(device)
            area = torch.from_numpy(data["walkable_area"][indices]).float().to(device)
            group = torch.from_numpy(data["group"][indices]).long().to(device)
            output = model(x, current, exit_features, area, group)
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


def _specific_metrics(data, prediction):
    actual_alive, actual_evac = [], []
    for group in prediction["groups"]:
        indices = np.flatnonzero(data["group"] == group)
        actual_alive.append(float(data["future_alive"][indices].mean()))
        actual_evac.append(data["evac_target"][indices].mean(axis=0) * 500.0)
    actual_alive = np.asarray(actual_alive)
    actual_evac = np.asarray(actual_evac)
    evac_error = np.abs(prediction["predicted_evac"] * 500.0 - actual_evac)
    return {
        "alive_mae": float(np.abs(prediction["alive"] - actual_alive).mean()),
        "evac_mae": float(evac_error.mean()),
        "evac_mae_by_exit": evac_error.mean(axis=0).tolist(),
        "group_count": len(actual_alive),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference-model", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-groups", type=int, default=8)
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()
    if not args.cache_only:
        raise ValueError("use --cache-only with merged conservation samples")
    data_path, out = args.data.resolve(), args.out.resolve()
    meta = json.loads(data_path.with_suffix(".meta.json").read_text())
    if meta.get("conservation_schema") != 1:
        raise ValueError("conservation schema1 required")
    with np.load(data_path, allow_pickle=False) as raw:
        samples = {key: raw[key] for key in raw.files}
    train, val, test = (_subset(samples, split) for split in ("train", "val", "test"))
    out.mkdir(parents=True, exist_ok=True)
    config = {"epochs": args.epochs, "batch_groups": args.batch_groups, "hidden": 96,
              "learning_rate": .001, "seed": args.seed, "device": args.device,
              "responded_weight": 4.0, "evac_weight": 1.0, "alive_weight": 0.1}
    if args.eval_only:
        previous = torch.load(out / "model.pt", map_location="cpu", weights_only=True)
        previous_model = ConservativeFieldMLP(len(previous["feature_names"]), hidden=previous["config"]["hidden"])
        previous_model.load_state_dict(previous["state_dict"])
        checkpoint = {
            "model": previous_model, "state_dict": previous["state_dict"],
            "mean": previous["mean"].numpy(), "std": previous["std"].numpy(),
            "epoch": previous["epoch"], "best_val_loss": previous["best_val_loss"],
            "history": json.loads((out / "history.json").read_text()),
        }
    else:
        checkpoint = train_conservative_model(train, val, config)
    model = checkpoint["model"]
    model_path = out / "model.pt"
    torch.save({"state_dict": checkpoint["state_dict"], "mean": torch.from_numpy(checkpoint["mean"]),
                "std": torch.from_numpy(checkpoint["std"]),
                "feature_names": [str(value) for value in samples["feature_names"]],
                "config": config, "epoch": checkpoint["epoch"], "best_val_loss": checkpoint["best_val_loss"],
                "sample_sha256": meta["source_fingerprint"]["sha256"], "conservation_schema": 1}, model_path)
    (out / "history.json").write_text(json.dumps(checkpoint["history"], indent=2) + "\n")
    saved = torch.load(model_path, map_location="cpu", weights_only=True)
    reloaded = ConservativeFieldMLP(len(saved["feature_names"]), hidden=saved["config"]["hidden"])
    reloaded.load_state_dict(saved["state_dict"])
    reference_saved = torch.load(args.reference_model.resolve(), map_location="cpu", weights_only=True)
    reference_model = FieldResponseMLP(len(reference_saved["feature_names"]), hidden=reference_saved["config"]["hidden"])
    reference_model.load_state_dict(reference_saved["state_dict"])
    results = {"dataset": {"sample_sha256": meta["source_fingerprint"]["sha256"],
                            "conservation_schema": 1, "rows": len(samples["X"])},
               "config": config, "checkpoint": {"epoch": checkpoint["epoch"],
                                                 "best_val_loss": checkpoint["best_val_loss"]}}
    for split, data in (("val", val), ("test", test)):
        prediction = _predict(model, data, checkpoint["mean"], checkpoint["std"], args.batch_groups, args.device)
        verification_prediction = _predict(
            model, data, checkpoint["mean"], checkpoint["std"], args.batch_groups, "cpu")
        verification_reload = _predict(
            reloaded, data, saved["mean"].numpy(), saved["std"].numpy(), args.batch_groups, "cpu")
        mismatches = {
            key: {
                "max_abs": float(np.max(np.abs(verification_prediction[key] - verification_reload[key]))),
                "different_values": int(np.count_nonzero(verification_prediction[key] != verification_reload[key])),
                "nan_values": int(np.isnan(verification_prediction[key]).sum() + np.isnan(verification_reload[key]).sum()),
            }
            for key in ("destination", "speed", "vx", "vz", "density", "alive", "predicted_evac")
            if not np.array_equal(verification_prediction[key], verification_reload[key])
        }
        if mismatches:
            raise RuntimeError(f"reloaded conservative model differs: {mismatches}")
        absolute = evaluate_predictions(data, prediction)
        baseline = evaluate_predictions(data, persistence_predictions(data))
        from tools.train_field_response import _predict as predict_reference
        reference_prediction = predict_reference(reference_model, data, reference_saved["mean"].numpy(), reference_saved["std"].numpy(), batch_groups=args.batch_groups, device=args.device)
        reference_absolute = evaluate_predictions(data, reference_prediction)
        specific = _specific_metrics(data, prediction)
        conservation_ok = (
            absolute["overall"]["conservation_mae"] < baseline["overall"]["conservation_mae"]
            and absolute["overall"]["conservation_mae"] <= 1.05 * reference_absolute["overall"]["conservation_mae"])
        density_ok = absolute["overall"]["density_mae"] <= 1.05 * reference_absolute["overall"]["density_mae"]
        short_ok = all(
            absolute[f"h={h:g}"]["density_mae"] <= 1.05 * baseline[f"h={h:g}"]["density_mae"]
            for h in (0.5, 1.0, 2.0))
        results[split] = {
            "model": absolute, "persistence": baseline, "reference_model": reference_absolute,
            "specific": specific, "absolute_verdict": mechanism_verdict(absolute, baseline),
            "verdict": {"pass": bool(conservation_ok and density_ok and short_ok),
                        "conservation_ok": conservation_ok, "density_ok": density_ok,
                        "short_density_ok": short_ok, "person_causal_claim": False},
            "reload_recompute_exact": True, "reload_recompute_device": "cpu",
        }
    _assert_finite(results)
    (out / "metrics.json").write_text(json.dumps(_clean(results), ensure_ascii=False, indent=2) + "\n")
    if not args.no_plot:
        _plot(checkpoint["history"], results, out / "training.png")
    lines = [f"守恒场模型（seed={args.seed}, device={args.device}）",
             "alive_mae=预测存活人数绝对误差；evac_mae=逐出口撤离人数MAE；均不是投影形式守恒。",
             "reference=此前FieldResponseMLP；persistence=当前场保持。"]
    for split in ("val", "test"):
        result = results[split]
        lines.append(f"{split}: verdict={result['verdict']}, specific={result['specific']}")
        for name in ("model", "persistence", "reference_model"):
            row = result[name]["overall"]
            lines.append(f"  {name}: density_mae={row['density_mae']:.4f}, conservation_mae={row['conservation_mae']:.4f}, speed_mae={row['speed_mae']:.4f}")
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print("\n".join(lines), flush=True)
    print("CONSERVATIVE_FIELD_TRAINING_DONE", flush=True)


if __name__ == "__main__":
    main()
