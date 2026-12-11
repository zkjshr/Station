import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from station_rl.field_response_eval import (
    evaluate_predictions,
    mechanism_verdict,
    persistence_predictions,
)
from station_rl.field_response_model import FieldResponseMLP
from station_rl.paired_field import build_pair_index, paired_metrics, paired_verdict
from station_rl.paired_field_model import train_paired_model
from tools.train_field_response import (
    _assert_finite,
    _clean,
    _plot,
    _predict,
    _subset,
    _validate_samples,
)


def _number(value):
    return "null" if value is None else f"{value:.5f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-groups", type=int, default=8)
    parser.add_argument("--batch-pairs", type=int, default=8)
    parser.add_argument("--delta-weight", type=float, default=0.5)
    parser.add_argument("--reference-model", type=Path, required=True)
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    if not args.cache_only:
        raise ValueError("paired prototype only accepts the existing verified cache; use --cache-only")
    data_path = args.data.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    meta_path = data_path.with_suffix(".meta.json")
    base_meta = json.loads(meta_path.read_text())
    if base_meta.get("schema_version") != 4 or "source_fingerprint" not in base_meta:
        raise ValueError("paired training requires verified schema4 field samples")
    with np.load(data_path, allow_pickle=False) as raw:
        samples = {key: raw[key] for key in raw.files}
    _validate_samples(samples)
    train, val, test = (_subset(samples, split) for split in ("train", "val", "test"))
    pair_counts = {split: len(build_pair_index(data)) for split, data in
                   (("train", train), ("val", val), ("test", test))}
    if not all(pair_counts.values()):
        raise ValueError(f"missing paired support: {pair_counts}")
    paired_meta = {
        "schema_version": 5, "base_sample": str(data_path),
        "base_sample_sha256": base_meta["source_fingerprint"]["sha256"],
        "pair_counts": pair_counts,
    }
    (out / "paired.meta.json").write_text(json.dumps(paired_meta, indent=2) + "\n")
    config = {
        "epochs": args.epochs, "batch_groups": args.batch_groups,
        "batch_pairs": args.batch_pairs, "hidden": 96, "learning_rate": 0.001,
        "seed": args.seed, "device": args.device, "delta_weight": args.delta_weight,
        "conservation_weight": 0.1, "responded_weight": 4.0,
    }
    checkpoint = train_paired_model(train, val, config)
    model = checkpoint["model"]
    model_path = out / "model.pt"
    torch.save({
        "state_dict": checkpoint["state_dict"], "mean": torch.from_numpy(checkpoint["mean"]),
        "std": torch.from_numpy(checkpoint["std"]),
        "feature_names": [str(value) for value in samples["feature_names"]],
        "config": config, "epoch": checkpoint["epoch"],
        "best_val_loss": checkpoint["best_val_loss"],
        "sample_sha256": paired_meta["base_sample_sha256"], "pair_schema": 5,
    }, model_path)
    (out / "history.json").write_text(json.dumps(checkpoint["history"], indent=2) + "\n")
    saved = torch.load(model_path, map_location="cpu", weights_only=True)
    reloaded = FieldResponseMLP(len(saved["feature_names"]), hidden=saved["config"]["hidden"])
    reloaded.load_state_dict(saved["state_dict"])
    reference_saved = torch.load(args.reference_model.resolve(), map_location="cpu", weights_only=True)
    reference_model = FieldResponseMLP(
        len(reference_saved["feature_names"]), hidden=reference_saved["config"]["hidden"])
    reference_model.load_state_dict(reference_saved["state_dict"])
    results = {"dataset": paired_meta, "config": config,
               "checkpoint": {"epoch": checkpoint["epoch"],
                              "best_val_loss": checkpoint["best_val_loss"]}}
    for split, data in (("val", val), ("test", test)):
        prediction = _predict(model, data, checkpoint["mean"], checkpoint["std"],
                              batch_groups=args.batch_groups, device=args.device)
        reloaded_prediction = _predict(reloaded, data, saved["mean"].numpy(), saved["std"].numpy(),
                                       batch_groups=args.batch_groups, device=args.device)
        if any(not np.array_equal(prediction[key], reloaded_prediction[key]) for key in prediction):
            raise RuntimeError(f"reloaded model predictions differ: {split}")
        absolute = evaluate_predictions(data, prediction)
        baseline = evaluate_predictions(data, persistence_predictions(data))
        paired = paired_metrics(data, prediction)
        paired_base = paired_metrics(data, persistence_predictions(data))
        reference_prediction = _predict(
            reference_model, data, reference_saved["mean"].numpy(), reference_saved["std"].numpy(),
            batch_groups=args.batch_groups, device=args.device)
        reference_absolute = evaluate_predictions(data, reference_prediction)
        reference_paired = paired_metrics(data, reference_prediction)
        reference_ok = {
            key: bool(absolute["overall"][key] <= 1.05 * reference_absolute["overall"][key])
            for key in ("speed_mae", "density_mae", "conservation_mae")
        }
        results[split] = {
            "model": absolute, "persistence": baseline,
            "absolute_verdict": mechanism_verdict(absolute, baseline),
            "paired_model": paired, "paired_persistence": paired_base,
            "paired_verdict": paired_verdict(paired, paired_base),
            "reference_model": reference_absolute, "reference_paired": reference_paired,
            "reference_verdict": {"pass": all(reference_ok.values()), "checks": reference_ok,
                                  "tolerance": 0.05},
            "reload_recompute_exact": True,
        }
        results[split]["verdict"] = {
            "pass": bool(results[split]["absolute_verdict"]["pass"]
                         and results[split]["paired_verdict"]["pass"]
                         and results[split]["reference_verdict"]["pass"]),
            "person_causal_claim": False,
        }
    _assert_finite(results)
    (out / "metrics.json").write_text(json.dumps(_clean(results), ensure_ascii=False, indent=2) + "\n")
    if not args.no_plot:
        _plot(checkpoint["history"], results, out / "training.png")
    lines = [
        f"配对场响应原型（seed={args.seed}, device={args.device}）",
        "差分=intervention减同种子static，multi/多牌均为schedule累计效应；不是单事件独立净效应。",
        "persistence=当前场保持基线；MAE越低越好；person_causal_claim=False。",
    ]
    for split in ("val", "test"):
        result = results[split]
        lines.append(f"{split}: verdict={result['verdict']}, paired={result['paired_verdict']}")
        for group in ("overall", "active"):
            row = result["paired_model"][group]
            base = result["paired_persistence"][group]
            lines.append(
                f"  paired_{group}: pairs={row['pair_count']}, "
                f"destination={row['destination_mae']:.5f}/base={base['destination_mae']:.5f}, "
                f"speed={row['speed_mae']:.5f}/base={base['speed_mae']:.5f}, "
                f"density={row['density_mae']:.5f}/base={base['density_mae']:.5f}, "
                f"zero_pred_tv={_number(row['zero_effect_predicted_tv'])}, "
                f"coverage={row['pair_coverage']:.3f}, unmatched={row['unmatched_intervention_groups']}")
        row = result["model"]["overall"]
        base = result["persistence"]["overall"]
        lines.append(
            f"  absolute: macro_f1={row['macro_f1']:.4f}/base={base['macro_f1']:.4f}, "
            f"speed={row['speed_mae']:.4f}/base={base['speed_mae']:.4f}, "
            f"density={row['density_mae']:.4f}/base={base['density_mae']:.4f}, "
            f"conservation={row['conservation_mae']:.4f}/base={base['conservation_mae']:.4f}")
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print("\n".join(lines), flush=True)
    print("PAIRED_FIELD_TRAINING_DONE", flush=True)


if __name__ == "__main__":
    main()
