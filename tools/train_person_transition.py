import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from station_rl.field_response_data import source_fingerprint
from station_rl.intent_response_data import seed_split
from station_rl.person_transition_data import build_transition_samples, switch_from_destination
from station_rl.person_transition_eval import evaluate_transition
from station_rl.person_transition_model import make_transition_model, train_transition_model
from station_rl.person_transition_cache import validate_event_split

HORIZONS = (0.5, 1.0, 2.0)


def _subset(data, split):
    if "split" in data:
        validate_event_split(data)
        mask = data["split"] == ("train", "val", "test").index(split)
    else:
        mask = np.asarray([seed_split(int(seed)) == split for seed in data["seed"]])
    result = {key: value[mask] for key, value in data.items()
              if isinstance(value, np.ndarray) and value.ndim > 0 and len(value) == len(mask)}
    for key in ("feature_names", "family_names", "arm_names", "source_files", "reason_names", "direction_names"):
        if key in data:
            result[key] = data[key]
    for key, value in data.items():
        if key.startswith(("group_current_", "group_future_", "group_area_", "group_exits_", "group_eval_", "group_observed_", "grid_")):
            result[key] = value
    return result


def _load_cache(path):
    with np.load(path, allow_pickle=False) as raw:
        data = {key: raw[key] for key in raw.files}
    if "switch" not in data:
        data["switch"] = switch_from_destination(
            data["destination"], data["current_target"], data["exits"].shape[1])
    return data


def load_frozen_transition(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = make_transition_model(saved["config"])
    model.load_state_dict(saved["state_dict"])
    model.eval()
    mean = {"base": saved["mean"].numpy(), "signs": saved["sign_mean"].numpy(),
            "exits": saved["exit_mean"].numpy()}
    std = {"base": saved["std"].numpy(), "signs": saved["sign_std"].numpy(),
           "exits": saved["exit_std"].numpy()}
    return saved, model, mean, std


def _plot(history, results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=140)
    axes[0].plot([row["epoch"] for row in history], [row["train_loss"] for row in history], label="train")
    axes[0].plot([row["epoch"] for row in history], [row["val_loss"] for row in history], label="val")
    axes[0].legend()
    for split, result in results.items():
        axes[1].plot([.5, 1., 2.], [result["verdict"]["short_density"][f"h={h:g}"]["ratio"] for h in (.5, 1., 2.)], marker="o", label=split)
    axes[1].axhline(1.05, color="black", linestyle="--")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", default=[
        "runs/intervention_event_v2_20261130", "runs/intervention_matrix_v3"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--frame-cap", type=int, default=12)
    parser.add_argument("--person-cap", type=int, default=40)
    parser.add_argument("--horizons", nargs="+", type=float, default=list(HORIZONS))
    parser.add_argument("--event-offsets", nargs="+", type=float)
    parser.add_argument("--allow-current-event", action="store_true")
    parser.add_argument("--delay-head", action="store_true")
    parser.add_argument("--coupled-response", action="store_true")
    parser.add_argument("--responded-destination-weight", type=float, default=1.0)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    if args.coupled_response and args.delay_head:
        raise ValueError("--coupled-response and --delay-head are mutually exclusive")
    sources = [str(Path(source).resolve()) for source in args.sources]
    if args.rebuild or not args.data.is_file():
        samples = build_transition_samples(
            sources, horizons=args.horizons, frame_cap=args.frame_cap, person_cap=args.person_cap,
            event_offsets=args.event_offsets, allow_event_at_current=args.allow_current_event)
        args.data.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.data, **samples)
        event_mode = args.event_offsets is not None or args.allow_current_event
        metadata = {"schema_version": 4 if event_mode else 3, "sources": sources,
                    "horizons": list(args.horizons), "event_offsets": args.event_offsets,
                    "allow_current_event": args.allow_current_event,
                    "frame_cap": args.frame_cap, "person_cap": args.person_cap,
                    "source_fingerprint": source_fingerprint(sources)}
        args.data.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
    metadata = json.loads(args.data.with_suffix(".meta.json").read_text())
    if args.build_only:
        print("PERSON_TRANSITION_CACHE_DONE", args.data, flush=True)
        return
    if metadata.get("schema_version") not in (2, 3, 4):
        raise ValueError("self-contained person transition schema 2, 3 or 4 required")
    samples = _load_cache(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.eval_only:
        if args.model is None:
            raise ValueError("--eval-only requires --model")
        saved, model, mean, std = load_frozen_transition(args.model)
        checkpoint = {"mean": mean, "std": std,
                      "epoch": saved["epoch"], "best_val_loss": saved["best_val_loss"],
                      "history": []}
        config = saved["config"]
        expected_schema = {"person_transition_event_coupled_v2": 4,
                           "person_transition_event_coupled_v1": 4,
                           "person_transition_event_delay_v1": 4,
                           "person_transition_event_v1": 4,
                           "person_transition_v2": 3}.get(config.get("feature_mode"), 2)
        if metadata["schema_version"] != expected_schema:
            raise ValueError("checkpoint feature semantics do not match the cache schema")
    else:
        if metadata["schema_version"] not in (3, 4):
            raise ValueError("new training requires schema 3 or event-conditioned schema 4")
        if (args.delay_head or args.coupled_response) and metadata["schema_version"] != 4:
            raise ValueError("delay head or coupled response requires an event-conditioned schema 4 cache")
        train, val, test = (_subset(samples, split) for split in ("train", "val", "test"))
        if not train["base"].size or not val["base"].size or not test["base"].size:
            raise ValueError("train/val/test episodes are required")
        if not train["direct"].any() or not val["direct"].any() or not test["direct"].any():
            raise ValueError("direct response support missing in train/val/test")
        config = {"epochs": args.epochs, "batch_size": args.batch_size, "hidden": 96,
                  "learning_rate": .001, "seed": args.seed, "device": args.device,
                  "responded_weight": 4.0,
                  "responded_destination_weight": args.responded_destination_weight,
                  "feature_mode": ("person_transition_event_coupled_v2" if args.coupled_response else
                                   "person_transition_event_delay_v1" if args.delay_head else
                                   "person_transition_event_v1" if metadata["schema_version"] == 4
                                   else "person_transition_v2"),
                  "horizons": metadata["horizons"],
                  "event_offsets": metadata.get("event_offsets"),
                  "allow_current_event": metadata.get("allow_current_event", False)}
        checkpoint = train_transition_model(train, val, config)
        model = checkpoint["model"]
        saved = {"state_dict": checkpoint["state_dict"],
                 "mean": torch.from_numpy(checkpoint["mean"]["base"]),
                 "std": torch.from_numpy(checkpoint["std"]["base"]),
                 "sign_mean": torch.from_numpy(checkpoint["mean"]["signs"]),
                 "sign_std": torch.from_numpy(checkpoint["std"]["signs"]),
                 "exit_mean": torch.from_numpy(checkpoint["mean"]["exits"]),
                 "exit_std": torch.from_numpy(checkpoint["std"]["exits"]),
                 "config": config, "epoch": checkpoint["epoch"],
                 "best_val_loss": checkpoint["best_val_loss"],
                 "sample_sha256": metadata["source_fingerprint"]["sha256"],
                 "label_schema": 2}
        torch.save(saved, args.out / "model.pt")
        saved = torch.load(args.out / "model.pt", map_location="cpu", weights_only=True)
        reloaded = make_transition_model(saved["config"])
        reloaded.load_state_dict(saved["state_dict"])
        model = model.cpu()
        mean = {"base": checkpoint["mean"]["base"], "signs": checkpoint["mean"]["signs"], "exits": checkpoint["mean"]["exits"]}
        std = {"base": checkpoint["std"]["base"], "signs": checkpoint["std"]["signs"], "exits": checkpoint["std"]["exits"]}
        reload_mean = {"base": saved["mean"].numpy(), "signs": saved["sign_mean"].numpy(), "exits": saved["exit_mean"].numpy()}
        reload_std = {"base": saved["std"].numpy(), "signs": saved["sign_std"].numpy(), "exits": saved["exit_std"].numpy()}
        probe = evaluate_transition(model, val, mean, std, device="cpu")
        reload_probe = evaluate_transition(reloaded, val, reload_mean, reload_std, device="cpu")
        if json.dumps(probe, allow_nan=True) != json.dumps(reload_probe, allow_nan=True):
            raise RuntimeError("reloaded person transition model differs")
    if args.eval_only:
        checkpoint["mean"] = mean
        checkpoint["std"] = std
    results = {"dataset": {"source_fingerprint": metadata["source_fingerprint"],
                            "sources": metadata["sources"], "rows": len(samples["base"]),
                            "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest()},
               "config": config, "evaluation_protocol": "straight_through hard forward; active_weight=1-p_evac; no future active input",
               "checkpoint": {"epoch": checkpoint["epoch"], "best_val_loss": checkpoint["best_val_loss"]}}
    for split in ("val", "test"):
        subset = _subset(samples, split)
        if not len(subset["base"]):
            continue
        results[split] = evaluate_transition(
            model, subset, checkpoint["mean"], checkpoint["std"], device=args.device)
    args.out.joinpath("metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    args.out.joinpath("history.json").write_text(json.dumps(checkpoint["history"], indent=2) + "\n")
    args.out.joinpath("config.json").write_text(json.dumps(config, indent=2) + "\n")
    if not args.no_plot and not args.eval_only and "val" in results and "test" in results:
        _plot(checkpoint["history"], {key: results[key] for key in ("val", "test")}, args.out / "training.png")
    for split in ("val", "test"):
        if split in results:
            print(split, "verdict", results[split]["verdict"], flush=True)
    print("PERSON_TRANSITION_EVAL_ONLY_DONE" if args.eval_only else "PERSON_TRANSITION_TRAINING_DONE", flush=True)


if __name__ == "__main__":
    main()
