import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from station_rl.cell_world_model import load_cell_wm
from station_rl.episode_metric_head import (EpisodeMetricHead, episode_feature,
    episode_targets, metric_loss, save_metric_artifact)
from station_rl.wm_abm_fidelity import rollout_episode


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_cache(wm, npz_path, cache_path, horizon, values_are_fractions,
                require_long, label):
    npz_path = Path(npz_path)
    cache_path = Path(cache_path)
    source_sha = _sha256(npz_path)
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cached["source_sha256"] == source_sha:
            print(f"CACHE_HIT {label} {cache_path}", flush=True)
            return cached
    features, targets = [], []
    with np.load(npz_path, allow_pickle=True) as archive:
        data = {key: archive[key] for key in archive.files}
        for episode, length in enumerate(data["length"]):
            if int(length) < (horizon + 1 if require_long else 1):
                continue
            max_ped = (float(1000.0 * np.exp(data["scale_per_ep"][episode]))
                       if "scale_per_ep" in data else 500.0)
            feature, target = episode_feature(
                wm, data, episode, max_ped, horizon, values_are_fractions)
            features.append(feature)
            targets.append(target)
            if len(features) % 25 == 0:
                print(f"FEATURES {label} {len(features)}", flush=True)
    cached = {
        "source_sha256": source_sha,
        "features": torch.as_tensor(np.asarray(features), dtype=torch.float32),
        "t90": torch.as_tensor([row["t90_macro"] for row in targets], dtype=torch.float32),
        "censored": torch.as_tensor([row["t90_censored"] for row in targets], dtype=torch.float32),
        "max_queue": torch.as_tensor([row["max_queue_frac"] for row in targets], dtype=torch.float32),
        "final": torch.as_tensor([row["final_frac"] for row in targets], dtype=torch.float32),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cached, cache_path)
    print(f"CACHE_WRITE {label} {len(features)} {cache_path}", flush=True)
    return cached


def diagnostic(head, cached, calibration=None):
    with torch.no_grad():
        outputs = head(cached["features"])
        if calibration:
            if "t90" in calibration:
                outputs["t90"] = (outputs["t90"] * calibration["t90"]["scale"]
                                  + calibration["t90"]["bias"]).clamp(min=0.0)
            if "max_queue" in calibration:
                outputs["max_queue"] = (outputs["max_queue"] * calibration["max_queue"]["scale"]
                                        + calibration["max_queue"]["bias"]).clamp(0.0, 1.0)
    observed = cached["censored"] < 0.5
    result = {
        "n": int(len(cached["features"])),
        "observed_t90_n": int(observed.sum()),
        "t90_macro_rmse": float(torch.sqrt(((outputs["t90"][observed] - cached["t90"][observed]) ** 2).mean())) if observed.any() else None,
        "queue_relative_mae": float((outputs["max_queue"] - cached["max_queue"]).abs().mean() / cached["max_queue"].mean().clamp(min=1e-8)),
        "final_relative_mae": float((outputs["final"] - cached["final"]).abs().mean() / cached["final"].mean().clamp(min=1e-8)),
        "censor_accuracy": float(((outputs["censor_logit"] > 0).float() == cached["censored"]).float().mean()),
    }
    return result


def summarize_raw_predictions(rows):
    observed = [(pred, truth) for pred, truth in rows
                if pred["reached_90"] and not truth["t90_censored"]]
    t90_rmse = (float(np.sqrt(np.mean([
        (pred["time_to_90"] / 6.0 - truth["t90_macro"]) ** 2
        for pred, truth in observed]))) if observed else None)
    return {
        "n": len(rows),
        "observed_t90_n": len(observed),
        "t90_macro_rmse": t90_rmse,
        "censor_accuracy": float(np.mean([
            bool(pred["reached_90"]) == (not truth["t90_censored"])
            for pred, truth in rows])),
        "queue_relative_mae": float(np.mean([abs(p["max_queue_people"] / 500.0 - t["max_queue_frac"]) for p, t in rows]) / np.mean([t["max_queue_frac"] for p, t in rows])),
        "final_relative_mae": float(np.mean([abs(p["final_people"] / 500.0 - t["final_frac"]) for p, t in rows]) / np.mean([t["final_frac"] for p, t in rows])),
    }


def raw_p500_diagnostic(wm, npz_path):
    rows = []
    with np.load(npz_path, allow_pickle=True) as data:
        for episode in range(len(data["length"])):
            pred = rollout_episode(wm, data, episode=episode, max_ped=500)["metrics"]
            truth = episode_targets(data, episode, max_ped=500,
                                    values_are_fractions=True)
            rows.append((pred, truth))
    return summarize_raw_predictions(rows)


def epoch_permutation(n, generator, device):
    return torch.randperm(n, generator=generator, device="cpu").to(device)


def fit_head(train, epochs=300, batch_size=64, lr=1e-3, seed=42,
             device="cpu", horizon=150, queue_weight=1.0, hidden_dim=64):
    torch.manual_seed(seed)
    head = EpisodeMetricHead(input_dim=train["features"].shape[-1],
                             hidden_dim=hidden_dim).to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    n = len(train["features"])
    for epoch in range(epochs):
        permutation = epoch_permutation(n, generator, device)
        for start in range(0, n, batch_size):
            indices = permutation[start:start + batch_size]
            features = train["features"][indices]
            targets = {key: train[key][indices]
                       for key in ("t90", "max_queue", "final", "censored")}
            losses = metric_loss(head(features), targets, horizon_macros=horizon,
                                 queue_weight=queue_weight)
            optimizer.zero_grad()
            losses["loss"].backward()
            optimizer.step()
        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"EPOCH {epoch + 1} loss={float(losses['loss']):.6f}", flush=True)
    return head


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wm", required=True)
    parser.add_argument("--train-npz", required=True)
    parser.add_argument("--p-npz", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--horizon", type=int, default=150)
    parser.add_argument("--allow-short-train", action="store_true")
    parser.add_argument("--queue-weight", type=float, default=1.0)
    args = parser.parse_args()
    torch.set_default_device(args.device)
    torch.manual_seed(args.seed)
    wm = load_cell_wm(args.wm).to(args.device)
    cache_dir = Path(args.cache_dir)
    train = build_cache(wm, args.train_npz, cache_dir / "train.pt",
                        args.horizon, False, not args.allow_short_train, "train")
    p500 = build_cache(wm, args.p_npz, cache_dir / "p500.pt",
                       args.horizon, True, False, "p500")
    for cached in (train, p500):
        for key in ("features", "t90", "max_queue", "final", "censored"):
            cached[key] = cached[key].to(args.device)
    head = fit_head(train, epochs=args.epochs, batch_size=args.batch_size,
                    lr=args.lr, seed=args.seed, device=args.device,
                    horizon=args.horizon, queue_weight=args.queue_weight)
    train_metrics = diagnostic(head, train)
    p_metrics = diagnostic(head, p500)
    raw_metrics = raw_p500_diagnostic(wm, args.p_npz)
    output = Path(args.output)
    save_metric_artifact(
        head, output, source_wm_sha256=_sha256(args.wm),
        train_data_sha256=_sha256(args.train_npz),
        train_sources=[str(args.train_npz)],
        protocol={"version": 1, "feature": "z0,zT,log(max_ped/1000)",
                  "horizon_macros": args.horizon,
                  "train_values": "absolute_people",
                  "p_values": "fraction_of_max_ped"})
    report = {"train": train_metrics, "p500": p_metrics,
              "raw_p500": raw_metrics,
              "config": {"epochs": args.epochs, "batch_size": args.batch_size,
                         "lr": args.lr, "seed": args.seed,
                         "horizon": args.horizon,
                         "allow_short_train": bool(args.allow_short_train)},
              "artifact": str(output),
              "artifact_sha256": _sha256(output)}
    Path(args.metrics).write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("METRIC_HEAD_RESULT", json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
