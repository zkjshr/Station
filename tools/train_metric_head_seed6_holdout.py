import argparse
import json
from pathlib import Path

import torch

from station_rl.episode_metric_head import (load_metric_artifact,
    save_metric_artifact)
from tools.train_episode_metric_head import diagnostic, fit_head


def subset_cache(cache, mask):
    return {key: (value[mask] if torch.is_tensor(value) and len(value) == len(mask)
                  else value) for key, value in cache.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--p-cache", required=True)
    parser.add_argument("--baseline-artifact", required=True)
    parser.add_argument("--source-artifact", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--holdout-start", type=int, default=0)
    parser.add_argument("--queue-weight", type=float, default=1.0)
    parser.add_argument("--hidden-dim", type=int, default=64)
    args = parser.parse_args()
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    p500 = torch.load(args.p_cache, map_location="cpu", weights_only=False)
    n = len(cache["features"])
    extra = 75
    holdout_start = int(args.holdout_start) if args.holdout_start else n - extra
    if holdout_start < 0 or holdout_start + extra > n:
        raise ValueError("seed6留出范围超出缓存")
    validation = torch.zeros(n, dtype=torch.bool)
    for index in range(holdout_start, holdout_start + extra):
        if (index - holdout_start) % 5 == 4:
            validation[index] = True
    if int(validation.sum()) != 15:
        raise ValueError("seed6留出集必须为15条")
    train = subset_cache(cache, ~validation)
    holdout = subset_cache(cache, validation)
    baseline, _ = load_metric_artifact(args.baseline_artifact)
    _, metadata = load_metric_artifact(args.source_artifact)
    baseline_holdout = dict(holdout)
    baseline_p500 = dict(p500)
    if baseline.input_dim < holdout["features"].shape[-1]:
        baseline_holdout["features"] = holdout["features"][..., :baseline.input_dim]
        baseline_p500["features"] = p500["features"][..., :baseline.input_dim]
    head = fit_head(train, epochs=args.epochs, device="cpu",
                    queue_weight=args.queue_weight, hidden_dim=args.hidden_dim)
    report = {
        "protocol": "new spawn seeds 1/2/3/4 train; seed6 held out; original600 train",
        "train_n": int((~validation).sum()), "holdout_n": int(validation.sum()),
        "holdout_start": int(holdout_start),
        "baseline_seed6": diagnostic(baseline, baseline_holdout),
        "all5_seed6": diagnostic(head, holdout),
        "baseline_p500": diagnostic(baseline, baseline_p500),
        "all5_p500": diagnostic(head, p500),
        "train": diagnostic(head, train),
        "queue_weight": float(args.queue_weight),
        "hidden_dim": int(args.hidden_dim),
    }
    base = report["baseline_seed6"]
    candidate = report["all5_seed6"]
    accepted = (candidate["t90_macro_rmse"] < base["t90_macro_rmse"]
                and candidate["queue_relative_mae"] < base["queue_relative_mae"])
    report["accepted_on_seed6"] = bool(accepted)
    if accepted:
        protocol = dict(metadata["protocol"])
        protocol["spawn_seed6_holdout"] = True
        protocol["spawn_train_seeds"] = [1, 2, 3, 4]
        protocol["queue_weight"] = float(args.queue_weight)
        protocol["hidden_dim"] = int(args.hidden_dim)
        save_metric_artifact(
            head, args.output, source_wm_sha256=metadata["source_wm_sha256"],
            train_data_sha256=metadata["train_data_sha256"],
            train_sources=metadata["train_sources"], protocol=protocol)
        report["artifact"] = str(args.output)
    Path(args.metrics).write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("HOLDOUT_RESULT", json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
