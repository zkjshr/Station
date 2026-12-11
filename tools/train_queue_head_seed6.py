import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from station_rl.episode_metric_head import (EpisodeQueueHead,
    load_metric_artifact, save_metric_artifact)
from station_rl.wm_abm_fidelity import _spearman


def subset(cache, mask):
    return {key: (value[mask] if torch.is_tensor(value) and len(value) == len(mask)
                  else value) for key, value in cache.items()}


def group_pairwise_rank_loss(predicted, truth, groups, temperature=0.05):
    losses = []
    for group in groups:
        for i, j in itertools.combinations(range(len(group)), 2):
            left, right = int(group[i]), int(group[j])
            difference = float(truth[left] - truth[right])
            if difference == 0.0:
                continue
            sign = 1.0 if difference > 0 else -1.0
            losses.append(torch.nn.functional.softplus(
                -sign * (predicted[left] - predicted[right]) / temperature))
    if not losses:
        return predicted.sum() * 0.0
    return torch.stack(losses).mean()


def metrics(predicted, truth):
    predicted = np.asarray(predicted, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    scenarios = []
    for index in range(3):
        p = predicted[index * 5:(index + 1) * 5]
        y = truth[index * 5:(index + 1) * 5]
        pairs = [(p[i] > p[j]) == (y[i] > y[j])
                 for i, j in itertools.combinations(range(5), 2)
                 if y[i] != y[j]]
        scenarios.append({"pair_accuracy": float(np.mean(pairs)) if pairs else None,
                          "spearman": _spearman(p, y)})
    return {"relative_mae": float(np.abs(predicted - truth).mean() / max(truth.mean(), 1e-8)),
            "scenarios": scenarios,
            "median_spearman": float(np.nanmedian([row["spearman"] for row in scenarios]))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--holdout-start", type=int, default=0)
    parser.add_argument("--rank-weight", type=float, default=0.0)
    parser.add_argument("--target-transform", choices=["identity", "sqrt", "fourth"], default="identity")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    args = parser.parse_args()
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    n = len(cache["features"])
    holdout_start = int(args.holdout_start) if args.holdout_start else n - 75
    validation = torch.zeros(n, dtype=torch.bool)
    for index in range(holdout_start, holdout_start + 75):
        if (index - holdout_start) % 5 == 4:
            validation[index] = True
    train = subset(cache, ~validation)
    holdout = subset(cache, validation)
    global_to_local = {int(global_index): local_index
                       for local_index, global_index in enumerate(
                           np.flatnonzero((~validation).numpy()))}
    rank_groups = []
    for scenario_index in range(3):
        for seed_index in range(4):
            global_group = np.array([
                holdout_start + scenario_index * 25 + arm_index * 5 + seed_index
                for arm_index in range(5)])
            rank_groups.append(np.array([global_to_local[int(i)] for i in global_group]))
    shared, metadata = load_metric_artifact(args.artifact)
    with torch.no_grad():
        shared_pred = shared(holdout["features"])["max_queue"].numpy()
    truth = holdout["max_queue"].numpy()
    torch.manual_seed(42)
    queue_head = EpisodeQueueHead(input_dim=train["features"].shape[-1],
                                  hidden_dim=args.hidden_dim)
    optimizer = torch.optim.Adam(queue_head.parameters(), lr=1e-3,
                                 weight_decay=args.weight_decay)
    generator = torch.Generator().manual_seed(42)
    for epoch in range(args.epochs):
        if args.target_transform == "sqrt":
            train_targets = train["max_queue"].sqrt()
        elif args.target_transform == "fourth":
            train_targets = train["max_queue"].pow(0.25)
        else:
            train_targets = train["max_queue"]
        permutation = torch.randperm(len(train["features"]), generator=generator)
        for start in range(0, len(permutation), 64):
            indices = permutation[start:start + 64]
            loss = ((queue_head(train["features"][indices])
                     - train_targets[indices]) ** 2).mean()
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        if args.rank_weight > 0.0:
            rank_loss = group_pairwise_rank_loss(
                queue_head(train["features"]), train["max_queue"].numpy(),
                rank_groups)
            optimizer.zero_grad()
            (args.rank_weight * rank_loss).backward()
            optimizer.step()
    with torch.no_grad():
        predicted = queue_head(holdout["features"]).numpy()
        if args.target_transform == "sqrt":
            predicted = predicted ** 2
        elif args.target_transform == "fourth":
            predicted = predicted ** 4
    report = {"hidden_dim": args.hidden_dim,
              "rank_weight": float(args.rank_weight),
              "target_transform": args.target_transform,
              "shared": metrics(shared_pred, truth),
              "queue_head": metrics(predicted, truth),
              "train_n": len(train["features"]), "holdout_n": len(holdout["features"])}
    accepted = (report["queue_head"]["relative_mae"] < report["shared"]["relative_mae"]
                and report["queue_head"]["median_spearman"] >= report["shared"]["median_spearman"])
    report["accepted"] = bool(accepted)
    if accepted:
        save_metric_artifact(
            shared, args.output, source_wm_sha256=metadata["source_wm_sha256"],
            train_data_sha256=metadata["train_data_sha256"],
            train_sources=metadata["train_sources"], protocol=metadata["protocol"],
            queue_head=queue_head, queue_head_transform=args.target_transform)
        report["artifact"] = str(args.output)
    Path(args.metrics).write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("QUEUE_HEAD_RESULT", json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
