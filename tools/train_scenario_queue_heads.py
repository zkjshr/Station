import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from station_rl.episode_metric_head import (EpisodeQueueHead,
    load_metric_artifact, save_metric_artifact)
from station_rl.wm_abm_fidelity import _spearman


def fit_queue(features, targets, hidden_dim=128, epochs=300,
              target_transform="identity"):
    torch.manual_seed(42)
    head = EpisodeQueueHead(input_dim=features.shape[-1], hidden_dim=hidden_dim)
    head.output_transform = target_transform
    optimizer = torch.optim.Adam(head.parameters(), lr=1e-3)
    if target_transform == "sqrt":
        targets = targets.sqrt()
    elif target_transform == "fourth":
        targets = targets.pow(0.25)
    generator = torch.Generator().manual_seed(42)
    for _ in range(epochs):
        permutation = torch.randperm(len(features), generator=generator)
        for start in range(0, len(features), 64):
            indices = permutation[start:start + 64]
            loss = ((head(features[indices]) - targets[indices]) ** 2).mean()
            optimizer.zero_grad(); loss.backward(); optimizer.step()
    head.eval()
    return head


def restore_queue(values, transform):
    if transform == "sqrt":
        return values ** 2
    if transform == "fourth":
        return values ** 4
    return values


def metric(predicted, truth):
    predicted = np.asarray(predicted); truth = np.asarray(truth)
    pairs = [(predicted[i] > predicted[j]) == (truth[i] > truth[j])
             for i, j in itertools.combinations(range(len(truth)), 2)
             if truth[i] != truth[j]]
    return {"relative_mae": float(np.abs(predicted - truth).mean() / max(truth.mean(), 1e-8)),
            "spearman": _spearman(predicted, truth),
            "pair_accuracy": float(np.mean(pairs)) if pairs else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--p-cache", required=True)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--target-transform", choices=["identity", "sqrt", "fourth"], default="identity")
    args = parser.parse_args()
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    p500 = torch.load(args.p_cache, map_location="cpu", weights_only=False)
    base, metadata = load_metric_artifact(args.artifact)
    if not hasattr(base, "queue_head"):
        raise ValueError("需要共享独立Q头作为基线")
    accepted_heads = {}
    report = {"scenarios": {}}
    with torch.no_grad():
        base_p = base.queue_head(p500["features"]).numpy()
        base_p = restore_queue(base_p, getattr(base.queue_head, "output_transform", "identity"))
    central = fit_queue(cache["features"][:600], cache["max_queue"][:600],
                        hidden_dim=args.hidden_dim,
                        target_transform=args.target_transform)
    with torch.no_grad():
        candidate_p = central(p500["features"]).numpy()
        candidate_p = restore_queue(candidate_p, args.target_transform)
    before = metric(base_p, p500["max_queue"].numpy())
    after = metric(candidate_p, p500["max_queue"].numpy())
    report["scenarios"]["central"] = {"before": before, "after": after}
    if after["relative_mae"] < before["relative_mae"] and after["spearman"] >= before["spearman"]:
        accepted_heads["central"] = central
    for scenario_index, scenario in enumerate(("dual_peak", "single_peak", "uniform")):
        old = np.arange(600 + scenario_index * 25, 600 + (scenario_index + 1) * 25)
        old_train = np.array([i for i in old if (i - old[0]) % 5 != 4])
        validation = np.array([i for i in old if (i - old[0]) % 5 == 4])
        new = np.arange(675 + scenario_index * 25, 675 + (scenario_index + 1) * 25)
        train_indices = np.concatenate([np.arange(600), old_train, new])
        candidate = fit_queue(cache["features"][train_indices],
                              cache["max_queue"][train_indices],
                              hidden_dim=args.hidden_dim,
                              target_transform=args.target_transform)
        with torch.no_grad():
            base_pred = base.queue_head(cache["features"][validation]).numpy()
            base_pred = restore_queue(
                base_pred, getattr(base.queue_head, "output_transform", "identity"))
            candidate_pred = candidate(cache["features"][validation]).numpy()
            candidate_pred = restore_queue(candidate_pred, args.target_transform)
        before = metric(base_pred, cache["max_queue"][validation].numpy())
        after = metric(candidate_pred, cache["max_queue"][validation].numpy())
        report["scenarios"][scenario] = {"before": before, "after": after,
                                         "train_n": len(train_indices)}
        if (after["relative_mae"] < before["relative_mae"]
                and after["spearman"] >= before["spearman"]):
            accepted_heads[scenario] = candidate
    report["accepted"] = list(accepted_heads)
    if accepted_heads:
        save_metric_artifact(
            base, args.output, source_wm_sha256=metadata["source_wm_sha256"],
            train_data_sha256=metadata["train_data_sha256"],
            train_sources=metadata["train_sources"], protocol=metadata["protocol"],
            queue_head=base.queue_head, queue_heads_by_scenario=accepted_heads,
            queue_head_transform=getattr(base.queue_head, "output_transform", "identity"))
        report["artifact"] = str(args.output)
    Path(args.metrics).write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("SCENARIO_QUEUE_HEADS", json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
