import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from station_rl.episode_metric_head import (load_metric_artifact,
    save_metric_artifact)
from station_rl.wm_abm_fidelity import _spearman


def restore(values, transform):
    if transform == "sqrt":
        return values ** 2
    if transform == "fourth":
        return values ** 4
    return values


def metric(predicted, truth):
    pairs = [(predicted[i] > predicted[j]) == (truth[i] > truth[j])
             for i, j in itertools.combinations(range(len(truth)), 2)
             if truth[i] != truth[j]]
    return {"relative_mae": float(np.abs(predicted - truth).mean() / max(truth.mean(), 1e-8)),
            "spearman": _spearman(predicted, truth),
            "pair_accuracy": float(np.mean(pairs)) if pairs else None}


def queue_model(artifact, scenario):
    if scenario in getattr(artifact, "queue_heads_by_scenario", {}):
        return artifact.queue_heads_by_scenario[scenario]
    return getattr(artifact, "queue_head", None)


def main():
    parser = argparse.ArgumentParser()
    for name in ("identity", "sqrt", "fourth", "specialized", "base"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--p-cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metrics", required=True)
    args = parser.parse_args()
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    p500 = torch.load(args.p_cache, map_location="cpu", weights_only=False)
    candidates = {name: load_metric_artifact(getattr(args, name))[0]
                  for name in ("identity", "sqrt", "fourth", "specialized")}
    base, metadata = load_metric_artifact(args.base)
    selected_heads = {}
    report = {"scenarios": {}}
    for scenario in ("central", "dual_peak", "single_peak", "uniform"):
        if scenario == "central":
            features = p500["features"]
            truth = p500["max_queue"].numpy()
        else:
            scenario_index = ("dual_peak", "single_peak", "uniform").index(scenario)
            indices = np.arange(600 + scenario_index * 25,
                                600 + (scenario_index + 1) * 25)
            indices = np.array([i for i in indices if (i - indices[0]) % 5 == 4])
            features = cache["features"][indices]
            truth = cache["max_queue"][indices].numpy()
        rows = {}
        eligible = []
        for name, artifact in candidates.items():
            model = queue_model(artifact, scenario)
            if model is None:
                continue
            with torch.no_grad():
                predicted = model(features).numpy()
            predicted = restore(predicted, getattr(model, "output_transform", "identity"))
            result = metric(predicted, truth)
            rows[name] = result
            if (result["spearman"] is not None and result["spearman"] >= 0.8
                    and result["pair_accuracy"] >= 0.8):
                eligible.append((result["relative_mae"], name, model))
        if not eligible:
            raise ValueError(f"{scenario}没有满足验证排序门的候选")
        _, selected_name, selected_model = min(eligible, key=lambda row: row[0])
        selected_heads[scenario] = selected_model
        report["scenarios"][scenario] = {"candidates": rows, "selected": selected_name}
    save_metric_artifact(
        base, args.output, source_wm_sha256=metadata["source_wm_sha256"],
        train_data_sha256=metadata["train_data_sha256"],
        train_sources=metadata["train_sources"], protocol=metadata["protocol"],
        queue_heads_by_scenario=selected_heads)
    report["artifact"] = str(args.output)
    Path(args.metrics).write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("VALIDATION_SELECTION", json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
