import argparse
import json
from pathlib import Path

import numpy as np
import torch

from station_rl.episode_metric_head import (apply_quantile_calibration,
    fit_quantile_calibration, load_metric_artifact, save_metric_artifact)
from station_rl.wm_abm_fidelity import _spearman


def restore(values, model):
    transform = getattr(model, "output_transform", "identity")
    if transform == "sqrt":
        return values ** 2
    if transform == "fourth":
        return values ** 4
    return values


def metric(predicted, truth):
    return {"relative_mae": float(np.abs(predicted - truth).mean() / max(truth.mean(), 1e-8)),
            "spearman": _spearman(predicted, truth)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--p-cache", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--central", required=True)
    parser.add_argument("--uniform", required=True)
    parser.add_argument("--single", required=True)
    parser.add_argument("--dual", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metrics", required=True)
    args = parser.parse_args()
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    p500 = torch.load(args.p_cache, map_location="cpu", weights_only=False)
    base, metadata = load_metric_artifact(args.base)
    central_artifact, _ = load_metric_artifact(args.central)
    uniform_artifact, _ = load_metric_artifact(args.uniform)
    single_artifact, _ = load_metric_artifact(args.single)
    dual_artifact, _ = load_metric_artifact(args.dual)
    central_model = central_artifact.queue_head
    uniform_model = uniform_artifact.queue_head
    report = {"scenarios": {}}
    calibration_by_scenario = {}
    with torch.no_grad():
        central_train_pred = restore(central_model(cache["features"][:600]).numpy(), central_model)
        central_val_pred = restore(central_model(p500["features"]).numpy(), central_model)
    central_truth = p500["max_queue"].numpy()
    central_cal = fit_quantile_calibration(central_train_pred, cache["max_queue"][:600].numpy())
    before = metric(central_val_pred, central_truth)
    after = metric(apply_quantile_calibration(central_val_pred, central_cal), central_truth)
    report["scenarios"]["central"] = {"before": before, "after": after}
    if after["relative_mae"] < before["relative_mae"] and after["spearman"] >= before["spearman"]:
        calibration_by_scenario["central"] = {"max_queue": {"quantile": central_cal}}
    old = np.arange(600 + 2 * 25, 600 + 3 * 25)
    old_train = np.array([i for i in old if (i - old[0]) % 5 != 4])
    validation = np.array([i for i in old if (i - old[0]) % 5 == 4])
    new = np.arange(675 + 2 * 25, 675 + 3 * 25)
    train_indices = np.concatenate([np.arange(600), old_train, new])
    with torch.no_grad():
        uniform_train_pred = restore(
            uniform_model(cache["features"][train_indices]).numpy(), uniform_model)
        uniform_val_pred = restore(
            uniform_model(cache["features"][validation]).numpy(), uniform_model)
    uniform_truth = cache["max_queue"][validation].numpy()
    uniform_cal = fit_quantile_calibration(
        uniform_train_pred, cache["max_queue"][train_indices].numpy())
    before = metric(uniform_val_pred, uniform_truth)
    after = metric(apply_quantile_calibration(uniform_val_pred, uniform_cal), uniform_truth)
    report["scenarios"]["uniform"] = {"before": before, "after": after}
    if after["relative_mae"] < before["relative_mae"] and after["spearman"] >= before["spearman"]:
        calibration_by_scenario["uniform"] = {"max_queue": {"quantile": uniform_cal}}
    report["accepted"] = list(calibration_by_scenario)
    if calibration_by_scenario:
        heads = {
            "central": central_model,
            "uniform": uniform_model,
            "single_peak": single_artifact.queue_heads_by_scenario["single_peak"],
            "dual_peak": dual_artifact.queue_head,
        }
        save_metric_artifact(
            base, args.output, source_wm_sha256=metadata["source_wm_sha256"],
            train_data_sha256=metadata["train_data_sha256"],
            train_sources=metadata["train_sources"], protocol=metadata["protocol"],
            calibration={"by_scenario": calibration_by_scenario},
            queue_heads_by_scenario=heads)
        report["artifact"] = str(args.output)
    Path(args.metrics).write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("QUANTILE_CALIBRATION", json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
