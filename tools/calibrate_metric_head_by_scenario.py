import argparse
import json
from pathlib import Path

import numpy as np
import torch

from station_rl.episode_metric_head import (fit_affine_calibration,
    load_metric_artifact, save_metric_artifact)


def relative_mae(predicted, truth):
    predicted = np.asarray(predicted, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    return float(np.abs(predicted - truth).mean() / max(truth.mean(), 1e-8))


def apply_affine(values, calibration):
    return np.clip(values * calibration["scale"] + calibration["bias"], 0.0, 1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--p-cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metrics", required=True)
    args = parser.parse_args()
    head, metadata = load_metric_artifact(args.artifact)
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    p500 = torch.load(args.p_cache, map_location="cpu", weights_only=False)
    with torch.no_grad():
        if hasattr(head, "queue_head"):
            predicted = head.queue_head(cache["features"]).numpy()
            p_predicted = head.queue_head(p500["features"]).numpy()
            if getattr(head.queue_head, "output_transform", "identity") == "sqrt":
                predicted = predicted ** 2
                p_predicted = p_predicted ** 2
        else:
            predicted = head(cache["features"])["max_queue"].numpy()
            p_predicted = head(p500["features"])["max_queue"].numpy()
    truth = cache["max_queue"].numpy()
    p_truth = p500["max_queue"].numpy()
    report = {"validation": "central p500; each spawn scenario seed6 only",
              "scenarios": {}}
    by_scenario = {}
    central_train = np.arange(0, len(cache["features"]) - 75)
    central_fit = fit_affine_calibration(predicted[central_train], truth[central_train])
    central_before = relative_mae(p_predicted, p_truth)
    central_after = relative_mae(apply_affine(p_predicted, central_fit), p_truth)
    report["scenarios"]["central"] = {
        "fit": central_fit, "before": central_before, "after": central_after,
        "validation_n": len(p_truth)}
    if central_after < central_before:
        by_scenario["central"] = {"max_queue": central_fit}
    start = len(cache["features"]) - 75
    for scenario_index, scenario in enumerate(("dual_peak", "single_peak", "uniform")):
        indices = np.arange(start + scenario_index * 25,
                            start + (scenario_index + 1) * 25)
        train_indices = np.array([i for i in indices if (i - indices[0]) % 5 != 4])
        validation_indices = np.array(
            [i for i in indices if (i - indices[0]) % 5 == 4])
        calibration = fit_affine_calibration(predicted[train_indices], truth[train_indices])
        before = relative_mae(predicted[validation_indices], truth[validation_indices])
        after = relative_mae(apply_affine(predicted[validation_indices], calibration),
                             truth[validation_indices])
        report["scenarios"][scenario] = {
            "fit": calibration, "before": before, "after": after,
            "train_n": len(train_indices), "validation_n": len(validation_indices)}
        if after < before:
            by_scenario[scenario] = {"max_queue": calibration}
    accepted = bool(by_scenario)
    report["accepted"] = by_scenario
    if accepted:
        calibration = {"by_scenario": by_scenario,
                       "protocol": "fit train only; central p500 and spawn seed6 per-scenario selection"}
        save_metric_artifact(
            head, args.output, source_wm_sha256=metadata["source_wm_sha256"],
            train_data_sha256=metadata["train_data_sha256"],
            train_sources=metadata["train_sources"], protocol=metadata["protocol"],
            calibration=calibration)
        report["artifact"] = str(args.output)
    Path(args.metrics).write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("SCENARIO_CALIBRATION", json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
