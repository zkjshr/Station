import argparse
import json
from pathlib import Path

import torch

from station_rl.episode_metric_head import (fit_affine_calibration,
    load_metric_artifact, save_metric_artifact)
from tools.train_episode_metric_head import diagnostic


def select_calibration_on_p(base, candidate, full_calibration):
    selected = {}
    for key, metric in (("t90", "t90_macro_rmse"),
                        ("max_queue", "queue_relative_mae")):
        if (base.get(metric) is not None and candidate.get(metric) is not None
                and candidate[metric] < base[metric]):
            selected[key] = full_calibration[key]
    if selected:
        selected["protocol"] = full_calibration["protocol"] + "; per_output_p500_selection"
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--train-cache", required=True)
    parser.add_argument("--p-cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metrics", required=True)
    args = parser.parse_args()
    head, metadata = load_metric_artifact(args.artifact)
    train = torch.load(args.train_cache, map_location="cpu", weights_only=False)
    p500 = torch.load(args.p_cache, map_location="cpu", weights_only=False)
    with torch.no_grad():
        outputs = head(train["features"])
    observed = train["censored"] < 0.5
    calibration = {
        "t90": fit_affine_calibration(outputs["t90"][observed], train["t90"][observed]),
        "max_queue": fit_affine_calibration(outputs["max_queue"], train["max_queue"]),
        "protocol": "fit_on_train_only; selected_on_p500; monotone_affine",
    }
    report = {
        "calibration": calibration,
        "base_train": diagnostic(head, train),
        "calibrated_train": diagnostic(head, train, calibration),
        "base_p500": diagnostic(head, p500),
        "calibrated_p500": diagnostic(head, p500, calibration),
        "train_sources": metadata["train_sources"],
        "p_cache": str(args.p_cache),
    }
    base = report["base_p500"]
    calibrated = report["calibrated_p500"]
    selected = select_calibration_on_p(base, calibrated, calibration)
    accepted = bool(selected)
    report["selected_calibration"] = selected
    report["selected_train"] = diagnostic(head, train, selected) if accepted else None
    report["selected_p500"] = diagnostic(head, p500, selected) if accepted else None
    report["accepted_on_p500"] = accepted
    if accepted:
        save_metric_artifact(
            head, args.output, source_wm_sha256=metadata["source_wm_sha256"],
            train_data_sha256=metadata["train_data_sha256"],
            train_sources=metadata["train_sources"], protocol=metadata["protocol"],
            calibration=selected)
        report["artifact"] = str(args.output)
    Path(args.metrics).write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("CALIBRATION_RESULT", json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
