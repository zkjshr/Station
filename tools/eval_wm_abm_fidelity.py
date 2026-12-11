"""评估固定世界模型对既有ABM策略轨迹的指标与排序保真度。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from station_rl.cell_world_model import load_cell_wm
from station_rl.episode_metric_head import (episode_feature, episode_head_prediction,
    load_metric_artifact)
from station_rl.wm_abm_fidelity import (abm_exit_metrics, apply_cohort_conservation,
    assess_fidelity, companion_summaries, error_summary, predicted_exit_metrics,
    rank_groups, rollout_episode)

ROOT = Path(__file__).resolve().parents[1]
CENTRAL = ROOT / "runs/sign_content_comparison"
DISTRIBUTIONS = ROOT / "runs/spawn_distribution_comparison"
DEFAULT_CHECKPOINT = ROOT / "runs/collection_v2/models_zs4aug_scalegate_s42/checkpoint_it20000.pt"
DEFAULT_OUTPUT = ROOT / "runs/wm_abm_fidelity/summary.json"
ARMS = ("static_nearest", "balanced", "rule", "wm_dynamic", "reverse8")


def _paths(scenario, seed):
    if scenario == "central":
        base = CENTRAL
        reverse = base / f"exploratory_reverse/balanced8_nearest_s{seed}.npz"
    else:
        base = DISTRIBUTIONS / scenario
        reverse = base / f"reverse8/schemes/fork_s{seed}.npz"
    return {
        "static_nearest": base / f"schemes/static_nearest_s{seed}.npz",
        "balanced": base / f"schemes/balanced_s{seed}.npz",
        "rule": base / f"schemes/rule_s{seed}.npz",
        "wm_dynamic": base / f"schemes/wm_dynamic_s{seed}.npz",
        "reverse8": reverse,
    }


def discover_records(scenarios, seeds):
    rows = []
    for scenario in scenarios:
        for seed in seeds:
            for arm, path in _paths(scenario, seed).items():
                if not path.is_file():
                    raise FileNotFoundError(path)
                rows.append({"scenario": scenario, "seed": seed, "arm": arm,
                             "npz": str(path.resolve())})
    return rows


def _diagnostics(pred, truth):
    n = len(truth["queue"])
    pred_exits = pred["cumulative_exits"][:n]
    truth_exits = truth["cumulative_exits"]
    pred_curve = pred_exits.sum(axis=1)
    truth_curve = truth_exits.sum(axis=1)
    pred_queue = pred["queue"][:n]
    truth_queue = truth["queue"]
    out = {
        "aligned_frames": n,
        "curve_rmse": float(np.sqrt(((pred_curve - truth_curve) ** 2).mean())),
        "curve_bias": float((pred_curve - truth_curve).mean()),
        "queue_curve_rmse": float(np.sqrt(((pred_queue - truth_queue) ** 2).mean())),
    }
    for horizon in (10, 20, 40):
        actual_steps = min(horizon, n - 1)
        h = actual_steps + 1
        out[f"h{horizon}"] = {
            "requested_steps": horizon, "actual_steps": actual_steps,
            "frames": h, "truncated": actual_steps < horizon,
            "curve_rmse": float(np.sqrt(((pred_curve[:h] - truth_curve[:h]) ** 2).mean())),
            "queue_rmse": float(np.sqrt(((pred_queue[:h] - truth_queue[:h]) ** 2).mean())),
            "pred_people": float(pred_curve[h - 1]),
            "truth_people": float(truth_curve[h - 1]),
        }
    return out


def _finite_metrics(metrics):
    for key, value in metrics.items():
        if key in ("final_people", "final_ratio", "max_queue_people", "exit_hhi"):
            if not np.isfinite(value):
                return False
    return bool(np.isfinite(metrics["curve"]["evac_people"]).all())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--cohort-conservation", action="store_true")
    parser.add_argument("--episode-metric-head", default="")
    parser.add_argument("--scenarios", default="central,uniform,single_peak,dual_peak")
    parser.add_argument("--seeds", default="0,5,17,42,888")
    args = parser.parse_args()
    scenarios = [value for value in args.scenarios.split(",") if value.strip()]
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    if not scenarios or not seeds:
        raise SystemExit("scenarios/seeds 不能为空")
    checkpoint = Path(args.checkpoint).resolve()
    checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    wm = load_cell_wm(str(checkpoint))
    episode_head = None
    if args.episode_metric_head:
        episode_head, head_metadata = load_metric_artifact(args.episode_metric_head)
        if head_metadata["source_wm_sha256"] != checkpoint_sha256:
            raise SystemExit("episode指标头的源WM SHA与checkpoint不一致")
    rows = discover_records(scenarios, seeds)
    records, failures = [], []
    for index, row in enumerate(rows, 1):
        try:
            pred = rollout_episode(wm, row["npz"])
            raw_metrics = pred["metrics"]
            conservation = None
            if args.cohort_conservation:
                queue, throughput, conservation = apply_cohort_conservation(
                    pred["queue"], pred["throughput"], max_ped=500)
                pred = {"metrics": predicted_exit_metrics(queue, throughput, max_ped=500),
                        "queue": queue, "throughput": throughput,
                        "cumulative_exits": np.concatenate(
                            [np.zeros((1, queue.shape[1])), np.cumsum(throughput, axis=0)],
                            axis=0)}
            truth = abm_exit_metrics(row["npz"])
            if not _finite_metrics(pred["metrics"]):
                raise ValueError("nonfinite prediction")
            with np.load(row["npz"], allow_pickle=True) as data:
                n = int(data["length"][0])
                action_hash = hashlib.sha256(
                    np.asarray(data["actions"][0, :n]).tobytes()).hexdigest()
                if episode_head is not None:
                    feature, _ = episode_feature(
                        wm, data, 0, 500, 150, True,
                        include_aux=episode_head.input_dim > 129)
                    head_prediction = episode_head_prediction(
                        episode_head, feature, max_ped=500, horizon_macros=150,
                        scenario=row["scenario"])
            record = dict(row, pred=pred["metrics"], truth=truth["metrics"],
                          diagnostics=_diagnostics(pred, truth),
                          action_sha256=action_hash,
                          pred_raw=raw_metrics if args.cohort_conservation else None,
                          conservation=conservation)
            if episode_head is not None:
                record["episode_head_pred"] = head_prediction
            records.append(record)
            print("WM_ABM", index, len(rows), row["scenario"], row["seed"], row["arm"],
                  "predN", round(record["pred"]["final_people"], 2),
                  "trueN", round(record["truth"]["final_people"], 2), flush=True)
        except Exception as error:
            failures.append(dict(row, error=f"{type(error).__name__}: {error}"))
            print("WM_ABM_ERROR", row, repr(error), flush=True)
    scenario_summaries = {}
    rank_details = None
    overall = None
    if not failures:
        rank_details = rank_groups(records)
        for scenario in scenarios:
            selected = [row for row in records if row["scenario"] == scenario]
            scenario_summaries[scenario] = {
                "ranking": rank_details["by_scenario"][scenario],
                "errors": error_summary(selected),
            }
        overall = {"ranking": rank_details["overall"], "errors": error_summary(records)}
    assessment = assess_fidelity({"scenarios": scenario_summaries}) \
        if scenario_summaries else {"overall_gate_pass": False,
                                    "new_distributions_gate_pass": False}
    output = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "protocol": {"scenarios": scenarios, "seeds": seeds, "arms": list(ARMS),
                     "max_pedestrians": 500, "macro_seconds": 6,
                     "rollout": "true t0 + actual joint actions; closed-loop dynamics",
                     "cohort_conservation": bool(args.cohort_conservation),
                     "central_reverse_source": "exploratory_reverse fixed fork@balanced>static_nearest>8",
                     "rank_group": "same scenario and seed; five arms"},
        "requested_episodes": len(rows), "completed_episodes": len(records),
        "failures": failures, "records": records,
        "rank_details": rank_details, "scenarios": scenario_summaries,
        "overall": overall, "assessment": assessment,
    }
    if episode_head is not None:
        output["protocol"]["episode_metric_head"] = {
            "path": str(Path(args.episode_metric_head).resolve()),
            "source_wm_sha256": head_metadata["source_wm_sha256"],
            "train_data_sha256": head_metadata["train_data_sha256"],
            "role": "companion_only_not_full_dynamics",
        }
        output.update(companion_summaries(records, scenarios))
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, ensure_ascii=False, indent=1, allow_nan=False))
    print("FIDELITY_ASSESSMENT", json.dumps(assessment, ensure_ascii=False), flush=True)
    print("FIDELITY_DONE", path, flush=True)


if __name__ == "__main__":
    main()
