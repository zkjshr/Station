"""世界模型与ABM在相同初始状态/动作下的episode级保真度。"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from station_rl.cell_state import unpack_cells
from station_rl.cell_world_model import build_batch, wm_step
from station_rl.hongqiao_design import _wm_training_max_ped, episode_metrics


def _threshold(cumulative, fraction, max_ped, macro_seconds, horizon_s):
    indices = np.flatnonzero(cumulative >= fraction * max_ped)
    reached = bool(len(indices))
    return (int(indices[0] * macro_seconds) if reached else f">{int(horizon_s)}s",
            reached)


def predicted_exit_metrics(queue, throughput, max_ped=500, macro_seconds=6):
    queue = np.asarray(queue, dtype=np.float64)
    throughput = np.asarray(throughput, dtype=np.float64)
    if queue.ndim != 2 or throughput.ndim != 2 \
            or queue.shape[0] != throughput.shape[0] + 1 \
            or queue.shape[1] != throughput.shape[1]:
        raise ValueError("queue/throughput 形状必须为[T+1,E]和[T,E]")
    cumulative_exits = np.concatenate(
        [np.zeros((1, queue.shape[1])), np.cumsum(throughput, axis=0)], axis=0)
    cumulative = cumulative_exits.sum(axis=1)
    horizon_s = len(throughput) * macro_seconds
    times = {}
    for fraction in (0.5, 0.8, 0.9):
        time, reached = _threshold(cumulative, fraction, max_ped,
                                   macro_seconds, horizon_s)
        label = int(fraction * 100)
        times[f"time_to_{label}"] = time
        times[f"reached_{label}"] = reached
    final = float(cumulative[-1])
    final_exits = cumulative_exits[-1]
    negative = queue < -1e-6
    return {
        "final_people": final,
        "final_ratio": float(final / max_ped),
        **times,
        "max_queue_people": float(queue.max()),
        "exit_hhi": (float(((final_exits / final) ** 2).sum()) if final > 0 else 0.0),
        "physical_violations": {
            "negative_queue": bool(negative.any()),
            "negative_queue_fraction": float(negative.mean()),
            "max_negative_queue_people": float(max(-queue.min(), 0.0)),
            "overevac_people": float(max(final - max_ped, 0.0)),
        },
        "curve": {
            "time_s": (np.arange(len(cumulative)) * macro_seconds).tolist(),
            "evac_people": cumulative.tolist(),
        },
    }


def _initial_cells(data, episode):
    return unpack_cells(
        data["cells_raster"][episode, 0], data["cells_exits"][episode, 0],
        data["cells_signs"][episode, 0], data["cells_static_exit_mask"][0],
        data["cells_static_sign_mask"][0], data["cells_static_grid"][0],
        data["cells_static_connect"][0], data["actions"][episode, 0])


@torch.no_grad()
def rollout_episode(wm, npz, episode=0, max_ped=500):
    if isinstance(npz, (str, Path)):
        with np.load(npz, allow_pickle=True) as data:
            return rollout_episode(wm, data, episode, max_ped)
    data = npz
    n = int(data["length"][episode])
    if n <= 0:
        raise ValueError("episode length 必须为正")
    actions = np.asarray(data["actions"][episode, :n], dtype=np.int64)
    cells0 = _initial_cells(data, episode)
    training_max_ped = _wm_training_max_ped(wm)
    cells0 = dict(cells0)
    cells0["exits"] = np.asarray(cells0["exits"], dtype=np.float32).copy()
    cells0["exits"][:, [3, 5]] *= np.float32(max_ped / training_max_ped)
    geo = bool(getattr(wm, "geo_feat", False))
    wm.set_scale(float(max_ped))
    state, _ = build_batch([cells0], [actions[0]], geo=geo)
    z = wm.encode_state(state)
    queues = [np.asarray(cells0["exits"][:, 3], dtype=np.float64)]
    throughputs = []
    queue_service = None
    remaining_service = None
    if getattr(wm, "cohort_dynamics", False):
        remaining_service = torch.tensor(float(max_ped) / training_max_ped,
                                         dtype=z.dtype, device=z.device).reshape(1)
    for action in actions:
        _, ctx = build_batch([cells0], [action], geo=geo)
        c, h_nodes = wm.encode_ctx(ctx)
        cohort_state = None
        if wm.cohort_dynamics:
            fraction = float(remaining_service.item() * training_max_ped / max_ped)
            cohort_state = torch.tensor([[fraction, 1.0 - fraction]],
                                        dtype=z.dtype, device=z.device)
        z, _, _, _ = wm_step(wm, z, c, h_nodes, ctx, cohort_state=cohort_state)
        decoded = wm.decode_exits(z, h_nodes, ctx)
        if getattr(wm, "exit_arrivals", False):
            if queue_service is None:
                queue_service = torch.as_tensor(
                    cells0["exits"][:, 3], dtype=decoded.dtype,
                    device=decoded.device).reshape(1, -1)
            thr_service, queue_service = wm.service_step(
                queue_service, decoded[..., 1], ctx,
                remaining=remaining_service if wm.cohort_dynamics else None)
            if wm.cohort_dynamics:
                remaining_service = (remaining_service
                                     - thr_service.sum(dim=-1)).clamp(min=0.0)
            decoded = torch.stack([queue_service, thr_service], dim=-1)
        mask = np.asarray(ctx["exit_mask"], dtype=bool).reshape(-1)
        values = decoded.detach().cpu().numpy().reshape(len(mask), -1)
        queues.append(values[mask, 0] * training_max_ped)
        throughputs.append(values[mask, 1] * training_max_ped)
    queue = np.stack(queues)
    throughput = np.stack(throughputs)
    return {
        "metrics": predicted_exit_metrics(queue, throughput, max_ped=max_ped),
        "queue": queue,
        "throughput": throughput,
        "cumulative_exits": np.concatenate(
            [np.zeros((1, queue.shape[1])), np.cumsum(throughput, axis=0)], axis=0),
    }


def abm_exit_metrics(npz, episode=0, max_ped=500):
    if isinstance(npz, (str, Path)):
        with np.load(npz, allow_pickle=True) as data:
            return abm_exit_metrics(data, episode, max_ped)
    data = npz
    n = int(data["length"][episode])
    raster = data["cells_raster"][episode, :n + 1]
    exits = data["cells_exits"][episode, :n + 1]
    metrics = episode_metrics(raster, exits, max_ped=max_ped, macro_seconds=6)
    last = int(metrics["last_valid_index"])
    valid_exits = np.any(exits[..., 2] > 0.0, axis=0)
    real = np.asarray(exits[:last + 1, valid_exits], dtype=np.float64)
    for fraction in (50, 80, 90):
        metrics[f"reached_{fraction}"] = not str(metrics[f"time_to_{fraction}"]).startswith(">")
    return {
        "metrics": metrics,
        "queue": real[:, :, 3] * max_ped,
        "throughput": real[1:, :, 5] * max_ped,
        "cumulative_exits": real[:, :, 4] * max_ped,
    }


def _metric_value(metrics, key):
    if key.startswith("time_to_"):
        reached = metrics.get(f"reached_{key.rsplit('_', 1)[1]}",
                              not str(metrics[key]).startswith(">"))
        return float(metrics[key]) if reached else float("inf")
    return float(metrics[key])


def _rankdata(values):
    values = np.asarray(values, dtype=np.float64)
    ranks = np.empty(len(values), dtype=np.float64)
    for value in np.unique(values):
        indices = np.flatnonzero(values == value)
        order = np.argsort(values, kind="stable")
        sorted_indices = np.flatnonzero(np.isin(order, indices))
        ranks[indices] = float(sorted_indices.mean())
    return ranks


def _spearman(pred, truth):
    rp, rt = _rankdata(pred), _rankdata(truth)
    if len(rp) < 2 or np.all(rp == rp[0]) or np.all(rt == rt[0]):
        return None
    return float(np.corrcoef(rp, rt)[0, 1])


def _group_metric(rows, key):
    rows = sorted(rows, key=lambda row: row["arm"])
    pred = [_metric_value(row["pred"], key) for row in rows]
    truth = [_metric_value(row["truth"], key) for row in rows]
    correct = 0
    total = 0
    for i, j in combinations(range(len(rows)), 2):
        if truth[i] == truth[j]:
            continue
        true_delta = truth[i] - truth[j]
        total += 1
        if pred[i] != pred[j] and (pred[i] - pred[j]) * true_delta > 0:
            correct += 1
    reverse = key == "final_people"
    truth_best = max(truth) if reverse else min(truth)
    pred_best = max(pred) if reverse else min(pred)
    best_truth = {rows[i]["arm"] for i, value in enumerate(truth) if value == truth_best}
    best_pred = {rows[i]["arm"] for i, value in enumerate(pred) if value == pred_best}
    truth_worst = min(truth) if reverse else max(truth)
    pred_worst = min(pred) if reverse else max(pred)
    worst_truth = {rows[i]["arm"] for i, value in enumerate(truth) if value == truth_worst}
    worst_pred = {rows[i]["arm"] for i, value in enumerate(pred) if value == pred_worst}
    best_evaluable = len(best_truth) == 1 and (
        key != "time_to_90" or np.isfinite(truth_best))
    worst_evaluable = len(worst_truth) == 1
    out = {
        "spearman": _spearman(pred, truth),
        "pair_correct": correct,
        "pair_total": total,
        "pair_accuracy": float(correct / total) if total else None,
        "best_hit": bool(best_pred == best_truth and len(best_pred) == 1)
            if best_evaluable else None,
        "worst_hit": bool(worst_pred == worst_truth and len(worst_pred) == 1)
            if worst_evaluable else None,
        "best_truth": sorted(best_truth), "best_pred": sorted(best_pred),
        "worst_truth": sorted(worst_truth), "worst_pred": sorted(worst_pred),
    }
    if key == "time_to_90":
        out["censor_agreement"] = float(np.mean([
            bool(row["pred"]["reached_90"]) == bool(row["truth"]["reached_90"])
            for row in rows]))
    return out


def _aggregate_rank_groups(groups):
    out = {}
    for key in ("time_to_90", "max_queue_people", "final_people"):
        metrics = [group["metrics"][key] for group in groups]
        rhos = [metric["spearman"] for metric in metrics]
        correct = sum(metric["pair_correct"] for metric in metrics)
        total = sum(metric["pair_total"] for metric in metrics)
        best = [metric["best_hit"] for metric in metrics if metric["best_hit"] is not None]
        worst = [metric["worst_hit"] for metric in metrics if metric["worst_hit"] is not None]
        out[key] = {
            "groups": len(groups),
            "pair_correct": correct, "pair_total": total,
            "pair_accuracy": float(correct / total) if total else None,
            "median_spearman": float(np.median(rhos)) if all(rho is not None for rho in rhos) else None,
            "mean_spearman": float(np.mean(rhos)) if all(rho is not None for rho in rhos) else None,
            "best_hit_rate": float(np.mean(best)) if best else None,
            "best_n": len(best),
            "worst_hit_rate": float(np.mean(worst)) if worst else None,
            "worst_n": len(worst),
        }
        if key == "time_to_90":
            out[key]["censor_agreement"] = float(np.mean(
                [metric["censor_agreement"] for metric in metrics]))
    return out


def rank_groups(records):
    grouped = defaultdict(list)
    for record in records:
        grouped[(record["scenario"], int(record["seed"]))].append(record)
    groups = []
    for (scenario, seed), rows in sorted(grouped.items()):
        if len(rows) != 5 or len({row["arm"] for row in rows}) != 5:
            raise ValueError(f"排序组必须恰好五策略: {scenario}/seed{seed}")
        groups.append({"scenario": scenario, "seed": seed, "metrics": {
            key: _group_metric(rows, key)
            for key in ("time_to_90", "max_queue_people", "final_people")}})
    by_scenario = {}
    for scenario in sorted({group["scenario"] for group in groups}):
        selected = [group for group in groups if group["scenario"] == scenario]
        by_scenario[scenario] = _aggregate_rank_groups(selected)
    return {"groups": groups, "by_scenario": by_scenario,
            "overall": _aggregate_rank_groups(groups)}


def _errors(pred, truth):
    pred, truth = np.asarray(pred, float), np.asarray(truth, float)
    if len(pred) == 0:
        return {"n": 0, "mae": None, "rmse": None, "bias": None,
                "relative_mae": None}
    delta = pred - truth
    denominator = float(np.abs(truth).sum())
    return {"n": len(pred), "mae": float(np.abs(delta).mean()),
            "rmse": float(np.sqrt((delta ** 2).mean())),
            "bias": float(delta.mean()),
            "relative_mae": float(np.abs(delta).sum() / denominator)
                if denominator > 0 else None}


def error_summary(records):
    out = {}
    for key in ("max_queue_people", "final_people"):
        out[key] = _errors([row["pred"][key] for row in records],
                           [row["truth"][key] for row in records])
    reached = [row for row in records
               if row["pred"]["reached_90"] and row["truth"]["reached_90"]]
    out["time_to_90"] = _errors(
        [row["pred"]["time_to_90"] for row in reached],
        [row["truth"]["time_to_90"] for row in reached])
    out["time_to_90"]["censor_agreement"] = float(np.mean([
        bool(row["pred"]["reached_90"]) == bool(row["truth"]["reached_90"])
        for row in records]))
    out["time_to_90"]["total_n"] = len(records)
    out["time_to_90"]["both_reached_n"] = len(reached)
    out["time_to_90"]["both_censored_n"] = sum(
        not row["pred"]["reached_90"] and not row["truth"]["reached_90"]
        for row in records)
    out["time_to_90"]["pred_censored_only_n"] = sum(
        not row["pred"]["reached_90"] and row["truth"]["reached_90"]
        for row in records)
    out["time_to_90"]["truth_censored_only_n"] = sum(
        row["pred"]["reached_90"] and not row["truth"]["reached_90"]
        for row in records)
    out["time_to_90"]["conditional_pooled_relative_mae"] = out["time_to_90"]["relative_mae"]
    for key in ("curve_rmse", "queue_curve_rmse"):
        values = [row["diagnostics"][key] for row in records
                  if key in row.get("diagnostics", {})]
        out[key] = float(np.mean(values)) if values else None
    return out


def assess_fidelity(summary):
    scenarios = {}
    for scenario, row in summary["scenarios"].items():
        ranking, errors = row["ranking"], row["errors"]
        gates = {
            "t90_pair": ranking["time_to_90"]["pair_accuracy"] is not None
                and ranking["time_to_90"]["pair_accuracy"] >= 0.8,
            "t90_spearman": ranking["time_to_90"]["median_spearman"] is not None
                and ranking["time_to_90"]["median_spearman"] >= 0.8,
            "queue_pair": ranking["max_queue_people"]["pair_accuracy"] is not None
                and ranking["max_queue_people"]["pair_accuracy"] >= 0.8,
            "queue_spearman": ranking["max_queue_people"]["median_spearman"] is not None
                and ranking["max_queue_people"]["median_spearman"] >= 0.8,
            "t90_censor": errors["time_to_90"]["censor_agreement"] >= 0.8,
            "t90_relative_mae": errors["time_to_90"]["relative_mae"] is not None
                and errors["time_to_90"]["relative_mae"] <= 0.20,
            "queue_relative_mae": errors["max_queue_people"]["relative_mae"] is not None
                and errors["max_queue_people"]["relative_mae"] <= 0.25,
            "final_relative_mae": errors["final_people"]["relative_mae"] is not None
                and errors["final_people"]["relative_mae"] <= 0.05,
        }
        scenarios[scenario] = {"gates": gates, "gate_pass": all(gates.values())}
    required = {"uniform", "single_peak", "dual_peak"}
    complete = required.issubset(summary["scenarios"]) and all(
        summary["scenarios"][name]["ranking"]["time_to_90"]["groups"] == 5
        for name in required) if required.issubset(summary["scenarios"]) else False
    new = [row["gate_pass"] for name, row in scenarios.items() if name in required]
    return {"scenarios": scenarios, "protocol_complete": complete,
            "overall_gate_pass": bool(complete and scenarios) and all(
                row["gate_pass"] for row in scenarios.values()),
            "new_distributions_gate_pass": bool(complete) and all(new)}


def apply_cohort_conservation(queue, throughput, max_ped=500):
    """有限单次 cohort 的非负队列、剩余人数约束和终止吸收状态。"""
    queue = np.asarray(queue, dtype=np.float64)
    throughput = np.asarray(throughput, dtype=np.float64)
    if queue.ndim != 2 or throughput.ndim != 2 \
            or queue.shape[0] != throughput.shape[0] + 1 \
            or queue.shape[1] != throughput.shape[1]:
        raise ValueError("queue/throughput 形状必须为[T+1,E]和[T,E]")
    if not np.isfinite(queue).all() or not np.isfinite(throughput).all():
        raise ValueError("守恒层拒绝非有限 queue/throughput")
    q, thr = queue.copy(), throughput.copy()
    q[0] = np.maximum(q[0], 0.0)
    evacuated = 0.0
    info = {"flow_rescaled_steps": 0, "queue_rescaled_steps": 0,
            "negative_queue_clipped_values": int((queue < 0).sum()),
            "negative_flow_clipped_values": int((throughput < 0).sum()),
            "stopped_step": None}
    for t in range(len(thr)):
        remaining = max(float(max_ped) - evacuated, 0.0)
        flow = np.maximum(throughput[t], 0.0)
        total = float(flow.sum())
        if total > remaining and total > 0:
            flow *= remaining / total
            info["flow_rescaled_steps"] += 1
        thr[t] = flow if remaining > 0 else 0.0
        evacuated += float(thr[t].sum())
        remaining_after = max(float(max_ped) - evacuated, 0.0)
        current = np.maximum(queue[t + 1], 0.0)
        queue_total = float(current.sum())
        if queue_total > remaining_after and queue_total > 0:
            current *= remaining_after / queue_total
            info["queue_rescaled_steps"] += 1
        q[t + 1] = current if remaining_after > 0 else 0.0
        if remaining_after <= 1e-9:
            info["stopped_step"] = t + 1
            thr[t + 1:] = 0.0
            q[t + 1:] = 0.0
            break
    info["final_people"] = evacuated
    return q, thr, info


def companion_summaries(records, scenarios):
    companion = [dict(row, pred=row["episode_head_pred"], diagnostics={})
                 for row in records]
    rank_details = rank_groups(companion)
    scenario_summaries = {}
    for scenario in scenarios:
        selected = [row for row in companion if row["scenario"] == scenario]
        scenario_summaries[scenario] = {
            "ranking": rank_details["by_scenario"][scenario],
            "errors": error_summary(selected),
        }
    overall = {"ranking": rank_details["overall"],
               "errors": error_summary(companion)}
    return {
        "episode_head_rank_details": rank_details,
        "episode_head_scenarios": scenario_summaries,
        "episode_head_overall": overall,
        "episode_head_assessment": assess_fidelity(
            {"scenarios": scenario_summaries}),
    }
