"""少量标识改向的模型/Godot 反事实对照，不做策略搜索或优劣判定。"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
from pathlib import Path

import numpy as np

from station_rl.mainline_metrics import SEEDS, seed_stats
from station_rl.train_cell_wm import build_cf_groups, load_cells_data
from station_rl.wm_counterfactual import _cells, imagine, load_cell_wm

PAIRS = (("conc@2", "conc@6"),
         ("conc@6", "random"),
         ("conc@2", "static_nearest"))


def _finite(value, name):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} 不是有限数")
    return value


def direction_metrics(pred_a, pred_b, truth_a, truth_b):
    pred_a = _finite(pred_a, "模型 A")
    pred_b = _finite(pred_b, "模型 B")
    truth_a = _finite(truth_a, "真值 A")
    truth_b = _finite(truth_b, "真值 B")
    delta_pred = pred_b - pred_a
    delta_true = truth_b - truth_a
    tolerance = 1e-6 * max(1.0, abs(truth_a), abs(truth_b))
    if abs(delta_true) <= tolerance:
        return {"delta_pred": delta_pred, "delta_true": delta_true,
                "status": "indeterminate", "direction_match": None}
    match = bool(np.sign(delta_pred) == np.sign(delta_true))
    return {"delta_pred": delta_pred, "delta_true": delta_true,
            "status": "match" if match else "mismatch",
            "direction_match": match}


def evaluate_npz(wm, npz_path, horizon=9, max_groups_per_pair=3):
    result = evaluate_npzs(wm, [npz_path], horizon, max_groups_per_pair)
    result["source_npz"] = npz_path
    return result


def evaluate_npzs(wm, npz_paths, horizon=9, max_groups_per_pair=3):
    geo = bool(getattr(wm, "geo_feat", False))
    groups = {}
    with contextlib.ExitStack() as stack:
        max_ped = None
        for path in npz_paths:
            data = load_cells_data(path, k=horizon)
            raw = stack.enter_context(np.load(path, allow_pickle=True))
            current_max_ped = float(data.get("meta", {}).get("config", {}).get(
                "max_pedestrians", 1000.0))
            if max_ped is None:
                max_ped = current_max_ped
            elif max_ped != current_max_ped:
                raise ValueError("不同 NPZ 的 max_pedestrians 不一致")
            for group in build_cf_groups(data):
                episodes = [data["sel"][row] for row in group]
                if not episodes:
                    continue
                ep0 = episodes[0]
                group_id = str(raw["replica_group_per_episode"][ep0])
                key = (str(raw["layout_file_per_episode"][ep0]),
                       int(group_id.split("|")[-1]),
                       int(raw["replica_idx_per_episode"][ep0]))
                groups.setdefault(key, []).extend(
                    (path, data, raw, ep) for ep in episodes)
        rows = []
        seen_layouts = set()
        for (layout, e, replica), entries in groups.items():
            arms = [str(raw["arm_per_episode"][ep]) for _, _, raw, ep in entries]
            for arm_a, arm_b in PAIRS:
                if arm_a not in arms or arm_b not in arms or layout in seen_layouts:
                    continue
                pair_name = f"{arm_a}::{arm_b}"
                if sum(row["pair"] == pair_name for row in rows) >= max_groups_per_pair:
                    continue
                seen_layouts.add(layout)
                ref_data, ref_raw, ref_ep = entries[0][1:]
                initial = ref_data["npz"]["cells_raster"][ref_ep, 0]
                for _, data, raw, ep in entries[1:]:
                    if not np.array_equal(initial, data["npz"]["cells_raster"][ep, 0]):
                        raise ValueError("反事实组的初始状态不一致")
                path_a, data_a, raw_a, ep_a = next(
                    (path, data, raw, ep) for path, data, raw, ep in entries
                    if str(raw["arm_per_episode"][ep]) == arm_a)
                path_b, data_b, raw_b, ep_b = next(
                    (path, data, raw, ep) for path, data, raw, ep in entries
                    if str(raw["arm_per_episode"][ep]) == arm_b)
                li = int(ref_raw["layout_idx"][ref_ep])
                cells0 = _cells(ref_raw, ref_ep, 0, li=li)
                pred = []
                truth = []
                for data, raw, ep in ((data_a, raw_a, ep_a), (data_b, raw_b, ep_b)):
                    actions = np.asarray(raw["actions"][ep][:horizon])
                    estimate, _, _ = imagine(wm, cells0, actions, horizon,
                                             geo=geo, readout="throughput")
                    pred.append(float(estimate) * max_ped)
                    truth.append(float(data["npz"]["cells_exits"][ep, 1:horizon + 1, :, 5].sum())
                                 * max_ped)
                rows.append({"pair": pair_name, "layout": layout,
                             "e": e, "replica": replica,
                             "horizon": horizon, "initial_state_equal": True,
                             "replica_key": "%s|%s|%s|%d|%d" % (
                                 Path(path_a).name, Path(path_b).name,
                                 layout, e, replica),
                             "pred_a": pred[0], "pred_b": pred[1],
                             "truth_a": truth[0], "truth_b": truth[1],
                             "actions_a": raw_a["actions"][ep_a, :horizon].tolist(),
                             "actions_b": raw_b["actions"][ep_b, :horizon].tolist(),
                             **direction_metrics(pred[0], pred[1], truth[0], truth[1])})
    return {"horizon_macro_steps": horizon, "horizon_sim_s": horizon * 6,
            "source_npz": list(npz_paths), "pairs": rows}


def aggregate_seed_results(results_by_seed):
    if set(results_by_seed) != set(SEEDS):
        raise ValueError("反事实聚合需要 0,5,17,42,888 五种子")
    identities = None
    merged = {}
    sources = set()
    for seed in SEEDS:
        result = results_by_seed[seed]
        rows = result["pairs"]
        for row in rows:
            if not row.get("replica_key") or "horizon" not in row:
                raise ValueError(f"seed {seed} 的反事实记录缺少 replica 身份或视界")
        keys = {(r["pair"], r["layout"], r["e"], r["replica"]) for r in rows}
        if identities is None:
            identities = keys
        elif keys != identities:
            raise ValueError(f"seed {seed} 的反事实配对身份不一致")
        raw_sources = result.get("source_npz") or []
        if isinstance(raw_sources, str):
            raw_sources = [raw_sources]
        sources.update(str(value) for value in raw_sources)
        for row in rows:
            key = (row["pair"], row["layout"], row["e"], row["replica"])
            merged.setdefault(key, []).append((seed, row))
    pairs, failures = [], []
    for key, rows in merged.items():
        replica_keys = {row["replica_key"] for _, row in rows}
        horizons = {row["horizon"] for _, row in rows}
        if len(replica_keys) != 1 or len(horizons) != 1:
            raise ValueError(f"反事实 {key[0]} 的 replica 身份或视界在种子间不一致")
        initial_equal = all(row.get("initial_state_equal") is True
                            for _, row in rows)
        valid = [row for _, row in rows if row["direction_match"] is not None]
        match_values = [float(row["direction_match"]) for row in valid]
        match_stats = {"n": len(valid),
                       "mean": float(np.mean(match_values)) if valid else None,
                       "ci95": None}
        if len(valid) == len(SEEDS):
            match_stats = seed_stats(match_values)
        failures.extend({"seed": seed, "pair": key[0], "layout": key[1],
                         "reason": "direction mismatch"}
                        for seed, row in rows
                        if row["direction_match"] is False)
        pairs.append({"pair": key[0], "layout": key[1], "e": key[2],
                      "replica": key[3], "horizon": horizons.pop(),
                      "replica_key": replica_keys.pop(),
                      "initial_state_equal": initial_equal,
                      "n_valid": len(valid),
                      "indeterminate": len(rows) - len(valid),
                      "direction_match_stats": match_stats,
                      "delta_pred_stats": seed_stats([row["delta_pred"] for _, row in rows]),
                      "delta_true_stats": seed_stats([row["delta_true"] for _, row in rows])})
    pairs.sort(key=lambda row: (row["pair"], row["layout"], row["e"], row["replica"]))
    return {"seeds": list(SEEDS), "pairs": pairs, "failures": failures,
            "sources": sorted(sources)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", default="")
    ap.add_argument("--npz", required=False, action="append", default=[])
    ap.add_argument("--horizon", type=int, default=9)
    ap.add_argument("--max-groups-per-pair", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--aggregate-from", default="",
                    help="五种子逐种子 JSON 的格式串(含 {seed})；提供后只聚合不跑模型")
    a = ap.parse_args()
    if a.aggregate_from:
        results = {}
        for seed in SEEDS:
            with open(a.aggregate_from.format(seed=seed), encoding="utf-8") as f:
                results[seed] = json.load(f)
        result = aggregate_seed_results(results)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1, allow_nan=False)
        print("aggregated %d pairs from %s -> %s"
              % (len(result["pairs"]), a.aggregate_from, a.out))
        return
    wm = load_cell_wm(a.wm)
    wm.eval()
    result = evaluate_npzs(wm, a.npz, a.horizon, a.max_groups_per_pair)
    if len(a.npz) == 1:
        result["source_npz"] = a.npz[0]
    result["wm"] = a.wm
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1, allow_nan=False)
    for row in result["pairs"]:
        print("%s %s: %s" % (row["pair"], row["layout"], row["status"]))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
