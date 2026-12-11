"""汇总服从率行为继承的五种子结果与配对置信区间。"""
from __future__ import annotations

import argparse
import json
import math
import statistics

SEEDS = (0, 5, 17, 42, 888)
T95_DF4 = 2.571


def _finite(value, name):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} 不是有限数")
    return value


def _stats(values):
    values = [float(v) for v in values]
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    half = T95_DF4 * sd / math.sqrt(len(values))
    return {"n": len(values), "mean": mean, "median": statistics.median(values),
            "sd": sd, "ci95": [mean - half, mean + half]}


def _source_key(path):
    path = str(path).replace("\\", "/")
    marker = "runs/ch3_current/"
    return path[path.index(marker):] if marker in path else path


def _pair_key(record):
    return (str(record["layout"]), str(record["arm"]),
            int(record["e"]), int(record["replica"]))


def _pair_index(records):
    out = {}
    for record in records:
        key = _pair_key(record)
        if key in out:
            raise ValueError(f"配对键重复: {key}")
        out[key] = record
    return out


def _pair_gap(record, base_key, ideal_key):
    base = _finite(record[base_key], "配对基准疏散量")
    ideal = _finite(record[ideal_key], "配对理想疏散量")
    if abs(ideal) <= 1e-9:
        raise ValueError("理想服从疏散量为 0，无法计算配对 gap")
    return (ideal - base) / ideal


def _close(actual, expected, tol=1e-9):
    return math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=tol)


def summarize(sim: dict, wm_by_seed: dict, horizon: int = 9) -> dict:
    if set(wm_by_seed) != set(SEEDS):
        raise ValueError(f"主要结论需要种子 {SEEDS}，实际为 {sorted(wm_by_seed)}")
    if int(sim.get("horizon_macro_steps", -1)) != horizon:
        raise ValueError("sim 与 WM 的评测视野不一致")
    pairs = sim.get("pairs", [])
    if len(pairs) < 5 or not all(p.get("actions_exact_match") is True for p in pairs):
        raise ValueError("sim gap 缺少至少 5 组动作逐位一致的配对")
    sim_pairs = _pair_index(pairs)
    sim_pair_gaps = {key: _pair_gap(record, "evac_c0.6", "evac_c1.0")
                     for key, record in sim_pairs.items()}
    for key, record in sim_pairs.items():
        if "gap_ideal_vs_060" in record and not _close(
                record["gap_ideal_vs_060"], sim_pair_gaps[key]):
            raise ValueError(f"sim 配对 gap 与原始疏散量不一致: {key}")
    sim_ideal = sum(_finite(r["evac_c1.0"], "sim 理想疏散量") for r in sim_pairs.values())
    sim_base = sum(_finite(r["evac_c0.6"], "sim 基准疏散量") for r in sim_pairs.values())
    if abs(sim_ideal) <= 1e-9:
        raise ValueError("sim 理想疏散总量为 0，无法计算 pooled gap")
    sim_gap = (sim_ideal - sim_base) / sim_ideal
    sim_paired_mean = statistics.mean(sim_pair_gaps.values())
    summary = sim.get("summary", {})
    if (int(summary.get("n_pairs", -1)) != len(sim_pairs)
            or int(summary.get("n_valid_gap", -1)) != len(sim_pairs)
            or not _close(summary.get("mean", float("nan")), sim_paired_mean)
            or not _close(summary.get("pooled_mean", float("nan")), sim_gap)):
        raise ValueError("sim 聚合计数或均值与逐配对重算不一致")
    sim_source = _source_key(sim["sources"]["c0.8"])
    rows = []
    for seed in SEEDS:
        entry = wm_by_seed[seed]["cells"]["c0.8"]
        if int(entry.get("horizon_macro_steps", -1)) != horizon:
            raise ValueError(f"seed {seed} 的 WM 与 sim 评测视野不一致")
        if _source_key(entry.get("source_npz", "")) != sim_source:
            raise ValueError(f"seed {seed} 的 WM 与 sim 数据源不一致")
        wm_pairs = _pair_index(entry.get("per_episode", []))
        if set(wm_pairs) != set(sim_pairs):
            raise ValueError(f"seed {seed} 的 WM 与 sim 配对身份不一致")
        pair_ratios, ideals, errors = [], [], []
        ideal_total = base_total = zero_denominators = 0
        for key in sim_pairs:
            record = wm_pairs[key]
            sweep = record.get("sweep", {})
            for level in ("0.4", "0.6", "0.8", "1.0"):
                _finite(sweep.get(level), f"seed {seed} 服从率 {level}")
            ideal = sweep["1.0"]
            base = sweep["0.6"]
            ideals.append(ideal)
            ideal_total += ideal
            base_total += base
            if abs(ideal) <= 1e-9:
                zero_denominators += 1
            else:
                pair_ratios.append((ideal - base) / ideal)
            pred = _finite(record["pred"], "WM 预测")
            truth = _finite(record["truth"], "仿真真值")
            errors.append(pred - truth)
        if abs(ideal_total) <= 1e-9:
            raise ValueError(f"seed {seed} 的 WM 理想疏散总量为 0")
        wm_gap = (ideal_total - base_total) / ideal_total
        if not _close(entry["wm_gap_ideal_vs_060"], wm_gap, 1e-6):
            raise ValueError(f"seed {seed} 的 WM pooled gap 与逐配对重算不一致")
        paired_mean = statistics.mean(pair_ratios) if pair_ratios else None
        if ("wm_gap_paired_mean" in entry and paired_mean is not None
                and not _close(entry["wm_gap_paired_mean"], paired_mean, 1e-6)):
            raise ValueError(f"seed {seed} 的 WM 聚合诊断与逐配对重算不一致")
        diagnostics = {
            "paired_ratio_mean": paired_mean,
            "paired_ratio_median": (statistics.median(pair_ratios)
                                    if pair_ratios else None),
            "nonpositive_ideal_predictions": sum(v <= 0 for v in ideals),
            "near_zero_ideal_predictions": sum(abs(v) < 1.0 for v in ideals),
            "min_ideal_prediction": min(ideals),
            "zero_denominator_pairs_excluded": zero_denominators,
        }
        bias = statistics.mean(errors)
        rmse = math.sqrt(statistics.mean([e * e for e in errors]))
        if not _close(entry["bias"], bias, 1e-6) or not _close(entry["rmse"], rmse, 1e-6):
            raise ValueError(f"seed {seed} 的聚合 bias/RMSE 与逐配对重算不一致")
        rows.append({"seed": seed, "n_pairs": len(sim_pairs),
                     "sim_gap": sim_gap, "wm_gap": wm_gap,
                     "paired_diff": wm_gap - sim_gap, "bias": bias,
                     "abs_bias": abs(bias), "rmse": rmse,
                     "diagnostics": diagnostics})
    return {"horizon_macro_steps": horizon, "horizon_sim_s": horizon * 6,
            "seeds": list(SEEDS), "sim_gap": sim_gap,
            "estimand": "(sum x1.0 - sum x0.6) / sum x1.0 on both sides",
            "paired_diff_definition": "WM gap - sim gap; positive means WM overestimates the compliance effect",
            "diagnostics_definition": "per-pair ratios are diagnostics only; negative and near-zero predictions can destabilize them",
            "per_seed": rows,
            "summary": {key: _stats([r[key] for r in rows])
                        for key in ("wm_gap", "paired_diff", "abs_bias", "rmse")}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True)
    ap.add_argument("--wm", required=True, action="append", metavar="SEED=PATH")
    ap.add_argument("--horizon", type=int, default=9)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.sim, encoding="utf-8") as f:
        sim = json.load(f)
    paths = {}
    for spec in a.wm:
        seed, path = spec.split("=", 1)
        paths[int(seed)] = path
    wm = {}
    for seed, path in paths.items():
        with open(path, encoding="utf-8") as f:
            wm[seed] = json.load(f)
    result = summarize(sim, wm, horizon=a.horizon)
    result["inputs"] = {"sim": a.sim, "wm": paths}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1, allow_nan=False)
    print("WM gap %.4f, paired diff %.4f, 95%% CI %s"
          % (result["summary"]["wm_gap"]["mean"],
             result["summary"]["paired_diff"]["mean"],
             result["summary"]["paired_diff"]["ci95"]))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
