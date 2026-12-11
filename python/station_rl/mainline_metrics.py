"""布局条件化主线的五种子统计与证据聚合。"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

SEEDS = (0, 5, 17, 42, 888)
CELLS = ("train", "P", "L_geom", "L_scale", "LP")
T95_DF4 = 2.7764451051977987


def _finite(value, name):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} 不是有限数")
    return value


def seed_stats(values):
    values = list(values)
    if len(values) != len(SEEDS):
        raise ValueError(f"主要结论需要 {len(SEEDS)} 个种子，实际 {len(values)} 个")
    values = [_finite(v, "种子指标") for v in values]
    mean = statistics.mean(values)
    sd = statistics.stdev(values)
    half = T95_DF4 * sd / math.sqrt(len(values))
    return {"n": len(values), "mean": mean, "median": statistics.median(values),
            "sd": sd, "ci95": [mean - half, mean + half]}


def conservative_cell_metrics(metrics, alpha=0.25):
    """只读重算保守充分门，保留原始误差且不允许放宽 alpha。"""
    alpha = _finite(alpha, "保守 alpha")
    if alpha <= 0 or alpha > 0.25:
        raise ValueError("保守充分门 alpha 必须在 (0, 0.25] 内")
    if not metrics.get("per_h"):
        raise ValueError("保守口径需要逐 h 原始误差")
    result = dict(metrics)

    def convert(rows):
        converted = []
        for row in rows:
            ok = row["cum_mse"] < alpha * max(row["cum_var"], 1e-12)
            converted.append(dict(row, alpha=alpha, noise_floor=None, ok=ok))
        return converted

    def prefix(rows):
        return sum(1 for _ in __import__("itertools").takewhile(
            lambda row: row["ok"], rows))

    result["per_h"] = convert(metrics["per_h"])
    result["h_star"] = prefix(result["per_h"])
    result["evaluation_alpha"] = alpha
    result["evaluation_protocol"] = "fixed_conservative_lower_bound"
    if metrics.get("exit_per_h") is not None:
        result["exit_per_h"] = convert(metrics["exit_per_h"])
        result["h_star_exit"] = prefix(result["exit_per_h"])
    return result


def _aggregate_horizons(rows_by_seed, cell, source, exit_readout=False):
    if all(rows is None for rows in rows_by_seed):
        return None
    if any(rows is None for rows in rows_by_seed):
        raise ValueError(f"{cell} 的 {source} 缺少五种子的多步记录")
    horizons = [tuple(int(row["h"]) for row in rows) for rows in rows_by_seed]
    if not horizons[0] or any(items != horizons[0] for items in horizons[1:]):
        raise ValueError(f"{cell} 的 {source} 多步视界不一致")
    result = []
    for index, h in enumerate(horizons[0]):
        rows = [items[index] for items in rows_by_seed]
        mse = [_finite(row["cum_mse"], f"{cell} {source} cum_mse") for row in rows]
        var = [_finite(row["cum_var"], f"{cell} {source} cum_var") for row in rows]
        relative = [m / max(v, 1e-12) for m, v in zip(mse, var)]
        item = {"h": h, "cum_mse": mse, "cum_mse_stats": seed_stats(mse),
                "cum_var": var, "relative_mse": relative,
                "relative_mse_stats": seed_stats(relative)}
        if exit_readout:
            rho = [_finite(row["rho_all"], f"{cell} exit rho_all") for row in rows]
            item["rho_all"] = rho
            item["rho_all_stats"] = seed_stats(rho)
        result.append(item)
    return result


def aggregate_models(models_dir, prefix):
    models_dir = Path(models_dir)
    cells_seen = None
    flags_seen = None
    per_cell = {}
    horizon_rows = {}
    failures = []
    for seed in SEEDS:
        path = models_dir / f"{prefix}{seed}" / "metrics.json"
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        flags = payload.get("flags", {})
        if flags_seen is None:
            flags_seen = flags
        elif flags != flags_seen:
            raise ValueError(f"seed {seed} 的模型配置与其它种子不一致")
        cells = payload.get("per_cell", {})
        unknown = set(cells) - set(CELLS)
        if unknown:
            raise ValueError(f"独立案例或未知评估格不得进入未见布局统计: {sorted(unknown)}")
        if cells_seen is None:
            cells_seen = set(cells)
        elif set(cells) != cells_seen:
            raise ValueError(f"seed {seed} 的评估格集合与其它种子不一致")
        for cell, metrics in cells.items():
            row = per_cell.setdefault(cell, {})
            for key in ("h_star", "inv_acc", "action_sensitivity",
                        "value_mse", "value_var"):
                row.setdefault(key, []).append(
                    _finite(metrics[key], f"seed {seed} {cell} {key}"))
            for key in ("h_star_exit", "exit_rho_final"):
                if key in metrics:
                    row.setdefault(key, []).append(
                        _finite(metrics[key], f"seed {seed} {cell} {key}"))
            horizons = horizon_rows.setdefault(cell, {})
            for key in ("per_h", "exit_per_h"):
                horizons.setdefault(key, []).append(metrics.get(key))
            if int(metrics["h_star"]) < 5:
                failures.append({"seed": seed, "cell": cell,
                                 "h_star": int(metrics["h_star"]),
                                 "reason": "H*<5"})
            if "h_star_exit" in metrics and int(metrics["h_star_exit"]) < 5:
                failures.append({"seed": seed, "cell": cell,
                                 "h_star_exit": int(metrics["h_star_exit"]),
                                 "reason": "H*_exit<5"})
    for cell, metrics in per_cell.items():
        for key in ("h_star", "inv_acc", "action_sensitivity",
                    "h_star_exit", "exit_rho_final"):
            if key in metrics:
                metrics[key + "_stats"] = seed_stats(metrics[key])
        reward = _aggregate_horizons(
            horizon_rows[cell]["per_h"], cell, "per_h")
        if reward is not None:
            metrics["reward_per_h"] = reward
        exits = _aggregate_horizons(
            horizon_rows[cell]["exit_per_h"], cell, "exit_per_h", exit_readout=True)
        if exits is not None:
            metrics["exit_per_h"] = exits
    return {"scope": "layout_conditioned_mainline", "source_dir": str(models_dir),
            "model_prefix": prefix, "seeds": list(SEEDS),
            "model_flags": flags_seen, "per_cell": per_cell,
            "failures": failures}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--prefix", default="wm_m4_s")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    result = aggregate_models(a.models_dir, a.prefix)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1, allow_nan=False)
    for cell, metrics in result["per_cell"].items():
        print("%s H*=%s" % (cell, metrics["h_star_stats"]))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
