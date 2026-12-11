"""RP1 非均质性代价定量化(2026-09-27,研究点清单 docs/superpowers/plans/
2026-09-27-rp-nonhomogeneous-guidance.md)。

问题:总人数相同(spawn_mode=burst,t=0 全员在场)、空间出生分布不同时,
疏散读数退化多少?哪个 t=0 非均质度指标最能预测退化?

数据:v3cal regimes 集 = 8 底布局 × 3 regime(R1/R2/R4,hotspot_fraction
0.05/0.65/0.95)× 4 臂 × 3 副本 = 288 条。主 train 集(60 变体)作连续化
补充(--npz 换路径即可)。

口径(全部沿用既有约定,勿改):
- cells_exits [...,6] = x,z,width,queue_frac,evac_frac,throughput
  (test_cumulative_gate.py:23);capacity_metrics.episode_metrics 复用。
- 宏步 = action_repeat × 2 s = 6 s;length 掩码;queue/throughput 乘回
  max_pedestrians。
- 密度通道 = cells_raster[...,0,:,:] × _DENSITY_NORM(5.0);walkable =
  通道 4;统计只取 walkable > 0.8 的单元(AGENTS.md 坑 4)。
- 非均质度指标只用 t=0 帧(burst 出生,t=0 即出生分布)。

输出:逐 episode CSV + 汇总 JSON + stdout 摘要。产物目录默认
python/runs/rp1_nonhomogeneity/。
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys

import numpy as np

from .capacity_metrics import episode_metrics

DENSITY_NORM = 5.0
WALK_MIN = 0.8
DT_DEFAULT = 6.0            # action_repeat=3 × 2 s
MAX_PED_DEFAULT = 1000.0

# t=0 场非均质度指标(全部基于 walkable>0.8 单元的占用比例 p_i)
def field_metrics(dens: np.ndarray, walk: np.ndarray) -> dict:
    m = walk > WALK_MIN
    d = dens[m].astype(np.float64)
    if d.size < 4 or d.sum() <= 0:
        return {}
    tot = d.sum()
    p = d / tot
    # 归一化占用熵:1=完全均匀,越小越集中
    nz = p[p > 0]
    H = float(-(nz * np.log(nz)).sum() / np.log(nz.size))
    # Gini
    s = np.sort(d)
    n = s.size
    gini = float((2 * np.arange(1, n + 1) - n - 1).dot(s) / (n * s.sum()))
    # top-10% 单元占用占比
    k = max(1, int(round(0.10 * n)))
    top10 = float(np.sort(d)[-k:].sum() / tot)
    return {
        "occ_entropy": H,
        "gini": gini,
        "top10_share": top10,
        "max_cell_dens": float(d.max()),          # ped/m2
        "cv_dens": float(d.std() / max(d.mean(), 1e-9)),
        "n_walk_cells": int(n),
        "mean_dens_walk": float(d.mean()),
    }


def outcome_metrics(raster_ep: np.ndarray, exits_ep: np.ndarray,
                    n_macro: int, dt: float, max_ped: float) -> dict:
    """raster_ep [T,12,R,C],exits_ep [T,ne,6];只取有效宏步。"""
    ras = raster_ep[: n_macro + 1]                # +1:t=0 帧在 index 0
    dens = ras[:, 0].astype(np.float32) * DENSITY_NORM
    walk = ras[:, 4].astype(np.float32)
    m0 = walk[0] > WALK_MIN
    # 时序拥挤:逐宏步 walkable 单元平均密度,取峰值
    seq_mean = np.array([dens[t][walk[t] > WALK_MIN].mean()
                         if (walk[t] > WALK_MIN).any() else 0.0
                         for t in range(dens.shape[0])])
    peak_mean_dens = float(seq_mean.max())
    peak_max_cell = float(max(dens[t][walk[t] > WALK_MIN].max()
                              if (walk[t] > WALK_MIN).any() else 0.0
                              for t in range(dens.shape[0])))
    cap = episode_metrics(exits_ep, n_macro, dt, max_ped)
    return {
        # 注意:v3cal 训练采集是固定宏步截断(21 步=126 s),RSET 不可测;
        # evacuated = 截断时域内吞吐积分(F12 口径,人数)
        "horizon_s": n_macro * dt,
        "evacuated": cap["evacuated"],
        "utilization": cap["utilization"],
        "imbalance_frac": cap["imbalance_frac"],
        "peak_mean_dens": peak_mean_dens,
        "peak_max_cell_dens": peak_max_cell,
        "t0": field_metrics(dens[0], walk[0]),
    }


def _avg_ranks(x: np.ndarray) -> np.ndarray:
    """平均秩(并列取均值),避免全同值产生伪相关。"""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), float)
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 0.5
        i = j + 1
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    rx, ry = _avg_ranks(x), _avg_ranks(y)
    if np.ptp(rx) == 0 or np.ptp(ry) == 0:
        return float("nan")                       # 常数序列无秩信息
    rx = rx - rx.mean(); ry = ry - ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den > 0 else float("nan")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", default="runs/rp1_nonhomogeneity")
    ap.add_argument("--action-repeat", type=int, default=3)
    ap.add_argument("--max-ped", type=float, default=1000.0)
    a = ap.parse_args()
    dt = a.action_repeat * 2.0
    os.makedirs(a.out, exist_ok=True)

    print("loading", a.npz, flush=True)
    z = np.load(a.npz, allow_pickle=True)
    R, E = z["cells_raster"], z["cells_exits"]
    L = z["length"].astype(int)
    lf = z["layout_file_per_episode"].astype(str)
    arm = z["arm_per_episode"].astype(str)
    rep = z["replica_group_per_episode"].astype(str)
    n_ep = len(L)

    rows = []
    for i in range(n_ep):
        try:
            o = outcome_metrics(R[i], E[i], L[i], dt, a.max_ped)
        except Exception as exc:                              # noqa: BLE001
            print("skip ep %d: %s" % (i, exc), flush=True)
            continue
        fm = o.pop("t0")
        base_m = re.match(r"(layout_v\d+)_(R\w+)\.json", lf[i])
        base, regime = (base_m.group(1), base_m.group(2)) if base_m \
            else (lf[i], "NA")
        rows.append({"ep": i, "layout_file": lf[i], "base": base,
                     "regime": regime, "arm": arm[i], "replica": rep[i],
                     **{k: v for k, v in o.items()}, **fm})
    print("episodes analyzed:", len(rows), flush=True)

    # ---- 逐 episode CSV
    cols = list(rows[0].keys())
    with open(os.path.join(a.out, "episodes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print("-> episodes.csv", flush=True)

    # ---- A. regime 配对惩罚(同底布局×臂,R1 为基准;副本噪声作分母)
    groups: dict = {}
    for r in rows:
        groups.setdefault((r["base"], r["arm"]), []).append(r)
    pair_rows = []
    for (base, a_), rs in sorted(groups.items()):
        by_reg: dict = {}
        for r in rs:
            by_reg.setdefault(r["regime"], []).append(r)
        if "R1uniform" not in by_reg:
            continue
        for reg, eps in by_reg.items():
            if reg == "R1uniform":
                continue
            for key in ("evacuated", "imbalance_frac", "peak_mean_dens"):
                v0 = np.array([e[key] for e in by_reg["R1uniform"]])
                v1 = np.array([e[key] for e in eps])
                # 副本噪声:组内极差/均值(R1 与本 regime 取大者)
                noise0 = (v0.max() - v0.min()) / max(v0.mean(), 1e-9)
                noise1 = (v1.max() - v1.min()) / max(v1.mean(), 1e-9)
                pair_rows.append({
                    "base": base, "arm": a_, "regime": reg, "metric": key,
                    "r1_mean": float(v0.mean()), "r_mean": float(v1.mean()),
                    "penalty_frac": float((v1.mean() - v0.mean())
                                          / max(v0.mean(), 1e-9)),
                    "replica_noise_frac": float(max(noise0, noise1)),
                    "signal_over_noise": float(
                        (v1.mean() - v0.mean())
                        / max(v0.mean(), 1e-9) / max(max(noise0, noise1), 1e-9)),
                })
    with open(os.path.join(a.out, "regime_penalty.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pair_rows[0].keys()))
        w.writeheader(); w.writerows(pair_rows)

    summary = {"npz": a.npz, "n_episodes": len(rows), "dt_s": dt,
               "max_ped": a.max_ped, "paired_groups": len(groups)}

    # 汇总:逐 regime×metric 的 penalty 中位/逐组信号噪声比
    for reg in sorted({p["regime"] for p in pair_rows}):
        for key in ("evacuated", "imbalance_frac", "peak_mean_dens"):
            sel = [p for p in pair_rows
                   if p["regime"] == reg and p["metric"] == key]
            if not sel:
                continue
            pen = np.array([p["penalty_frac"] for p in sel])
            sn = np.array([p["signal_over_noise"] for p in sel])
            summary["penalty_%s_%s" % (reg, key)] = {
                "median": float(np.median(pen)),
                "q25": float(np.percentile(pen, 25)),
                "q75": float(np.percentile(pen, 75)),
                "n_groups": len(sel),
                "frac_penalty_gt0": float((pen > 0).mean()),
                "median_signal_over_noise": float(np.median(sn)),
                "frac_sn_gt1": float((sn > 1).mean()),
            }

    # ---- B. 指标-结局关联(Spearman;组内秩聚合)
    metrics = ["occ_entropy", "gini", "top10_share", "max_cell_dens",
               "cv_dens", "hot_fraction" if "hot_fraction" in cols
               else "top10_share"]
    outcomes = ["evacuated", "imbalance_frac", "peak_mean_dens"]
    assoc = {}
    for mkey in set(metrics):
        if mkey not in cols:
            continue
        for okey in outcomes:
            xs = np.array([r[mkey] for r in rows], float)
            ys = np.array([r[okey] for r in rows], float)
            ok = ~(np.isnan(xs) | np.isnan(ys))
            rho_all = spearman(xs[ok], ys[ok])
            # 组内秩聚合:每 (base,arm) 组内 Spearman 后取中位
            within = []
            for (base, a_), rs in sorted(groups.items()):
                if len(rs) >= 6:
                    xv = np.array([r[mkey] for r in rs], float)
                    yv = np.array([r[okey] for r in rs], float)
                    s_ = spearman(xv, yv)
                    if not np.isnan(s_):
                        within.append(s_)
            assoc["%s_vs_%s" % (mkey, okey)] = {
                "pooled_rho": rho_all,
                "within_group_median_rho": float(np.median(within))
                if within else float("nan"),
                "n_groups_within": len(within),
            }
    summary["association"] = assoc

    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    print("-> summary.json / regime_penalty.csv", flush=True)

    # ---- stdout 摘要
    print("\n== regime 惩罚(相对 R1uniform,按 base×arm 配对)==")
    print("%-14s %-16s %12s %10s %12s" %
          ("regime", "metric", "penalty 中位", "组数", "SN>1 占比"))
    for reg in ("R2diffuse", "R4extreme"):
        for key in ("evacuated", "imbalance_frac", "peak_mean_dens"):
            s_ = summary.get("penalty_%s_%s" % (reg, key))
            if s_:
                print("%-14s %-16s %11.1f%% %10d %11.0f%%" %
                      (reg, key, 100 * s_["median"], s_["n_groups"],
                       100 * s_["frac_sn_gt1"]))
    print("\n== 指标-结局 Spearman ==")
    for k, v in assoc.items():
        print("%-32s pooled %+.3f  within-median %+.3f (%d 组)" %
              (k, v["pooled_rho"], v["within_group_median_rho"],
               v["n_groups_within"]))


if __name__ == "__main__":
    sys.exit(main())
