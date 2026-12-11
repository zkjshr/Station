"""RP1 phase 2 分析:完整疏散时域(360 s)下的非均质代价曲线(2026-09-27)。

数据:runs/rp1_full_evac/data_train.npz = 8 底布局 × 10 个 (radius, fraction)
配置(STATION_SPAWN_MIN_SEP=0.6,堆叠预检 2.16 ped/m²)× 2 臂
(random / static_nearest)× 5 副本 = 800 条;--time-scale 10 --max-episode-time 360。

读数(口径衔接 rp1_nonhomogeneity.py):
- complete = 期末 evac_frac ≥ 0.999(360 s 内疏散完毕)
- RSET = length × 6 s(仅 complete;censored 条目不计入 RSET 分布)
- evac360 = 期末累计疏散比例(含 censored;= 截断时域吞吐的归一形式)
- 达标率 = complete 占比(GB 50157 的 6 min 线口径)
- t0 非均质度指标(top10_share 等,沿用 field_metrics)
- 浓度轴 ρ_hot = fraction×1000/(π r²),从布局名解析

汇总层级:(base, arm, config) 均值 ± 副本带宽 → 配置代价曲线
+ 相对基准(r15_f0.05 ≈ 均匀)的惩罚 + 臂间差(static_nearest - random)。
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys

import numpy as np

from .capacity_metrics import episode_metrics
from .rp1_nonhomogeneity import DENSITY_NORM, WALK_MIN, field_metrics

DT = 6.0
MAX_PED = 1000.0


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="runs/rp1_full_evac/data_train.npz")
    ap.add_argument("--out", default="runs/rp1_full_evac/analysis")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    z = np.load(a.npz, allow_pickle=True)
    R, E, L = z["cells_raster"], z["cells_exits"], z["length"].astype(int)
    lf = z["layout_file_per_episode"].astype(str)
    arm = z["arm_per_episode"].astype(str)
    rep = z["replica_group_per_episode"].astype(str)

    rows = []
    for i in range(len(L)):
        m = re.match(r"layout_v\d+_(?:r(\d+)_f([\d.]+))\.json", lf[i])
        radius = int(m.group(1)); frac = float(m.group(2))
        base = re.match(r"(layout_v\d+)_", lf[i]).group(1)
        n = int(L[i])
        ras = R[i, : n + 1]
        dens = ras[:, 0].astype(np.float32) * DENSITY_NORM
        walk = ras[:, 4].astype(np.float32)
        fm = field_metrics(dens[0], walk[0])
        # 期末 evac_frac(列 4)= 逐出口累计疏散比例;总疏散率 = 对出口求和
        # (已验证 sum(evac_frac) ≡ throughput 积分,坑:取 max 会把 85% 读成 44%)
        ev_end = float(E[i, n - 1, :, 4].sum())
        complete = ev_end >= 0.999
        cap = episode_metrics(E[i], n, DT, MAX_PED)
        seq_mean = [dens[t][walk[t] > WALK_MIN].mean()
                    for t in range(dens.shape[0]) if (walk[t] > WALK_MIN).any()]
        rows.append({
            "ep": i, "base": base, "radius": radius, "frac": frac,
            "rho_hot": frac * MAX_PED / (np.pi * radius * radius),
            "arm": arm[i], "replica": rep[i],
            "complete": int(complete),
            "rset_s": n * DT if complete else "",
            "evac360": ev_end,
            "evacuated": cap["evacuated"],
            "imbalance_frac": cap["imbalance_frac"],
            "peak_mean_dens": max(seq_mean),
            **fm,
        })

    cols = list(rows[0].keys())
    with open(os.path.join(a.out, "episodes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader(); w.writerows(rows)

    # ---- 配置级汇总(base × arm × config)
    def agg(rs):
        comp = np.array([r["complete"] for r in rs], float)
        out = {
            "n": len(rs),
            "complete_rate": float(comp.mean()),
            "evac360_mean": float(np.mean([r["evac360"] for r in rs])),
            "evac360_range": float(np.ptp([r["evac360"] for r in rs])),
        }
        rsets = [r["rset_s"] for r in rs if r["rset_s"] != ""]
        if rsets:
            out["rset_median"] = float(np.median(rsets))
            out["rset_min"] = float(min(rsets)); out["rset_max"] = float(max(rsets))
        for k in ("top10_share", "gini", "occ_entropy", "max_cell_dens",
                  "imbalance_frac", "peak_mean_dens"):
            out[k] = float(np.mean([r[k] for r in rs]))
        return out

    cfg = {}
    for r in rows:
        cfg.setdefault((r["base"], r["arm"], r["radius"], r["frac"]), []).append(r)
    cfg_rows = []
    for (base, a_, rad, frac), rs in sorted(cfg.items()):
        d = {"base": base, "arm": a_, "radius": rad, "frac": frac,
             "rho_hot": frac * MAX_PED / (np.pi * rad * rad),
             **agg(rs)}
        cfg_rows.append(d)
    fieldnames = sorted({k for d in cfg_rows for k in d})
    with open(os.path.join(a.out, "config_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader(); w.writerows(cfg_rows)

    # ---- 代价曲线:相对均匀基准(r15_f0.05)的惩罚,按 arm
    summary = {"n_episodes": len(rows), "out": a.out, "precheck": "sep=0.6, 线 2.16 ped/m2"}
    for a_ in sorted({r["arm"] for r in rows}):
        curve = []
        for rad, frac in sorted({(r["radius"], r["frac"]) for r in rows
                                 if r["arm"] == a_}):
            sel = [d for d in cfg_rows if d["arm"] == a_
                   and d["radius"] == rad and d["frac"] == frac]
            base_sel = [d for d in cfg_rows if d["arm"] == a_
                        and d["radius"] == 15 and d["frac"] == 0.05]
            if not sel or not base_sel:
                continue
            cr = float(np.mean([d["complete_rate"] for d in sel]))
            cr0 = float(np.mean([d["complete_rate"] for d in base_sel]))
            ev = float(np.mean([d["evac360_mean"] for d in sel]))
            ev0 = float(np.mean([d["evac360_mean"] for d in base_sel]))
            rsets = [d.get("rset_median") for d in sel if d.get("rset_median")]
            rsets0 = [d.get("rset_median") for d in base_sel
                      if d.get("rset_median")]
            curve.append({
                "radius": rad, "frac": frac,
                "rho_hot": frac * MAX_PED / (np.pi * rad * rad),
                "complete_rate": cr, "uniform_complete_rate": cr0,
                "complete_penalty": cr - cr0,
                "evac360": ev, "evac360_penalty_frac": (ev - ev0) / max(ev0, 1e-9),
                "rset_median_s": float(np.median(rsets)) if rsets else None,
                "uniform_rset_median_s": float(np.median(rsets0))
                if rsets0 else None,
            })
        summary["curve_%s" % a_] = curve
    # 臂间差(同 base × config):static_nearest - random
    diffs = []
    for (base, rad, frac) in sorted({(d["base"], d["radius"], d["frac"])
                                     for d in cfg_rows}):
        s = next((d for d in cfg_rows if d["base"] == base
                  and d["arm"] == "static_nearest"
                  and d["radius"] == rad and d["frac"] == frac), None)
        r_ = next((d for d in cfg_rows if d["base"] == base
                   and d["arm"] == "random"
                   and d["radius"] == rad and d["frac"] == frac), None)
        if s and r_:
            diffs.append({
                "base": base, "radius": rad, "frac": frac,
                "evac360_diff": s["evac360_mean"] - r_["evac360_mean"],
                "complete_diff": s["complete_rate"] - r_.complete_rate
                if hasattr(r_, "complete_rate") else
                s["complete_rate"] - r_["complete_rate"],
            })
    dd = [d["evac360_diff"] for d in diffs]
    summary["static_nearest_minus_random"] = {
        "median_evac360_diff": float(np.median(dd)),
        "frac_positive": float(np.mean([d > 0 for d in dd])), "n": len(dd)}
    # ---- 方案间 RSET 直接比较(用户 2026-09-28 裁决口径:都能出去,
    # 比哪个方案省时间。RSET = length×6 s,仅计 complete;censored 单列)
    rset_cmp = []
    for (base, rad, frac) in sorted({(d["base"], d["radius"], d["frac"])
                                     for d in cfg_rows}):
        s = next((d for d in cfg_rows if d["base"] == base
                  and d["arm"] == "static_nearest"
                  and d["radius"] == rad and d["frac"] == frac), None)
        r_ = next((d for d in cfg_rows if d["base"] == base
                   and d["arm"] == "random"
                   and d["radius"] == rad and d["frac"] == frac), None)
        if s and r_ and s.get("rset_median") and r_.get("rset_median"):
            rset_cmp.append({
                "base": base, "radius": rad, "frac": frac,
                "rset_static_nearest": s["rset_median"],
                "rset_random": r_["rset_median"],
                "rset_diff_s": s["rset_median"] - r_["rset_median"],
            })
    if rset_cmp:
        dd = [d["rset_diff_s"] for d in rset_cmp]
        summary["rset_static_nearest_minus_random"] = {
            "median_s": float(np.median(dd)),
            "frac_negative_faster": float(np.mean([d < 0 for d in dd])),
            "n": len(dd)}
        with open(os.path.join(a.out, "rset_compare.csv"), "w",
                  newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rset_cmp[0].keys()))
            w.writeheader(); w.writerows(rset_cmp)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)

    # ---- stdout 摘要
    print("== 代价曲线(相对 r15_f0.05 均匀基准;按臂平均 8 底布局)==")
    for a_ in ("random", "static_nearest"):
        print("-- arm: %s" % a_)
        print("%6s %6s %8s %10s %12s %14s %14s" %
              ("r", "f", "rho_hot", "完成率", "evac360", "RSET中位",
               "RSET惩罚"))
        u = summary["curve_%s" % a_][[c["radius"] == 15 and c["frac"] == 0.05
                                      for c in summary["curve_%s" % a_]].index(True)] \
            if summary.get("curve_%s" % a_) else None
        for c in summary["curve_%s" % a_]:
            rp = ""
            if c.get("rset_median_s") and u and u.get("rset_median_s"):
                rp = "%+13.0f" % (c["rset_median_s"] - u["rset_median_s"])
            print("%6d %6.2f %8.2f %9.0f%% %11.0f%% %13s %14s" %
                  (c["radius"], c["frac"], c["rho_hot"],
                   100 * c["complete_rate"], 100 * c["evac360"],
                   ("%.0f" % c["rset_median_s"]) if c.get("rset_median_s")
                   else "censored", rp))
    print("\n== 臂间差(static_nearest - random, evac360)==")
    s_ = summary["static_nearest_minus_random"]
    print("median %+.3f  正向占比 %.0f%% (n=%d)" %
          (s_["median_evac360_diff"], 100 * s_["frac_positive"], s_["n"]))


if __name__ == "__main__":
    sys.exit(main())
