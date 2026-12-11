"""RP3 分析:静态引导失效边界 —— regret 热力图(2026-09-28)。

问题:静态最近出口规则(static_nearest,现行实践代表)距"该工况下最好的
静态/知情方案"还有多远?regret 随非均质浓度如何增长?

数据:
- runs/rp1_full_evac/(random, static_nearest × 5 副本,已有)
- runs/rp3_oracle/(候选臂 × 5 副本:allto@0..5、balanced、oracle_detour)

读数(用户裁决口径):evac360 = 6 分钟疏散率(sum 逐出口 evac_frac)。
- best_static = max(balanced, allto@e, static_nearest) —— 布局可推导的
  静态方案上界(公平比较)。
- oracle_all = max(候选臂含 oracle_detour) —— 知道热点圆心的知情上界。
- regret_static = best_static − static_nearest("换一个更好的静态方案"的收益)
- regret_oracle = oracle_all − static_nearest("自适应/知情引导"的收益上限)

判生判死:regret_oracle 随浓度增长且超出副本噪声 → 动态引导线成立;
全程 ≈0 → 砍线。
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys

import numpy as np

CANDIDATES = ("allto@0", "allto@1", "allto@2", "allto@3", "allto@4",
              "allto@5", "balanced", "oracle_detour")


def load_evac(npz_path):
    z = np.load(npz_path, allow_pickle=True)
    E, L = z["cells_exits"], z["length"].astype(int)
    lf = z["layout_file_per_episode"].astype(str)
    arm = z["arm_per_episode"].astype(str)
    rep = z["replica_group_per_episode"].astype(str)
    out = {}
    for i in range(len(L)):
        n = int(L[i])
        ev = float(E[i, n - 1, :, 4].sum())
        m = re.match(r"(layout_v\d+)_r(\d+)_f([\d.]+)\.json", lf[i])
        key = (m.group(1), int(m.group(2)), float(m.group(3)))
        out.setdefault((key[0], key[1], key[2], arm[i]), []).append(ev)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-npz", default="runs/rp1_full_evac/data_train.npz")
    ap.add_argument("--oracle-npz", default="runs/rp3_oracle/data_eval_only.npz")
    ap.add_argument("--out", default="runs/rp3_oracle/analysis")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    base = load_evac(a.base_npz)
    orac = load_evac(a.oracle_npz)

    rows = []
    for key in sorted({k[:3] for k in list(base) + list(orac)}):
        b, rad, frac = key
        rho = frac * 1000.0 / (np.pi * rad * rad)
        sn = base.get((b, rad, frac, "static_nearest"), [])
        rnd = base.get((b, rad, frac, "random"), [])
        cand = {}
        for c in CANDIDATES:
            v = orac.get((b, rad, frac, c))
            if v:
                cand[c] = v
        if not sn or not cand:
            continue
        sn_mean = float(np.mean(sn))
        rnd_mean = float(np.mean(rnd)) if rnd else float("nan")
        cand_mean = {c: float(np.mean(v)) for c, v in cand.items()}
        best_static = max(cand_mean.get("balanced", -1),
                          *[cand_mean.get(f"allto@{e}", -1) for e in range(6)],
                          sn_mean)
        oracle_all = max(best_static, cand_mean.get("oracle_detour", -1))
        # 副本噪声:static_nearest 组内极差/均值(保守)
        noise = float(np.ptp(sn) / max(sn_mean, 1e-9)) if len(sn) > 1 else 0.0
        rows.append({
            "base": b, "radius": rad, "frac": frac, "rho_hot": rho,
            "static_nearest": sn_mean, "random": rnd_mean,
            "best_static": best_static, "oracle_all": oracle_all,
            "regret_static": best_static - sn_mean,
            "regret_oracle": oracle_all - sn_mean,
            "replica_noise_frac": noise,
            "regret_oracle_over_noise": (oracle_all - sn_mean)
            / max(noise * sn_mean, 1e-9),
            "best_static_arm": max(cand_mean, key=cand_mean.get)
            if cand_mean else "",
        })
    cols = list(rows[0].keys())
    with open(os.path.join(a.out, "regret.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader(); w.writerows(rows)

    # 汇总:按配置(跨 8 底布局)聚 regret 曲线
    summary = {"n_scenarios": len(rows),
               "candidates": list(CANDIDATES)}
    for agg_key in ("regret_static", "regret_oracle"):
        curve = []
        for rad, frac in sorted({(r["radius"], r["frac"]) for r in rows}):
            sel = [r for r in rows if r["radius"] == rad and r["frac"] == frac]
            curve.append({
                "radius": rad, "frac": frac,
                "rho_hot": frac * 1000.0 / (np.pi * rad * rad),
                "median": float(np.median([r[agg_key] for r in sel])),
                "q75": float(np.percentile([r[agg_key] for r in sel], 75)),
                "max": float(np.max([r[agg_key] for r in sel])),
                "frac_scenarios_gt_noise": float(np.mean(
                    [r["regret_oracle_over_noise"] > 1 for r in sel]))
                if agg_key == "regret_oracle" else None,
            })
        summary[agg_key + "_curve"] = curve
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)

    print("== regret 曲线(中位数,跨 8 底布局;读数 evac360 差)==")
    print("%6s %6s %8s %14s %14s %12s" %
          ("r", "f", "rho_hot", "regret_static", "regret_oracle", "超噪声占比"))
    u = {c["radius"]: c for c in summary["regret_oracle_curve"]
         if c["frac"] == 0.05}
    for c_s, c_o in zip(summary["regret_static_curve"],
                        summary["regret_oracle_curve"]):
        print("%6d %6.2f %8.2f %13.1f%% %13.1f%% %11.0f%%" %
              (c_o["radius"], c_o["frac"], c_o["rho_hot"],
               100 * c_s["median"], 100 * c_o["median"],
               100 * (c_o["frac_scenarios_gt_noise"] or 0)))
    # 判生判死一句话
    hi = [r for r in rows if r["rho_hot"] >= 1.8]
    if hi:
        med_hi = float(np.median([r["regret_oracle"] for r in hi]))
        frac_pos = float(np.mean([r["regret_oracle"] > 0 for r in hi]))
        print("\n高浓度工况(ρ≥1.8, n=%d): regret_oracle 中位 %+.1f%%, 正向 %.0f%%"
              % (len(hi), 100 * med_hi, 100 * frac_pos))


if __name__ == "__main__":
    sys.exit(main())
