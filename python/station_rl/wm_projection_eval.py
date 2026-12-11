#!/usr/bin/env python3
"""守恒投影层评测(AiC 论文方案 1,2026-09-22)。

动机:守恒门 2/5 种子过门(中位 0.157 对门 0.15)是论文 Limitations 之一;
先例 = 学习式模拟器中硬约束守恒量(如 Guaranteed Conservation of Momentum
for Learning Particle-based Fluid Dynamics, arXiv:2210.06036)。
本脚本在**不重训**的前提下,对现有 5 个 v4final checkpoint 的开环滚动
(h=0..9,L_geom 160 episodes)后挂守恒投影,量化三种口径:

  raw      : 原始滚动(对照,复现 2/5 现状)
  P-density: 密度场吸收全部残差 —— dens' = dens × max(N − cum, 0)/mass。
             守恒恒等式精确成立;疏散读数不变(校准/排序应与 raw 全等,作断言)。
  P-split  : 残差按质量占比分摊到 场内/已疏散 两通道(会动疏散读数,
             是唯一可能改变校准/排序的变体)。

N(守恒常数)取真值口径:逐 episode 取 median_t(mass_true(t) + cum_out_true(t)),
与 wm_mass_conservation 探针同式;真值自身残差一并报告(量具校准)。

判读(先写死):
  - 投影后守恒门(<0.15@h9)应 5/5 过;P-density 与 raw 的疏散偏差/排序
    差异应 ≈0(管线无副作用的证明);P-split 的 Δbias/Δρ 如实报告,
    改善则成为论文数字,恶化则 P-split 只作附录对照,P-density 进正文。
用法(须在 a90b47a 工作树 python/ 下运行):
  python3 -m station_rl.wm_projection_eval --ckpts s0=...pt,... \
      --npz <data_L_geom.npz> --out <conservation_projection.json>
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from station_rl.cell_world_model import load_cell_wm
from station_rl.train_cell_wm import _spearman, _spearman_within, load_cells_data
from station_rl.wm_field_evolution import (
    EX_EVAC, _layout_names, field_mass, rollout_rows, truth_rows)

H = 9
EPS = 1e-9


def mass_cum(pred, truth, walk, cell, max_ped):
    """-> mass(R,H+1), cum(R,H+1), N(R)。pred exits 已 ×max_ped(rollout_rows 口径)。"""
    R = pred["dens"].shape[0]
    mass = field_mass(pred["dens"], walk, cell)               # (R, H+1)
    win = pred["exits"][:, :, :, 1].sum(axis=2)               # (R, H+1) 人/窗
    cum = np.cumsum(win, axis=1)
    tmass = field_mass(truth["dens"], walk, cell)
    tex = truth["exits"][:, :, :, EX_EVAC].sum(axis=2) * max_ped
    tcum = np.cumsum(tex, axis=1)
    consts = tmass + tcum
    N = np.median(consts, axis=1)                             # (R,)
    truth_resid = np.abs(consts[:, H] - N) / np.maximum(N, EPS)
    return mass, cum, N, float(np.median(truth_resid))


def project(mass, cum, N, mode):
    """-> (mass', cum', clip_frac)。守恒:mass' + cum' = N(无裁剪时精确)。"""
    if mode == "P-density":
        target = np.maximum(N[:, None] - cum, 0.0)
        s = target / np.maximum(mass, EPS)
        clipped = float((target <= 0).mean())
        return mass * s, cum.copy(), clipped
    if mode == "P-split":
        r = N[:, None] - (mass + cum)
        tot = mass + cum
        # 数值护栏:总量 <1 人的 episode 上分摊比例发散(s4 实测 1e11% 爆炸),
        # 此时退化为 P-density 行为(残差全给场内)。
        stable = tot >= 1.0
        alpha = np.where(stable, mass / np.maximum(tot, 1.0), 1.0)
        clipped = float((~stable).mean())
        return mass + r * alpha, cum + r * (1 - alpha), clipped
    raise ValueError(mode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ckpts = dict(kv.split("=", 1) for kv in a.ckpts.split(","))
    t0 = time.time()
    data = load_cells_data(a.npz, k=1)
    names_of = _layout_names(data)
    groups = []
    for li in sorted({int(data["layout_idx"][i]) for i in data["sel"]}):
        rows = [r for r in range(len(data["sel"]))
                if int(data["layout_idx"][data["sel"][r]]) == li]
        groups.append((li, rows))
    lay = np.array([names_of[li].replace(".json", "")
                    for li, rows in groups for _ in rows])
    print(f"[data] {sum(len(r) for _, r in groups)} episodes, {len(groups)} layouts",
          flush=True)

    seeds = {}
    for name, path in ckpts.items():
        wm = load_cell_wm(path)
        max_ped = float(getattr(wm, "max_ped", 1000.0))
        acc = {m: {"mass": [], "cum": [], "N": []} for m in
               ("raw", "P-density", "P-split")}
        truth_ev, clip_fracs = [], {m: [] for m in ("P-density", "P-split")}
        t_resid_med = []
        for li, rows in groups:
            pred = rollout_rows(wm, data, rows, H)
            truth = truth_rows(data, rows, H)
            walk = truth["walk"]
            cell = float(truth["gp"]["cell"])
            mass, cum, N, t_res = mass_cum(pred, truth, walk, cell, max_ped)
            t_resid_med.append(t_res)
            ev_t = truth["exits"][:, :, :, EX_EVAC].sum(axis=2)[:, H] * max_ped
            truth_ev.append(ev_t)
            for m in ("raw", "P-density", "P-split"):
                if m == "raw":
                    mp, cp, cf = mass, cum, 0.0
                else:
                    mp, cp, cf = project(mass, cum, N, m)
                acc[m]["mass"].append(mp)
                acc[m]["cum"].append(cp)
                acc[m]["N"].append(N)
                if m in clip_fracs:
                    clip_fracs[m].append(cf)
        # 拼接并计算口径
        res = {"truth_resid_median": float(np.median(t_resid_med)),
               "evac_unchanged_check": None}
        te = np.concatenate(truth_ev)
        out_modes = {}
        for m in acc:
            mass = np.concatenate(acc[m]["mass"])
            cum = np.concatenate(acc[m]["cum"])
            N = np.concatenate(acc[m]["N"])
            # h9 守恒残差
            conserv = np.abs(mass[:, H] + cum[:, H] - N) / np.maximum(N, EPS)
            # P-density 疏散=原 cum;P-split 疏散=投影后 cum
            evac = cum[:, H]
            bias = float((evac.mean() - te.mean()) / max(te.mean(), 1e-9) * 100)
            rho_a = _spearman(evac, te)
            rho_l = _spearman_within(evac, te, lay)
            out_modes[m] = {
                "conserv_med_h9": float(np.median(conserv)),
                "conserv_gate_pass": int((conserv < 0.15).sum()),
                "n": int(len(N)),
                "bias_pct": bias,
                "rho_all": rho_a,
                "rho_layout": rho_l,
                "pred_mean": float(evac.mean()),
                "clip_frac": (float(np.mean(clip_fracs[m]))
                              if m in clip_fracs else 0.0),
            }
        # 断言:P-density 不动疏散读数
        d = abs(out_modes["P-density"]["bias_pct"]
                - out_modes["raw"]["bias_pct"])
        out_modes["evac_unchanged_check"] = {
            "abs_bias_diff_pp": d, "ok": bool(d < 1e-6)}
        seeds[name] = out_modes
        print(f"[{name}] raw conserv {out_modes['raw']['conserv_med_h9']:.3f} "
              f"-> P-density {out_modes['P-density']['conserv_med_h9']:.4f} "
              f"/ P-split {out_modes['P-split']['conserv_med_h9']:.4f}; "
              f"bias raw {out_modes['raw']['bias_pct']:+.1f}% vs "
              f"P-split {out_modes['P-split']['bias_pct']:+.1f}%; "
              f"rho raw {out_modes['raw']['rho_all']:.3f} vs "
              f"P-split {out_modes['P-split']['rho_all']:.3f}", flush=True)
        del wm

    band = {}
    for m in ("raw", "P-density", "P-split"):
        cs = [seeds[s][m]["conserv_med_h9"] for s in seeds]
        bs = [seeds[s][m]["bias_pct"] for s in seeds]
        rs = [seeds[s][m]["rho_all"] for s in seeds]
        gp = [seeds[s][m]["conserv_gate_pass"] for s in seeds]
        band[m] = {"conserv_med_band": [float(np.min(cs)), float(np.median(cs)),
                                        float(np.max(cs))],
                   "gate_pass_per_seed": gp,
                   "bias_band": [float(np.min(bs)), float(np.median(bs)),
                                 float(np.max(bs))],
                   "rho_band": [float(np.min(rs)), float(np.median(rs)),
                                float(np.max(rs))]}
    out = {"date": "2026-09-22", "todo": "方案1-守恒投影层",
           "npz": a.npz, "horizon": H, "modes": {},
           "precedent": "Guaranteed Conservation of Momentum for Learning "
                        "Particle-based Fluid Dynamics (arXiv:2210.06036)",
           "design": "P-density=密度场吸收残差(疏散读数不变);"
                     "P-split=残差按质量占比分摊(会动疏散读数);"
                     "N=真值口径 median_t(mass+cum),与 wm_mass_conservation 探针同式",
           "seeds": seeds, "band": band, "runtime_s": time.time() - t0}
    with open(a.out, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"[done] -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
