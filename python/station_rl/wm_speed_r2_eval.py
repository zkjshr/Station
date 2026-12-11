#!/usr/bin/env python3
"""速度/密度场开环 R² 评测(方案 2 守门用,2026-09-22)。

与 layout_metrics 同式:逐布局合并全部 episode,占用掩码
(walk>0 且 真值密度>OCC_DENS)上的 pooled R²@h1/h3/h9。
产出逐种子 json,供与 v4final 基线(速度 R²@h9 −3.97~−6.61)配对比较。
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from station_rl.cell_world_model import load_cell_wm
from station_rl.train_cell_wm import load_cells_data
from station_rl.wm_field_evolution import (
    OCC_DENS, _pooled_r2, _layout_names, rollout_rows, truth_rows)

H = 9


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
    seeds = {}
    for name, path in ckpts.items():
        wm = load_cell_wm(path)
        max_ped = float(getattr(wm, "max_ped", 1000.0))
        per_layout, sp9_all, de9_all, h0_all = {}, [], [], []
        for li, rows in groups:
            pred = rollout_rows(wm, data, rows, H)
            truth = truth_rows(data, rows, H)
            walk = truth["walk"] > 0
            occ = walk & (truth["dens"][:, H] > OCC_DENS)
            m = {}
            for h in (0, 1, 3, 9):
                m[f"dens_r2_h{h}"] = _pooled_r2(
                    pred["dens"][:, h], truth["dens"][:, h], walk)
                if h > 0:
                    m[f"speed_r2_h{h}"] = _pooled_r2(
                        np.nan_to_num(pred["speed"][:, h], nan=0.0),
                        truth["speed"][:, h], occ)
            m["n_episodes"] = len(rows)
            per_layout[names_of[li].replace(".json", "")] = m
            sp9_all.append(m["speed_r2_h9"])
            de9_all.append(m["dens_r2_h9"])
            h0_all.append(m["dens_r2_h0"])
            print(f"  [{name}][{names_of[li]}] speed R²@h9 "
                  f"{m['speed_r2_h9']:.3f} dens R²@h9 {m['dens_r2_h9']:.3f}",
                  flush=True)
        seeds[name] = {"per_layout": per_layout,
                       "speed_r2_h9 layouts": [float(x) for x in sp9_all],
                       "speed_r2_h9 min": float(np.min(sp9_all)),
                       "speed_r2_h9 max": float(np.max(sp9_all)),
                       "dens_r2_h9 min": float(np.min(de9_all)),
                       "dens_r2_h9 max": float(np.max(de9_all)),
                       "dens_r2_h0 median": float(np.median(h0_all)),
                       "dens_r2_h0 min": float(np.min(h0_all))}
        print(f"[{name}] speed R²@h9 range "
              f"{np.min(sp9_all):.3f}..{np.max(sp9_all):.3f} "
              f"(baseline −3.97..−6.61)", flush=True)
        del wm
    out = {"date": "2026-09-22", "todo": "方案2守门", "npz": a.npz,
           "protocol": "layout_metrics 同式:占用掩码 pooled R²@h(1/3/9)",
           "baseline_v4final_speed_r2_h9": "−3.97..−6.61",
           "seeds": seeds, "runtime_s": time.time() - t0}
    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(f"[done] -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
