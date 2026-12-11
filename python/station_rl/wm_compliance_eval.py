"""T2c:服从率条件化 WM 的评测(2026-08-23)。

两个问题:
1. 各服从率档上,WM 的(滚动)疏散预测 vs 仿真真值 —— 同尺对比 SFPE 基线。
2. **反事实扫描**:同一真实初始状态,只改条件服从率(0.4→1.0)滚动 ——
   WM 是否复现「理想服从假设高估疏散」的行为学 gap(第四章前的核心卖点)。

机制:ctx 图按 cells_to_graph 自动带末列服从率;扫描时对 cells0 覆盖
compliance 键再建 ctx(布局/动作不变 —— 与 encode_ctx 的「c 只依赖
布局与动作」结构性性质一致,反事实在结构上成立)。
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from station_rl.cell_world_model import build_batch, load_cell_wm
from station_rl.train_cell_wm import (DEFAULT_K, MACRO_ACTION_REPEAT,
    _CellsView, load_cells_data)


@torch.no_grad()
def evac_pred(wm, view, data, r: int, T: int, max_ped: float,
              comp_override: float | None = None) -> float:
    """滚全 episode 的累计疏散预测(出口头吞吐逐步累加)。"""
    cells0 = view(r, 0)
    if comp_override is not None:
        cells0 = dict(cells0)
        cells0["compliance"] = float(comp_override)
    sb, _ = build_batch([cells0], [data["actions"][r, 0]])
    z = wm.encode_state(sb)
    cum = 0.0
    for t in range(T):
        sb_t, cb_t = build_batch([cells0], [data["actions"][r, t]])
        c, h = wm.encode_ctx(cb_t)
        z, _, _, _ = wm.step(z, c)
        ep = wm.decode_exits(z, h, cb_t)
        em = np.asarray(cb_t["exit_mask"], np.float32)
        cum += float((ep[..., 1].detach().numpy() * em).sum()) * max_ped
    return cum


def truth_evac(view, r: int, T: int, max_ped: float) -> float:
    cum = 0.0
    for t in range(T):
        c = view(r, t)
        thr = np.asarray(c["exits"], np.float64)[:, 5]
        cum += float(thr.sum()) * max_ped
    return cum


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", required=True)
    ap.add_argument("--npz", required=True, action="append", metavar="TAG=PATH")
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--sweep", action="store_true",
                    help="反事实扫描:每组(episode)在 0.4/0.6/0.8/1.0 下各滚一次")
    ap.add_argument("--max-steps", type=int, default=0,
                    help="只滚/只累计前 N 宏步(0=全长)。模型验证视野 h<=9,"
                         "超视野的绝对偏差是外推产物不是校准问题")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    wm = load_cell_wm(a.wm)
    wm.eval()
    res = {}
    for spec in a.npz:
        tag, path = spec.split("=", 1)
        d = load_cells_data(path, k=a.k)
        view = _CellsView(d)
        max_ped = float(d["meta"].get("config", {}).get("max_pedestrians",
                                                        1000.0))
        T = a.max_steps if a.max_steps > 0 else d["T_use"]
        preds, truths = [], []
        for r in range(len(d["sel"])):
            preds.append(evac_pred(wm, view, d, r, T, max_ped))
            truths.append(truth_evac(view, r, T, max_ped))
        preds, truths = np.asarray(preds), np.asarray(truths)
        records = [{"pred": float(p), "truth": float(t)}
                   for p, t in zip(preds, truths)]
        with np.load(path, allow_pickle=True) as raw:
            for r, ep in enumerate(d["sel"]):
                layout = (str(raw["layout_file_per_episode"][ep])
                          if "layout_file_per_episode" in raw.files else str(ep))
                arm = (str(raw["arm_per_episode"][ep])
                       if "arm_per_episode" in raw.files else "")
                group = (str(raw["replica_group_per_episode"][ep])
                         if "replica_group_per_episode" in raw.files else str(ep))
                replica = (int(raw["replica_idx_per_episode"][ep])
                           if "replica_idx_per_episode" in raw.files else 0)
                records[r].update({"layout": layout, "arm": arm,
                                   "e": int(group.split("|")[-1]),
                                   "replica": replica})
        rmse = float(np.sqrt(((preds - truths) ** 2).mean()))
        bias = float((preds - truths).mean())
        rho = (float(np.corrcoef(np.argsort(np.argsort(preds)),
                                 np.argsort(np.argsort(truths)))[0, 1])
               if preds.std() > 0 else float("nan"))
        entry = {"n": len(preds), "rmse": rmse, "bias": bias,
                 "spearman": rho, "wm_mean": float(preds.mean()),
                 "truth_mean": float(truths.mean()),
                 "horizon_macro_steps": T,
                 "horizon_sim_s": T * MACRO_ACTION_REPEAT * 2,
                 "source_npz": path, "per_episode": records}
        print("[WM evac] %s: RMSE=%.1f 偏差=%+.1f Spearman=%.3f "
              "(WM %.0f vs 真值 %.0f)"
              % (tag, rmse, bias, rho, preds.mean(), truths.mean()), flush=True)
        if a.sweep:
            sweep = {}
            for rec in records:
                rec["sweep"] = {}
            for lv in (0.4, 0.6, 0.8, 1.0):
                vals = [evac_pred(wm, view, d, r, T, max_ped, lv)
                        for r in range(len(d["sel"]))]
                sweep[lv] = float(np.mean(vals))
                for rec, value in zip(records, vals):
                    rec["sweep"][str(lv)] = float(value)
            entry["sweep_mean"] = sweep
            base, ideal = sweep[0.6], sweep[1.0]
            entry["wm_gap_ideal_vs_060"] = (ideal - base) / max(ideal, 1e-9)
            paired = [(rec["sweep"]["1.0"] - rec["sweep"]["0.6"])
                      / rec["sweep"]["1.0"] for rec in records
                      if abs(rec["sweep"]["1.0"]) > 1e-9]
            entry["wm_gap_paired_mean"] = (float(np.mean(paired))
                                            if paired else None)
            entry["n_valid_paired_gap"] = len(paired)
            print("  扫描: " + "  ".join("%.1f→%.0f" % (k, v)
                                        for k, v in sweep.items())
                  + "   gap(1.0 vs 0.6) = %+.1f%%"
                  % (100 * entry["wm_gap_ideal_vs_060"]), flush=True)
        res[tag] = entry
    if a.out:
        json.dump({"wm": a.wm, "cells": res}, open(a.out, "w"), indent=1,
                  ensure_ascii=False)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
