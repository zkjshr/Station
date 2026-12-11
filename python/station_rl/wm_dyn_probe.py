"""动力学探针：在**有空间的**目标上测「滚一步」到底有没有用。

为什么要换目标（spec §18.3 之后）
--------------------------------
出口份额目标上，用未来**真值** z 相比冻住 t0 的 z 只能多赢 0.013~0.035，与判据
带宽 0.022 同量级 —— 也就是说这把尺子本身就没给动力学留空间，`Rk ≈ D1k` 说明
不了动力学好坏。先量上界再立判据（[[threshold-must-be-below-information-ceiling]]）
在这里的含义就是：换一个 Ok−D1k 足够大的目标。

本探针的目标 = **t0+h 时刻的逐格密度场**，正是世界模型该预测的东西。F11 的
`decode_density` 是 z 的固定函数，直接拿来读四个臂:

    Rk   : 从 z_t0 沿动力学滚 h 步 -> 解码        (要动力学)
    D1k  : 冻住 z_t0 不动 -> 解码                 (不要动力学)
    Ok   : 用 t0+h 的真值 z -> 解码               (上界: 动力学最多能赢到这)
    Z0k  : z 置零 -> 解码                          (消融)
    持续性: 直接拿 t0 的真实密度场当预测           (无模型基线,必须被打败)

解码器是按「当前 z -> 当前密度」训的,拿去读滚出来的 z 属于零样本外推 —— 这对
Rk 是**偏保守**的(不利于我方结论),不是偏乐观。
"""
from __future__ import annotations

import argparse
import gc
import json

import numpy as np
import torch

from station_rl.cell_state import DENS_COL
from station_rl.cell_world_model import build_batch, load_cell_wm
from station_rl.train_cell_wm import DEFAULT_K, _CellsView, load_cells_data

CHUNK = 32


def masked_r2(pred: np.ndarray, tgt: np.ndarray, m: np.ndarray) -> float:
    """掩码 R² = 1 − MSE/Var,方差也在掩码内算。

    不能用全节点算方差:出口/牌节点与填充位的密度列恒为 0,会把方差抬高、
    让所有臂的 R² 一起虚高。
    """
    w = m > 0
    if not w.any():
        return float("nan")
    t = tgt[w]
    mse = float(((pred[w] - t) ** 2).mean())
    var = float(t.var())
    return 1.0 - mse / max(1e-12, var)


@torch.no_grad()
def run_cell(wm, npz_path: str, k: int, horizon: int, t0_list=None) -> dict:
    """-> {arm: {h: R²}}。逐 t0 逐 h 累计误差,最后合并成 R²。"""
    if not getattr(wm, "dens_recon", False):
        raise SystemExit("这个 ckpt 没有重建头(--dens-recon 训的才有),无法解码密度场")
    d = load_cells_data(npz_path, k=k)
    view = _CellsView(d)
    T, N = d["T_use"], len(d["sel"])
    geo = bool(getattr(wm, "geo_feat", False))
    if t0_list is None:
        t0_list = list(range(max(1, T - horizon)))

    arms = ("Rk", "D1k", "Ok", "Z0k", "persist")
    # 逐 (臂,h) 累加 平方误差 与 目标一二阶矩 —— 不留全量预测,内存与 N 无关
    acc = {a: {h: [0.0, 0.0] for h in range(1, horizon + 1)} for a in arms}
    tgt_acc = {h: [0.0, 0.0, 0.0] for h in range(1, horizon + 1)}  # n, sum, sumsq

    for i0 in range(0, N, CHUNK):
        rows = list(range(i0, min(i0 + CHUNK, N)))
        # 该 chunk 所有时刻的 z / c / h_nodes / 真实密度
        Z, C, HN, DENS, CM = {}, {}, {}, {}, {}
        for t in range(T):
            sb, cb = build_batch([view(r, t) for r in rows],
                                 [d["actions"][r, t] for r in rows], geo=geo)
            Z[t] = wm.encode_state(sb)
            C[t], HN[t] = wm.encode_ctx(cb)
            DENS[t] = torch.as_tensor(sb["nodes"])[:, :, DENS_COL].numpy()
            CM[t] = np.asarray(sb["cell_mask"], np.float32)

        for t0 in t0_list:
            z_roll = Z[t0]
            for h in range(1, horizon + 1):
                if t0 + h >= T:
                    break
                z_roll, _, _, _ = wm.step(z_roll, C[t0 + h - 1])
                tt = t0 + h
                tgt, m = DENS[tt], CM[tt]
                cands = {
                    "Rk": wm.decode_density(z_roll, HN[tt], None).numpy(),
                    "D1k": wm.decode_density(Z[t0], HN[tt], None).numpy(),
                    "Ok": wm.decode_density(Z[tt], HN[tt], None).numpy(),
                    "Z0k": wm.decode_density(torch.zeros_like(Z[t0]), HN[tt],
                                             None).numpy(),
                    "persist": DENS[t0],
                }
                w = m > 0
                nn = int(w.sum())
                tgt_acc[h][0] += nn
                tgt_acc[h][1] += float(tgt[w].sum())
                tgt_acc[h][2] += float((tgt[w] ** 2).sum())
                for a, p in cands.items():
                    acc[a][h][0] += float(((p[w] - tgt[w]) ** 2).sum())
                    acc[a][h][1] += nn
        del Z, C, HN, DENS, CM
        gc.collect()

    out = {}
    for a in arms:
        out[a] = {}
        for h in range(1, horizon + 1):
            se, n = acc[a][h]
            nn, s, ss = tgt_acc[h]
            if n == 0 or nn == 0:
                continue
            var = ss / nn - (s / nn) ** 2
            out[a]["h%d" % h] = 1.0 - (se / n) / max(1e-12, var)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", required=True)
    ap.add_argument("--npz", required=True, action="append", metavar="TAG=PATH")
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--z-dim", type=int, default=64)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    wm = load_cell_wm(a.wm, z_dim=a.z_dim)
    wm.eval()
    res = {}
    for spec in a.npz:
        tag, path = spec.split("=", 1)
        print("[密度场动力学] %s" % tag, flush=True)
        r = run_cell(wm, path, a.k, a.horizon)
        res[tag] = r
        print("  %-4s %s" % ("h", "  ".join("%6d" % h for h in (1, 2, 3, 5, 9, 15))))
        for arm in ("Ok", "Rk", "D1k", "Z0k", "persist"):
            print("  %-7s %s" % (arm, "  ".join(
                "%6.3f" % r[arm].get("h%d" % h, float("nan"))
                for h in (1, 2, 3, 5, 9, 15))), flush=True)
        for h in (1, 3, 5, 9, 15):
            hk = "h%d" % h
            if hk not in r["Ok"] or hk not in r["D1k"] or hk not in r["Rk"]:
                continue            # 该 horizon 无数据(如 horizon=9 时 h15)
            print("    h=%-3d Ok−D1k %+.3f(动力学可赢空间)  Rk−D1k %+.3f(实际赢到)"
                  % (h, r["Ok"][hk] - r["D1k"][hk], r["Rk"][hk] - r["D1k"][hk]))
    if a.out:
        json.dump({"wm": a.wm, "horizon": a.horizon, "cells": res},
                  open(a.out, "w"), indent=2, ensure_ascii=False)
        print("->", a.out)


if __name__ == "__main__":
    main()
