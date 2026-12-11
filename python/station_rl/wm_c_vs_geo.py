# python/station_rl/wm_c_vs_geo.py
"""F11:c 里的信息够不够直接回归出 h 步累计回报?

见 docs/superpowers/plans/2026-08-15-wm-layout-channel-fixpack.md §S3.5。

为什么值得先做(零训练成本)
--------------------------
到这一步三条路线全试完了:输入侧编码(F1/F3)、数据侧(F10)、读出侧(F6),留出几何格
始终 ≈ 猜均值(0.85–0.90);而解析基线用 4–8 个手挑几何标量、直接对 h 步累计回报做
留一布局回归,能到 0.704。两者的差别不只在特征,还在**目标**:解析基线直接打累计
回报,世界模型是拟合单步回报再展开 10 步。

本诊断把"特征"这一项单独拿掉:用**同一套**留一布局岭回归、**同一个**累计回报目标,
只换输入。

  仅状态 S          绕开几何的对照(F0 已测 ≈0.91)
  S + 几何真值 G    应复现 F0 的 0.704 —— 这是标尺自检,不复现就说明装置不一致
  S + 模型的 c      c 是布局半(后 c_dim/2 维)
  只 c / 只 G       看各自单独的解释力

读法(预注册)
  S+c ≈ S+G ≈ 0.70 -> c 里信息**够用**。瓶颈是目标错配:该直接监督累计回报,
                      而不是继续改编码器。
  S+c ≈ 1.0        -> c 里确实没有 G 所含的信息。该改编码器输出什么(而不是感受野
                      —— F3 已证明感受野能提高可读性却不改最终精度)。
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

np.seterr(all="ignore")   # macOS Accelerate BLAS 的假 divide-by-zero,见 wm_ceiling_probe

from station_rl.cell_world_model import build_batch, load_cell_wm
from station_rl.train_cell_wm import DEFAULT_K, _CellsView, load_cells_data
from station_rl.wm_ceiling_probe import (_ridge_fit, _ridge_pred, _zscore_fit,
                                        build_table, rel_err)


def collect_c_per_episode(wm, npz_path, k, reward_scale=None):
    """-> [N, c_dim/2] 每场 episode 在 t=0 的 c 布局半。

    顺序必须与 build_table 的行序一致 —— 两边都按 load_cells_data 的 d["sel"]
    顺序走,且用同一个 reward_scale(否则 y 的尺度不同,比出来的差异里混着尺度)。
    """
    d = load_cells_data(npz_path, k=k, reward_scale=reward_scale)
    view = _CellsView(d)
    geo = getattr(wm, "geo_feat", False)
    half = wm.c_dim // 2
    out = []
    for r in range(len(d["sel"])):
        cells = view(r, 0)
        _, cb = build_batch([cells], [d["actions"][r, 0]], geo=geo)
        with torch.no_grad():
            c, _ = wm.encode_ctx(cb)
        out.append(c[0].numpy()[half:])
    return np.asarray(out)


def loo_layout_blocks(blocks, Y, LF, lam):
    """留一布局 CV -> 逐 h 相对误差。blocks = 要横向拼接的特征块列表。

    每折内部各块独立 z-score(用训练折的均值/方差),避免留出布局的统计量泄漏。
    """
    pred = np.zeros_like(Y, dtype=np.float64)
    for l in np.unique(LF):
        te, tr = LF == l, LF != l
        Xtr, Xte = [], []
        for B in blocks:
            mu, sd = _zscore_fit(B[tr])
            Xtr.append((B[tr] - mu) / sd)
            Xte.append((B[te] - mu) / sd)
        W = _ridge_fit(np.hstack(Xtr), Y[tr].astype(np.float64), lam)
        pred[te] = _ridge_pred(W, np.hstack(Xte))
    return rel_err(pred, Y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", required=True)
    ap.add_argument("--train-npz", required=True)
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--z-dim", type=int, default=64)
    ap.add_argument("--lam-sweep", default="1,10,100,1000")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    wm = load_cell_wm(a.wm, z_dim=a.z_dim)
    S, G, Y, LF, AR, scale, cell = build_table(a.train_npz, a.k, None)
    C = collect_c_per_episode(wm, a.train_npz, a.k, scale)
    assert len(C) == len(S), f"行数不一致 {len(C)} vs {len(S)}"
    print("%s: %d 场 / %d 布局,状态 %d 维,几何 %d 维,c 布局半 %d 维"
          % (cell, len(S), len(set(LF.tolist())), S.shape[1], G.shape[1], C.shape[1]))

    arms = {"仅状态 S": [S], "S+几何真值 G": [S, G], "S+模型 c": [S, C],
            "只 G": [G], "只 c": [C]}
    lams = [float(x) for x in a.lam_sweep.split(",")]
    hs = [h for h in (1, 3, 5, 10) if h <= a.k]

    rows = {}
    for name, blocks in arms.items():
        best = min((loo_layout_blocks(blocks, Y, LF, lm) for lm in lams),
                   key=lambda e: float(np.mean(e)))
        rows[name] = best.tolist()

    print("\n=== 留一布局 CV,目标 = h 步累计回报(1.0 = 等于猜均值) ===")
    print("%-16s %s   均值" % ("输入", "  ".join(f"h={h:<4d}" for h in hs)))
    for name, e in rows.items():
        print("%-16s %s   %.3f" % (
            name, "  ".join(f"{e[h - 1]:6.3f}" for h in hs), float(np.mean(e))))

    m_sg, m_sc = float(np.mean(rows["S+几何真值 G"])), float(np.mean(rows["S+模型 c"]))
    if m_sc <= m_sg + 0.08:
        verd = "S+c ≈ S+G -> c 里信息够用,瓶颈是目标错配(该直接监督累计回报)"
    elif m_sc >= 0.95:
        verd = "S+c ≈ 猜均值 -> c 里没有 G 所含的信息,该改编码器输出什么"
    else:
        verd = "S+c 介于两者之间 -> c 只带了部分信息,两条路都要走,先补 c 的内容"
    print("\n预注册读法判定:", verd)

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump({"cell": cell, "n": int(len(S)),
                   "n_layouts": int(len(set(LF.tolist()))),
                   "rel_by_arm": rows, "verdict": verd},
                  open(a.out, "w"), indent=2, ensure_ascii=False)
        print("->", a.out)


if __name__ == "__main__":
    main()
