"""L_geom 的方差归因:是"整体噪声"还是"某一个布局炸了"?

背景(2026-08-15,S0 三 seed 复测):L_geom 去偏后相对误差在基线臂三个 seed 上是
0.792 / 1.068 / 3.474,抖动带宽 W = 2.68,而任何候选修复的效应量都在 0.3 以内。
在这个噪声水平上,验收协议判不出任何东西 —— 所以先要知道 W 是从哪来的。

L_geom 只有 **5 个留出布局** × 10 个策略臂 = 100 条 episode。如果 W 由其中 1 个
布局的爆炸主导,该做的是找出那个布局的什么性质超出了外推范围(可修);如果 5 个
布局各自都在 seed 间大幅摆动,那是训练解本身随 seed 变(要靠多 seed 平均或改训练
稳定性来压)。两条路的下一步完全不同,所以必须先分开。

用法
----
    python3 -m station_rl.wm_var_attrib \
        --wm runs/wm_main/wm/cell_wm.pt --wm runs/seed_base_s1/wm/cell_wm.pt ... \
        --train-npz runs/wm_main/data_train.npz --npz runs/wm_main/data_L_geom.npz
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from station_rl.cell_world_model import load_cell_wm
from station_rl.train_cell_wm import DEFAULT_K, _CellsView, load_cells_data, make_batch
from station_rl.wm_diag_levels import level_report


@torch.no_grad()
def pairs_by_row(wm, data, k=DEFAULT_K, n_windows=8, seed=0):
    """-> (pred, true, row_ids):每条 episode 逐 h 的累积预测/真实值 + 它的行号。

    与 wm_diag_levels.cumulative_pairs 的区别:这里**记下每个样本来自哪条
    episode**,才能按布局分组。窗口起点仍随机,只是行号跟着一起返回。
    """
    rng = np.random.default_rng(seed)
    view = _CellsView(data)
    N = len(data["sel"])
    P, T, R = [], [], []
    for _ in range(n_windows):
        rows = np.arange(N)                      # 全量,不抽样 —— 分组要每条都有
        t0 = int(rng.integers(0, max(1, data["T_use"] - k)))
        batch = make_batch(view, data, rows, t0, k,
                           geo=getattr(wm, "geo_feat", False))
        sb, _ = batch["steps"][0]
        z = wm.encode_state(sb)
        cum_p = torch.zeros(len(rows))
        preds, trues = [], []
        for t in range(k):
            _, cb_t = batch["steps"][t]
            c, _ = wm.encode_ctx(cb_t)
            z, r, _, _ = wm.step(z, c)
            cum_p = cum_p + r
            preds.append(cum_p.clone())
            trues.append(batch["rewards"][:, :t + 1].sum(1))
        P.append(torch.stack(preds, 1).numpy())
        T.append(torch.stack(trues, 1).numpy())
        R.append(rows)
    return np.concatenate(P), np.concatenate(T), np.concatenate(R)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", action="append", required=True,
                    help="cell_wm.pt,可重复(每个 seed 一个)")
    ap.add_argument("--train-npz", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--h", type=int, default=10, help="报第几个 h(1-based)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    z = np.load(a.npz, allow_pickle=True)
    layout_of_ep = np.asarray(z["layout_idx"])

    rows = {}
    for wm_path in a.wm:
        wm = load_cell_wm(wm_path)
        tr = load_cells_data(a.train_npz, k=a.k)
        data = load_cells_data(a.npz, k=a.k)
        # sel = 实际被选进来的 episode 下标,用它映射回 layout_idx
        sel = np.asarray(data["sel"])
        lay = layout_of_ep[sel]
        P, T, R = pairs_by_row(wm, data, k=a.k)
        lay_of_sample = lay[R]
        rec = {}
        for L in sorted(set(lay_of_sample.tolist())):
            m = lay_of_sample == L
            rep = level_report(P[m], T[m])[a.h - 1]
            rec[int(L)] = {"rel_debiased": rep["rel_debiased"],
                           "var_own": rep["var_own"], "n": int(m.sum())}
        rep_all = level_report(P, T)[a.h - 1]
        rec["ALL"] = {"rel_debiased": rep_all["rel_debiased"],
                      "var_own": rep_all["var_own"], "n": int(len(P))}
        rows[wm_path] = rec
        print(wm_path)
        for L, v in rec.items():
            print(f"  layout {str(L):4s} rel_deb {v['rel_debiased']:7.3f} "
                  f"var {v['var_own']:8.4f}  n {v['n']}")

    # 跨 seed 的按布局摆动幅度 —— 判"整体噪声"还是"单布局爆炸"的关键一栏
    keys = [k for k in rows[a.wm[0]] if k != "ALL"]
    print("\n布局      ", "  ".join(f"seed{i}" for i in range(len(a.wm))), "  跨seed极差")
    for L in keys:
        vs = [rows[w][L]["rel_debiased"] for w in a.wm]
        print(f"layout {str(L):3s}", "  ".join(f"{v:6.3f}" for v in vs),
              f"    {max(vs) - min(vs):6.3f}")
    vs = [rows[w]["ALL"]["rel_debiased"] for w in a.wm]
    print("ALL      ", "  ".join(f"{v:6.3f}" for v in vs),
          f"    {max(vs) - min(vs):6.3f}")

    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
