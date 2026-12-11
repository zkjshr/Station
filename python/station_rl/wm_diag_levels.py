"""诊断:留出布局上的误差是"动力学学错"还是"回报量级没见过"。

背景(2026-08-15 实测):L 格(没见过的平面图)相对误差 1.38-1.68,比"闭眼猜平均值"
还差。但同一批数据里,见过的布局累计回报均值 4.36、没见过的布局 44.35 —— 相差
10 倍。那么"预测得差"可能只是**从没见过这个量级**,而不是动力学学错了。

做法:把模型预测与三个平凡基线放在一起比,并额外给一个"去偏"版本(允许模型的预测
整体加一个常数偏移,该常数按这份数据最优拟合)。

  MSE_model       模型原样预测
  MSE_debiased    模型预测 + 最优常数偏移  ← 只修量级,不修形状
  MSE_own_mean    直接猜这份数据自己的均值(= 方差,相对误差的分母)
  MSE_train_mean  直接猜训练集的均值(模型能退化到的最好情况)

读法:
- debiased 明显好于 model,且接近/优于 own_mean ⇒ **形状学到了,量级没见过**。
  该修的是布局划分或回报归一化,不是模型容量。
- debiased 仍差于 own_mean ⇒ 动力学在这些布局上真的不成立。
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from station_rl.cell_world_model import load_cell_wm
from station_rl.train_cell_wm import (DEFAULT_K, MACRO_ACTION_REPEAT,
                                      _CellsView, load_cells_data, make_batch)


@torch.no_grad()
def cumulative_pairs(wm, data, k=DEFAULT_K, n_rows=0, seed=0, n_windows=8):
    """-> (pred, true) 两个 [N, k] 数组:逐 h 的累积预测奖励与真实累积回报。

    n_rows=0(默认)= **每个窗口用全部 episode**。

    为什么改默认(2026-08-15 S0 实测):原来每窗口只抽 16 条(L_geom 共 100 条),
    抽样噪声进了验收指标本身 —— 同一批 ckpt,抽 16 条量出的 seed 抖动带宽
    W=2.68,全量量出来只有 0.53。也就是说 W 的四分之三是尺子在抖,不是模型在抖。
    而任何候选修复的效应量都在 0.05~0.3,被这把尺子彻底盖住:F1 曾经"0.856 优于
    基线 1.068"的结论就是这么来的,全量复测后两臂都在 0.99~1.03,无差别。
    留出格总共只有 60~114 条 episode,全量前向的代价可以忽略,没有理由抽样。
    """
    rng = np.random.default_rng(seed)
    view = _CellsView(data)
    N = len(data["sel"])
    P, T = [], []
    for _ in range(n_windows):
        rows = (np.arange(N) if not n_rows
                else rng.choice(N, size=min(n_rows, N), replace=False))
        t0 = int(rng.integers(0, max(1, data["T_use"] - k)))
        batch = make_batch(view, data, rows, t0, k,
                           geo=getattr(wm, "geo_feat", False))
        sb, cb = batch["steps"][0]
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
    return np.concatenate(P), np.concatenate(T)


def level_report(pred, true, train_mean=None):
    """逐 h 给出四个 MSE + 两个相对误差。"""
    out = []
    for h in range(pred.shape[1]):
        p, t = pred[:, h], true[:, h]
        mse = float(np.mean((p - t) ** 2))
        bias = float(np.mean(t - p))                 # 最优常数偏移
        mse_deb = float(np.mean((p + bias - t) ** 2))
        own = float(np.var(t))
        tm = (float(np.mean((train_mean[h] - t) ** 2))
              if train_mean is not None else float("nan"))
        out.append({"h": h + 1, "mse": mse, "mse_debiased": mse_deb,
                    "var_own": own, "mse_train_mean": tm, "bias": bias,
                    "rel": mse / max(own, 1e-12),
                    "rel_debiased": mse_deb / max(own, 1e-12)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", required=True, help="cell_wm.pt")
    ap.add_argument("--train-npz", required=True, help="训练集(定 reward_scale)")
    ap.add_argument("--npz", action="append", required=True,
                    help="要诊断的数据格,可重复")
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--z-dim", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    tr = load_cells_data(a.train_npz, k=a.k)
    wm = load_cell_wm(a.wm, z_dim=a.z_dim)
    wm.eval()
    _, tr_true = cumulative_pairs(wm, tr, k=a.k, seed=a.seed)
    train_mean = tr_true.mean(0)                     # 逐 h 的训练集均值

    report = {}
    for path in a.npz:
        d = load_cells_data(path, k=a.k, reward_scale=tr["reward_scale"])
        pred, true = cumulative_pairs(wm, d, k=a.k, seed=a.seed)
        rows = level_report(pred, true, train_mean=train_mean)
        name = d["cell"] or path
        report[name] = rows
        print("\n=== %s (%d 场) ===" % (name, len(d["sel"])))
        print(" h  相对误差  去偏后  偏移量   真实均值  训练集均值")
        for r, h in zip(rows, range(1, a.k + 1)):
            print("%2d  %8.3f %7.3f %7.3f %9.3f %10.3f"
                  % (h, r["rel"], r["rel_debiased"], r["bias"],
                     float(true[:, h - 1].mean()), float(train_mean[h - 1])))
    if a.out:
        json.dump({"macro_s": MACRO_ACTION_REPEAT * 2, "report": report},
                  open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
