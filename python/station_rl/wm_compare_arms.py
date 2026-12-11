"""两条臂的**配对**比较:把"布局难度"和"评测窗口"从方差里消掉。

为什么要配对(2026-08-15 S0 实测)
--------------------------------
非配对比较的抖动带宽 W=0.53,而候选修复的效应量只有 0.05~0.3 —— 判不出任何东西。
但 W 里最大的一块不是"修复的效果不稳",而是**留出布局彼此难度差太远**(布局 1 的
相对误差 0.51,布局 2 是 1.09~1.88)加上**评测窗口起点随机**。这两项对两条臂是
**共同**的:同一个布局、同一个窗口起点,两条臂看的是完全一样的数据。既然共同,
就该相减消掉,而不是让它进两边的方差再比均值。

做法:两条臂用**同一批** episode、**同一串**窗口起点前向,逐样本相减,统计量是
配对差的均值。置信区间用**按布局的整群 bootstrap** —— 同一布局内的 episode 不
独立(共享几何),按样本 bootstrap 会把置信区间算得过窄。有效样本量是布局数(5),
所以区间会很宽,这是诚实的宽,不是可以绕过的宽。

去偏怎么处理:每条臂各自拟合自己的最优常数偏移(与 wm_diag_levels 一致),然后
才逐样本比平方误差。偏移是全局一个数,不会把配对结构破坏掉。

用法
----
    python3 -m station_rl.wm_compare_arms \\
        --arm-a runs/wm_main/wm/cell_wm.pt --arm-a runs/seed_base_s1/wm/cell_wm.pt \\
        --arm-b runs/fix_f1/wm/cell_wm.pt  --arm-b runs/seed_f1_s1/wm/cell_wm.pt \\
        --train-npz runs/wm_main/data_train.npz --npz runs/wm_main/data_L_geom.npz \\
        --n-windows 32
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from station_rl.cell_world_model import load_cell_wm
from station_rl.train_cell_wm import DEFAULT_K, _CellsView, load_cells_data, make_batch


@torch.no_grad()
def eval_ckpt(wm, data, k, n_windows, window_seed):
    """-> (pred, true, row_ids) 全量 episode × n_windows 个**固定**窗口起点。

    window_seed 固定 => 所有 ckpt 拿到同一串 t0,这是配对成立的前提。
    """
    rng = np.random.default_rng(window_seed)
    view = _CellsView(data)
    N = len(data["sel"])
    rows = np.arange(N)
    P, T, R = [], [], []
    for _ in range(n_windows):
        t0 = int(rng.integers(0, max(1, data["T_use"] - k)))
        batch = make_batch(view, data, rows, t0, k,
                           geo=getattr(wm, "geo_feat", False))
        z = wm.encode_state(batch["steps"][0][0])
        cum_p = torch.zeros(len(rows))
        for t in range(k):
            c, _ = wm.encode_ctx(batch["steps"][t][1])
            z, r, _, _ = wm.step(z, c)
            cum_p = cum_p + r
        P.append(cum_p.numpy())
        T.append(batch["rewards"][:, :k].sum(1).numpy())
        R.append(rows)
    return np.concatenate(P), np.concatenate(T), np.concatenate(R)


def sq_err_debiased(pred, true):
    """逐样本平方误差(先减掉全局最优常数偏移)。"""
    bias = float(np.mean(true - pred))
    return (pred + bias - true) ** 2


def cluster_bootstrap(diff, groups, n_boot=2000, rng_seed=0):
    """按 groups(布局)整群重采样 -> 配对差均值的 95% 区间。"""
    rng = np.random.default_rng(rng_seed)
    gs = np.unique(groups)
    idx = {g: np.nonzero(groups == g)[0] for g in gs}
    stats = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.choice(gs, size=len(gs), replace=True)
        sel = np.concatenate([idx[g] for g in pick])
        stats[b] = diff[sel].mean()
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-a", action="append", required=True, help="对照臂 ckpt,可重复")
    ap.add_argument("--arm-b", action="append", required=True, help="候选臂 ckpt,可重复")
    ap.add_argument("--train-npz", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--n-windows", type=int, default=32)
    ap.add_argument("--window-seed", type=int, default=0)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    if len(a.arm_a) != len(a.arm_b):
        raise SystemExit("两臂 seed 数必须相同 —— 配对是按 seed 一一对上的")

    z = np.load(a.npz, allow_pickle=True)
    layout_of_ep = np.asarray(z["layout_idx"])
    data = load_cells_data(a.npz, k=a.k)
    lay = layout_of_ep[np.asarray(data["sel"])]

    per_seed = []
    var_true = None
    for i, (pa, pb) in enumerate(zip(a.arm_a, a.arm_b)):
        Pa, Ta, Ra = eval_ckpt(load_cell_wm(pa), data, a.k, a.n_windows, a.window_seed)
        Pb, Tb, Rb = eval_ckpt(load_cell_wm(pb), data, a.k, a.n_windows, a.window_seed)
        assert np.array_equal(Ra, Rb) and np.allclose(Ta, Tb), "两臂看到的不是同一批样本"
        ea, eb = sq_err_debiased(Pa, Ta), sq_err_debiased(Pb, Tb)
        v = float(np.var(Ta))
        var_true = v
        # 归一到相对误差的同一把尺(除以真值方差),这样差值可以直接与 W 比
        d = (ea - eb) / max(v, 1e-12)
        g = lay[Ra]
        lo, hi = cluster_bootstrap(d, g)
        per_seed.append({"seed_idx": i, "rel_a": float(ea.mean() / v),
                         "rel_b": float(eb.mean() / v),
                         "paired_diff": float(d.mean()), "ci": [lo, hi],
                         "per_layout": {int(L): float(d[g == L].mean())
                                        for L in np.unique(g)}})
        print(f"seed{i}: {a.label_a} {ea.mean()/v:.3f}  {a.label_b} {eb.mean()/v:.3f}  "
              f"配对差 {d.mean():+.3f}  95%CI [{lo:+.3f}, {hi:+.3f}]")

    diffs = [r["paired_diff"] for r in per_seed]
    rel_a = [r["rel_a"] for r in per_seed]
    rel_b = [r["rel_b"] for r in per_seed]
    W_unpaired = max(max(rel_a) - min(rel_a), max(rel_b) - min(rel_b))
    W_paired = max(diffs) - min(diffs)
    print(f"\n非配对 W(两臂较大者) {W_unpaired:.3f}   均值差 "
          f"{np.mean(rel_a) - np.mean(rel_b):+.3f}")
    print(f"配对差:均值 {np.mean(diffs):+.3f}  跨 seed 极差(配对 W) {W_paired:.3f}")
    verdict = ("候选臂更好" if np.mean(diffs) > W_paired else
               "更差" if np.mean(diffs) < -W_paired else "无差别")
    print(f"判定(|均值| 需 > 配对 W):**{verdict}**  "
          f"(正 = {a.label_b} 更好)")
    if a.out:
        json.dump({"per_seed": per_seed, "W_unpaired": W_unpaired,
                   "W_paired": W_paired, "mean_paired_diff": float(np.mean(diffs)),
                   "verdict": verdict, "n_windows": a.n_windows,
                   "var_true": var_true}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
