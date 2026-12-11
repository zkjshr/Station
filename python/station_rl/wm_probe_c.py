# python/station_rl/wm_probe_c.py
"""机制指标:线性探针 —— 布局信息到底进没进 `c`?

见 docs/superpowers/plans/2026-08-15-wm-layout-channel-fixpack.md §2。

为什么用机制指标而不看最终指标
------------------------------
最终指标(相对误差 / H\\*)受多个瓶颈叠加,一个**正确**的修复完全可能让它一动不动。
用最终指标做单项验收会把正确修复当成无效的扔掉 —— 那比留下无效修复更糟。所以每项
修复配一个"只有它能让它动"的指标:

  F1 修池化   -> 从 c 的布局半读**场地单元数**的 R²(基线 0.085,门 >0.70)
  F2 加测地场 -> 从 c 的布局半读**各出口平均测地距离**的 R²(门 >0.70)

只用布局半(后 c_dim/2 维)
-------------------------
动作半读自出口/牌节点,那里有**坐标**,本来就泄漏布局信息(实测能读出口数 0.881)。
用全 64 维会把"坐标泄漏"记成"拓扑学会了"。
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

np.seterr(all="ignore")   # macOS Accelerate BLAS 的假 divide-by-zero,见 wm_ceiling_probe

from station_rl.cell_world_model import build_batch, load_cell_wm
from station_rl.geodesic import geodesic_features
from station_rl.train_cell_wm import DEFAULT_K, _CellsView, load_cells_data


def collect_c(wm, npz_paths, k, per_ep_stride=2, times=(0, 5, 10)):
    """-> (C_lay, C_act, 标签 dict)。逐 (episode, t) 编码一次 c。"""
    C_lay, C_act = [], []
    lab = {"layout": [], "n_cells": [], "n_exits": [], "geo_mean": [],
           "exit_geo_mean": [], "area": [], "exit_width_mean": [],
           "exit_width_min": []}
    geo = getattr(wm, "geo_feat", False)
    half = wm.c_dim // 2
    for path in npz_paths:
        d = load_cells_data(path, k=k)
        view = _CellsView(d)
        raw = np.load(path)
        lf = raw["layout_file_per_episode"] if "layout_file_per_episode" in raw.files \
            else np.array([""] * len(d["layout_idx"]))
        tag = d["cell"] or os.path.basename(path)
        feat_cache: dict[str, dict] = {}
        for r in range(0, len(d["sel"]), per_ep_stride):
            i = d["sel"][r]
            for t in times:
                if t > d["T_use"] - 1:
                    continue
                cells = view(r, t)
                _, cb = build_batch([cells], [d["actions"][r, t]], geo=geo)
                with torch.no_grad():
                    c, _ = wm.encode_ctx(cb)
                c = c[0].numpy()
                C_act.append(c[:half])
                C_lay.append(c[half:])
                key = f"{tag}:{lf[i]}"
                if key not in feat_cache:
                    feat_cache[key] = geodesic_features(cells)
                f = feat_cache[key]
                lab["layout"].append(key)
                lab["n_cells"].append(f["n_walkable"])
                lab["n_exits"].append(f["n_exits"])
                lab["geo_mean"].append(f["geo_mean"])
                lab["exit_geo_mean"].append(f["exit_geo_mean"])
                lab["area"].append(f["area"])
                # F11 实测:出口宽度**单独**就解释了几乎全部跨布局回报差异
                # (留一布局 CV 1.050 -> 0.788,而 17 个几何量合起来 0.758);
                # 测地距离/面积/单元数各自贡献 ≈0。所以它才是机制指标该盯的量。
                lab["exit_width_mean"].append(f["exit_width_mean"])
                lab["exit_width_min"].append(f["exit_width_min"])
    return (np.asarray(C_lay), np.asarray(C_act),
            {kk: np.asarray(v) for kk, v in lab.items()})


def _split(n, seed=0):
    idx = np.random.default_rng(seed).permutation(n)
    return idx[:n // 2], idx[n // 2:]


def _folds_by_layout(groups, n_folds=4, seed=0):
    """按**布局**分折 -> [(tr_idx, te_idx), ...]。

    为什么必需(2026-08-15 抓到的量具缺陷):geo_mean / n_cells / area 这类标签在
    一个布局内部是**常数**。按样本随机对半切时,同一布局同时落在训练半和测试半,
    于是"从 c 读出平均测地距离"完全可以由"认出这是第几号布局"冒充 —— 实测
    布局身份 acc 与这些 R² 同步涨落(F3:acc 0.14->0.49,geo_mean 0.09->0.71)。
    那测的是记忆,不是可迁移的几何抽象;而最终指标考的正是没见过的布局。
    """
    u = sorted(set(np.asarray(groups).tolist()))
    order = np.random.default_rng(seed).permutation(len(u))
    bucket = {u[g]: i % n_folds for i, g in enumerate(order)}
    fold_of = np.array([bucket[g] for g in groups])
    return [(np.where(fold_of != f)[0], np.where(fold_of == f)[0])
            for f in range(min(n_folds, len(u)))]


def _ridge_r2(X, y, tr, te, lam):
    Xt = np.hstack([np.asarray(X, np.float64), np.ones((len(X), 1))])
    A = Xt[tr].T @ Xt[tr] + lam * np.eye(Xt.shape[1])
    W = np.linalg.solve(A, Xt[tr].T @ y[tr])
    return Xt[te] @ W, y[te]


def probe_r2(X, y, lam=1.0, seed=0, groups=None, n_folds=4):
    """岭回归 R²。y 常数时返回 nan(该批里这个量没有变化,测不了)。

    groups 非空 -> 按布局分折,把各折的测试预测拼起来算一个全局 R²
    (逐折算再平均会被小折的方差放大)。groups 为空 -> 旧的按样本对半切口径。
    """
    y = np.asarray(y, np.float64).reshape(-1, 1)
    if y.std() < 1e-9:
        return float("nan")
    if groups is None:
        p, yt = _ridge_r2(X, y, *_split(len(X), seed), lam)
    else:
        ps, ys = [], []
        for tr, te in _folds_by_layout(groups, n_folds, seed):
            p, yt = _ridge_r2(X, y, tr, te, lam)
            ps.append(p); ys.append(yt)
        p, yt = np.concatenate(ps), np.concatenate(ys)
    return float(1.0 - ((p - yt) ** 2).sum() / ((yt - yt.mean()) ** 2).sum())


def probe_acc(X, lab, lam=1.0, seed=0):
    """多类身份识别准确率(one-hot 岭回归 + argmax)。"""
    u = sorted(set(lab.tolist()))
    Y = np.zeros((len(lab), len(u)))
    for i, v in enumerate(lab):
        Y[i, u.index(v)] = 1.0
    tr, te = _split(len(X), seed)
    Xt = np.hstack([np.asarray(X, np.float64), np.ones((len(X), 1))])
    A = Xt[tr].T @ Xt[tr] + lam * np.eye(Xt.shape[1])
    W = np.linalg.solve(A, Xt[tr].T @ Y[tr])
    return (float(((Xt[te] @ W).argmax(1) == Y[te].argmax(1)).mean()),
            1.0 / len(u))


def residualize(y, ctrl):
    """把 y 中能被 ctrl 线性解释的部分剔掉 -> 偏 R² 用的残差目标。

    为什么必需:测地距离与场地大小高度相关。F1 一旦把尺度放进 c,"读出平均测地
    距离"的 R² 会跟着白涨 —— 那是 F1 的功劳记到 F2 头上。控制住 [面积, 出口数]
    之后剩下的才是**形状**信息,才是 F2 独有的贡献。
    """
    y = np.asarray(y, np.float64).reshape(-1, 1)
    X = np.hstack([np.asarray(ctrl, np.float64), np.ones((len(y), 1))])
    W = np.linalg.solve(X.T @ X + 1e-6 * np.eye(X.shape[1]), X.T @ y)
    return (y - X @ W).ravel()


#: 机制指标的通过阈值(§2)。geo_shape 是**偏** R²(控制面积+出口数后的残差),
#: 它的门是相对规则:既要 >0.30,又要显著高于同一模型不开 F2 时的值。
#: F11(2026-08-15)之后新增 exit_width_mean 门。理由:原来的两个门盯的是单元数与
#: 测地形状,而 F11 实测这两类对 h 步累计回报的解释力≈0 —— 门本身瞄错了目标,
#: 这解释了 F3 "机制涨了、最终不动"。出口宽度是唯一有预测力的几何量,门设 0.50
#: (它在留一布局 CV 里单独把误差从 1.050 压到 0.788,是必须先能读出来的量)。
GATES = {"n_cells": 0.70, "geo_shape": 0.30, "exit_width_mean": 0.50}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", required=True)
    ap.add_argument("--npz", action="append", required=True, help="可重复")
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--z-dim", type=int, default=64)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--probe-split", choices=("layout", "sample"), default="layout",
                    help="layout(默认)=按布局分折,测可迁移的几何抽象;"
                         "sample=旧的按样本对半切,只用于复算历史数字")
    ap.add_argument("--n-folds", type=int, default=4)
    a = ap.parse_args()

    wm = load_cell_wm(a.wm, z_dim=a.z_dim)
    print("ckpt flags: pool_keep_scale=%s  geo_feat=%s"
          % (wm.pool_keep_scale, wm.geo_feat))
    C_lay, C_act, lab = collect_c(wm, a.npz, a.k)
    nL = len(set(lab["layout"].tolist()))
    print("样本 %d, 布局 %d, c 布局半 %d 维" % (len(C_lay), nL, C_lay.shape[1]))

    ctrl = np.stack([lab["area"], lab["n_exits"]], axis=1)
    lab["geo_shape"] = residualize(lab["exit_geo_mean"], ctrl)
    lab["geo_mean_shape"] = residualize(lab["geo_mean"], ctrl)
    keys = ("n_cells", "area", "n_exits", "geo_mean", "exit_geo_mean",
            "geo_shape", "geo_mean_shape", "exit_width_mean", "exit_width_min")

    rows = {}
    grp = None if a.probe_split == "sample" else lab["layout"]
    print("探针切分口径: %s%s" % (a.probe_split,
          "" if grp is None else "(%d 折)" % a.n_folds))
    for name, X in (("布局半", C_lay), ("动作半", C_act)):
        acc, chance = probe_acc(X, lab["layout"], a.lam)
        r = {"layout_acc": acc, "layout_chance": chance}
        for key in keys:
            r[key] = probe_r2(X, lab[key], a.lam, groups=grp, n_folds=a.n_folds)
        rows[name] = r
        print(f"\n[{name}] 布局身份 acc={acc:.3f}(随机 {chance:.3f})")
        for key in keys:
            gate = GATES.get(key)
            mark = "" if gate is None else \
                ("  <- 门 >%.2f %s" % (gate, "过" if r[key] > gate else "不过"))
            print(f"   读 {key:16s} R²={r[key]:6.3f}{mark}")

    verdict = {kk: (rows["布局半"][kk] > gate) for kk, gate in GATES.items()}
    print("\n机制指标判定(只看布局半):", verdict)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump({"flags": {"pool_keep_scale": wm.pool_keep_scale,
                             "geo_feat": wm.geo_feat},
                   "probe_split": a.probe_split, "n_folds": a.n_folds,
                   "n_samples": int(len(C_lay)), "n_layouts": int(nL),
                   "probe": rows, "gates": GATES, "verdict": verdict},
                  open(a.out, "w"), indent=2, ensure_ascii=False)
        print("->", a.out)


if __name__ == "__main__":
    main()
