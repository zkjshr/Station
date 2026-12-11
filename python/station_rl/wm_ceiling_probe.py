# python/station_rl/wm_ceiling_probe.py
"""F0 信息级上界:几何信息本身够不够解释跨布局的回报差异?

为什么先做这个(见 docs/superpowers/plans/2026-08-15-wm-layout-channel-fixpack.md §1)
------------------------------------------------------------------------------
"修错了地方"是最贵的错误,事后指标救不回来。所以在改架构之前,先**绕开神经网络**
问一句:如果几何信息完美地进了模型,最终指标最多能到多少?

做法:逐 episode 造两组特征,岭回归预测 h 步累计回报,train 上拟合、留出布局上评测。
  组 S    = 状态 only(t=0 的密度/速度/意图统计 + 动作集中度)
  组 S+G  = S 再拼上几何真值(测地距离场统计、单元数、出口宽度、阻断边比例...)
S+G 不优于 S,则 F1/F2 作废。

同时测**不可约噪声下界**:同布局同臂、只换种子的重复 episode 之间,累计回报的方差
占该格总方差多少。那是任何模型的误差下限。
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

# macOS Accelerate BLAS 在 matmul 里报假的 divide-by-zero/invalid(numpy 2.0.2)。
# 实测 np.linalg.solve 的结果与 lstsq 差 6.7e-14、全部有限 —— 警告与结果无关。
np.seterr(all="ignore")

from station_rl.geodesic import GEO_KEYS, geodesic_features
from station_rl.train_cell_wm import DEFAULT_K, _CellsView, load_cells_data


def _state_feats(cells: dict, action: np.ndarray) -> np.ndarray:
    """t=0 的状态 + 动作特征。刻意**不含**任何几何量。"""
    dens = np.asarray(cells["density"], np.float32).ravel()
    spd = np.asarray(cells["speed"], np.float32).ravel()
    ne = max(1, len(cells["exit_ids"]))
    intent = np.asarray(cells["intent"], np.float32).reshape(-1, len(cells["exit_ids"])) \
        if len(cells["exit_ids"]) else np.zeros((len(dens), 1), np.float32)
    hot = dens > 0.0
    a = np.asarray(action, np.int64).ravel()
    cnt = np.bincount(a[a >= 0], minlength=ne).astype(np.float32)
    conc = float(cnt.max() / max(1.0, cnt.sum()))      # 动作集中度
    per_exit_intent = intent.sum(axis=0)
    per_exit_intent = per_exit_intent / max(1.0, per_exit_intent.sum())
    return np.array([
        dens.sum(), dens.max(), float(hot.sum()),
        dens[hot].mean() if hot.any() else 0.0,
        spd.mean(), spd.max(),
        conc, float(len(a)),
        float(per_exit_intent.max()), float(per_exit_intent.std()),
    ], dtype=np.float64)


def _geo_feats(cells: dict) -> np.ndarray:
    f = geodesic_features(cells)
    return np.array([f[k] for k in GEO_KEYS], dtype=np.float64)


def build_table(npz_path: str, k: int, reward_scale: float | None):
    """-> (S, G, y, layout_file, arm, reward_scale)。y = h=1..k 的累计回报(逐 h 一列)。"""
    d = load_cells_data(npz_path, k=k, reward_scale=reward_scale)
    view = _CellsView(d)
    raw = np.load(npz_path)
    lf = raw["layout_file_per_episode"] if "layout_file_per_episode" in raw.files \
        else np.array([""] * len(d["layout_idx"]))
    arm = raw["arm_per_episode"] if "arm_per_episode" in raw.files \
        else np.array([""] * len(d["layout_idx"]))
    R = d["rewards"].numpy()                            # 已按训练集 scale 缩放
    cum = np.cumsum(R[:, :k], axis=1)                   # [N, k]
    S, G, LF, AR = [], [], [], []
    geo_cache: dict[str, np.ndarray] = {}
    for r in range(len(d["sel"])):
        i = d["sel"][r]
        cells = view(r, 0)
        S.append(_state_feats(cells, d["actions"][r, 0]))
        key = str(lf[i])
        if key not in geo_cache:
            geo_cache[key] = _geo_feats(cells)
        G.append(geo_cache[key])
        LF.append(key)
        AR.append(str(arm[i]))
    return (np.asarray(S), np.asarray(G), cum, np.asarray(LF), np.asarray(AR),
            d["reward_scale"], d["cell"])


def _ridge_fit(X, Y, lam):
    Xt = np.hstack([X, np.ones((len(X), 1))])
    A = Xt.T @ Xt + lam * np.eye(Xt.shape[1])
    return np.linalg.solve(A, Xt.T @ Y)


def _ridge_pred(W, X):
    return np.hstack([X, np.ones((len(X), 1))]) @ W


def _zscore_fit(X):
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-8] = 1.0
    return mu, sd


def rel_err(pred, true):
    """相对误差 = MSE / Var(true)。逐 h 一个数。1 = 等于闭眼报该格均值。"""
    v = true.var(axis=0)
    v[v < 1e-12] = 1.0
    return ((pred - true) ** 2).mean(axis=0) / v


def noise_floor(cum, lf, arm):
    """不可约噪声下界:同(布局,臂)组内方差 / 总方差。逐 h 一个数。"""
    keys = np.array([f"{a}|{l}" for a, l in zip(arm, lf)])
    tot = cum.var(axis=0)
    tot[tot < 1e-12] = 1.0
    within, wn = np.zeros(cum.shape[1]), 0
    for kk in np.unique(keys):
        m = keys == kk
        if m.sum() < 2:
            continue
        within += cum[m].var(axis=0) * m.sum()
        wn += int(m.sum())
    if wn == 0:
        return np.full(cum.shape[1], np.nan), 0
    return (within / wn) / tot, wn


def loo_layout(S, G, Y, LF, lam, use_geo: bool):
    """**留一布局**交叉验证 -> 逐 h 相对误差。

    为什么必须这么测:几何特征在同一布局内是常数,19 个训练布局 = 几何块只有 19
    个有效样本,却要拟合 17 个系数。样本内成绩可以纯靠"记住这是第几号布局"拿到,
    那不是几何泛化。留一布局是唯一能把两者分开的测法。
    """
    pred = np.zeros_like(Y, dtype=np.float64)
    for l in np.unique(LF):
        te = LF == l
        tr = ~te
        mus, sds = _zscore_fit(S[tr])
        Xtr = (S[tr] - mus) / sds
        Xte = (S[te] - mus) / sds
        if use_geo:
            mug, sdg = _zscore_fit(G[tr])
            Xtr = np.hstack([Xtr, (G[tr] - mug) / sdg])
            Xte = np.hstack([Xte, (G[te] - mug) / sdg])
        W = _ridge_fit(Xtr, Y[tr].astype(np.float64), lam)
        pred[te] = _ridge_pred(W, Xte)
    return rel_err(pred, Y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-npz", required=True)
    ap.add_argument("--npz", action="append", default=[], help="评测集,可重复")
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--lam", type=float, default=1.0, help="(已由 --lam-sweep 取代)")
    ap.add_argument("--lam-sweep", default="1,10,100,1000",
                    help="留一布局 CV 上扫的岭系数,取平均误差最小者")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    S0, G0, Y0, LF0, AR0, scale, cell0 = build_table(a.train_npz, a.k, None)
    print(f"训练集 {cell0}: {len(S0)} 场 / {len(set(LF0.tolist()))} 布局, "
          f"状态特征 {S0.shape[1]} 维, 几何特征 {G0.shape[1]} 维, "
          f"reward_scale={scale:.3f}")

    # --- 主判据:留一布局 CV(样本内成绩不作判据,见 loo_layout 的说明) -------
    hs = [h for h in (1, 3, 5, 10) if h <= a.k]
    lams = [float(x) for x in a.lam_sweep.split(",")]
    print("\n=== 留一布局交叉验证(训练集内,19 布局逐个留出) ===")
    print("  λ      仅状态(h=1/3/5/10)          状态+几何(h=1/3/5/10)")
    loo_rows = {}
    for lam in lams:
        e_s = loo_layout(S0, G0, Y0, LF0, lam, False)
        e_sg = loo_layout(S0, G0, Y0, LF0, lam, True)
        loo_rows[lam] = (e_s.tolist(), e_sg.tolist())
        f = lambda e: " ".join(f"{e[h - 1]:6.3f}" for h in hs)
        print(f"{lam:7.1f}   {f(e_s)}      {f(e_sg)}")
    best_lam = min(lams, key=lambda l: np.mean(loo_rows[l][1]))
    e_s_b, e_sg_b = (np.asarray(loo_rows[best_lam][0]),
                     np.asarray(loo_rows[best_lam][1]))
    gain = float(np.mean(e_sg_b) / max(1e-12, np.mean(e_s_b)))
    verdict = ("信息够,瓶颈在编码通道 -> 做 F1/F2" if gain <= 0.85 else
               "几何信息只有边际作用 -> 先查噪声下界" if gain < 1.0 else
               "几何信息不足以解释跨布局差异 -> F1/F2 作废")
    print(f"\n留一布局 λ*={best_lam}: 加几何后误差比值 = {gain:.3f}  -> {verdict}")

    mus, sds = _zscore_fit(S0)
    mug, sdg = _zscore_fit(G0)
    Zs0 = (S0 - mus) / sds
    Zg0 = (G0 - mug) / sdg
    W_s = _ridge_fit(Zs0, Y0.astype(np.float64), best_lam)
    W_sg = _ridge_fit(np.hstack([Zs0, Zg0]), Y0.astype(np.float64), best_lam)

    report: dict = {"k": a.k, "lam": best_lam, "reward_scale": scale,
                    "geo_keys": list(GEO_KEYS), "cells": {},
                    "loo": {str(k): v for k, v in loo_rows.items()},
                    "loo_gain": gain, "verdict": verdict}

    for path in [a.train_npz] + a.npz:
        S, G, Y, LF, AR, _, cname = build_table(path, a.k, scale)
        Zs = (S - mus) / sds
        Zg = (G - mug) / sdg
        e_s = rel_err(_ridge_pred(W_s, Zs), Y)
        e_sg = rel_err(_ridge_pred(W_sg, np.hstack([Zs, Zg])), Y)
        nf, wn = noise_floor(Y, LF, AR)
        ratio = e_sg / np.where(e_s < 1e-12, 1.0, e_s)
        report["cells"][cname] = {
            "n": int(len(S)), "n_layouts": int(len(set(LF.tolist()))),
            "rel_S": e_s.tolist(), "rel_SG": e_sg.tolist(),
            "ratio": ratio.tolist(), "noise_floor": nf.tolist(),
            "noise_groups": int(wn)}
        print(f"\n=== {cname} [样本内拟合,不作判据] ({len(S)} 场, {len(set(LF.tolist()))} 布局) ===")
        print(" h   仅状态  状态+几何   比值   噪声下界")
        for h in hs:
            i = h - 1
            print(f"{h:2d}   {e_s[i]:6.3f}  {e_sg[i]:8.3f}  {ratio[i]:6.3f}  "
                  f"{nf[i]:8.3f}")

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(report, open(a.out, "w"), indent=2, ensure_ascii=False)
        print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
