# python/station_rl/wm_flow_curve.py
"""曲线目标 z 消融:目标改为整条流量曲线 h=1..15,看 z 是否被用到。

spec §12.4 第 1 步。为什么曲线目标能救世界模型:
- h=1 持续性基线 0.860 → 短视界强状态依赖 → 必须知道"现在人在哪",这只能来自 z
- 逐 h 预测需要每步的潜状态,只能由动力学逐步滚出来 → 展开路径第一次成为必需品
- 单点 h=15 的 z 消融显示 z 几乎没用(0.535 vs 0.558),是因为 90 秒后流量几乎由
  几何+牌决定。但曲线同时包含短、长视界,短视界必须依赖 z。

行序与 build_flow_curve_table 对齐:t0 -> h -> episode -> 出口。
"""
from __future__ import annotations

import argparse
import gc
import json
import os

import numpy as np
import torch

np.seterr(all="ignore")

from station_rl.cell_state import MAX_EXITS
from station_rl.cell_world_model import build_batch, load_cell_wm
from station_rl.train_cell_wm import DEFAULT_K, _CellsView, load_cells_data
from station_rl.wm_flow_ceiling import build_flow_curve_table
from station_rl.wm_flow_head import (group_softmax, r2_rel, predict, train_head,
                                     paired_bootstrap)

W_ENC = 0.074      # 编码器层面抖动带宽(2026-08-15 三编码器实测,L_geom)
CHUNK = 64


def encode_all_times(wm, npz_path, k):
    """-> (Z, C, HE, ne_of, N, T)。逐 t 把整批行编码一次并缓存。"""
    d = load_cells_data(npz_path, k=k)
    view = _CellsView(d)
    T, N = d["T_use"], len(d["sel"])
    geo = bool(getattr(wm, "geo_feat", False))
    Z, C, HE = {}, {}, {}
    ne_of = np.array([len(view(r, 0)["exit_ids"]) for r in range(N)], np.int64)
    for t in range(T):
        zs, cs, hs = [], [], []
        for i0 in range(0, N, CHUNK):
            rows = range(i0, min(i0 + CHUNK, N))
            cl = [view(r, t) for r in rows]
            acts = [d["actions"][r, min(t, T - 1)] for r in rows]
            sb, cb = build_batch(cl, acts, geo=geo)
            with torch.no_grad():
                zs.append(wm.encode_state(sb))
                c, h = wm.encode_ctx(cb)
                ei = torch.as_tensor(cb["exit_idx"])
                hx = h.index_select(0, ei.reshape(-1)).reshape(*ei.shape, -1)
                # 填充到固定 MAX_EXITS。`collate_cell_graphs` 只填到**本 chunk 内**
                # 的最大出口数,于是全是 4 出口布局的 chunk 给出 E=4、混合 chunk 给
                # 出 E=5,torch.cat 会炸(2026-08-15 在 wm_3b 上炸出来)。旧数据每个
                # chunk 恰好都含 5 出口布局,一直没暴露 —— 这是运气,不是正确。
                if hx.shape[1] < MAX_EXITS:
                    pad = torch.zeros(hx.shape[0], MAX_EXITS - hx.shape[1],
                                      hx.shape[2], dtype=hx.dtype)
                    hx = torch.cat([hx, pad], dim=1)
            cs.append(c)
            hs.append(hx)
        Z[t], C[t], HE[t] = torch.cat(zs), torch.cat(cs), torch.cat(hs)
        print("    编码 t=%d/%d" % (t, T - 1), flush=True)
    return Z, C, HE, ne_of, N, T


def rollout_sequence(wm, z0, C, t0, horizon):
    """返回从 t0 到 t0+horizon 每一步的潜状态,zs[h] = z at t0+h。"""
    zs = [z0]
    z = z0
    with torch.no_grad():
        for i in range(horizon):
            z, _, _, _ = wm.step(z, C[t0 + i])
            zs.append(z)
    return zs


def build_curve_arms(wm, npz_path, k, horizon):
    """-> {name: {X, Y, G, LF, H, cur}}。所有臂共享同一次编码。

    特征: [z_slot ‖ c_t0+h ‖ h_exit@t0+h,j ‖ h_norm ‖ j_norm]
    其中 z_slot 因臂而异,其余特征各臂相同。
    """
    curve = build_flow_curve_table(npz_path, k, horizon)
    Z, C, HE, ne_of, N, T = encode_all_times(wm, npz_path, k)
    _d = load_cells_data(npz_path, k=k)
    # 只要这两列,其余(cells_raster 等)立刻放掉 —— 同一个 npz 在本函数里被载入
    # 三次(建表/编码/这里),不释放会把瞬时峰值叠到 3 倍。
    d_lidx = np.asarray(_d["layout_idx"])
    d_sel = np.asarray(_d["sel"], np.int64)
    del _d
    gc.collect()
    n_t0 = curve["n_t0"]

    # 提前算好 alt 映射(同布局另一 episode)
    lay_of = np.array([int(d_lidx[d_sel[r]]) for r in range(N)], np.int64)
    rng = np.random.default_rng(0)
    alt = np.zeros(N, np.int64)
    for r in range(N):
        pool = np.where(lay_of == lay_of[r])[0]
        pool = pool[pool != r]
        alt[r] = int(rng.choice(pool) if len(pool) else r)

    # 展开所有起始点的完整序列
    Z_rolled = {}
    for t0 in range(n_t0):
        Z_rolled[t0] = rollout_sequence(wm, Z[t0], C, t0, horizon)
        print("    展开 t0=%d" % t0, flush=True)

    # 转成 numpy 方便索引
    z_dim = Z[0].shape[1]
    c_dim = C[0].shape[1]
    h_dim = HE[0].shape[2]
    Z_np = np.stack([Z[t].numpy() for t in range(T)], 0)        # [T, N, z_dim]
    C_np = np.stack([C[t].numpy() for t in range(T)], 0)        # [T, N, c_dim]
    HE_np = np.stack([HE[t].numpy() for t in range(T)], 0)      # [T, N, ne_max, h_dim]
    Zr_np = np.zeros((n_t0, horizon + 1, N, z_dim), np.float32)
    for t0 in range(n_t0):
        for h in range(horizon + 1):
            Zr_np[t0, h] = Z_rolled[t0][h].numpy()

    # 索引向量
    idx_r = curve["idx_r"]                       # [n_rows]
    idx_t0 = curve["idx_t0"]                     # [n_rows]
    idx_h = curve["H"]                           # [n_rows], 1-indexed
    idx_j = curve["idx_j"]                       # [n_rows]
    n_rows = len(idx_r)
    target_t = idx_t0 + idx_h                    # [n_rows]

    # 公共特征(各臂相同):c, h_exit, h_norm, j_norm
    c_feat = C_np[target_t, idx_r]               # [n_rows, c_dim]
    he_feat = HE_np[target_t, idx_r, idx_j]      # [n_rows, h_dim]
    h_norm = (idx_h / np.float32(horizon)).reshape(-1, 1)   # [n_rows, 1]
    j_norm = (idx_j / np.maximum(1, ne_of[idx_r]).astype(np.float32)).reshape(-1, 1)
    base = np.hstack([c_feat, he_feat, h_norm, j_norm])     # [n_rows, c_dim+h_dim+2]

    # 各臂 z_slot
    z_slots = {
        "Rk":   Zr_np[idx_t0, idx_h, idx_r],        # 滚出来的 z
        "D1k":  Z_np[idx_t0, idx_r],                 # 起始 z(不变)
        "Ok":   Z_np[target_t, idx_r],               # 真值 z@t0+h
        "Z0k":  np.zeros((n_rows, z_dim), np.float32),
        "Zshk": Z_np[idx_t0, alt[idx_r]],            # 同布局另一 episode 的 z
    }

    names = tuple(z_slots.keys())
    out = {}
    for n in names:
        X = np.hstack([z_slots[n], base]).astype(np.float32)
        if len(X) != n_rows:
            raise RuntimeError("%s 行数不对齐:%d vs %d" % (n, len(X), n_rows))
        out[n] = {"X": X, "Y": curve["y_share"].astype(np.float32).ravel(),
                  "cur": curve["cur_share"].astype(np.float32).ravel(),
                  "G": curve["G"].astype(np.int64),
                  "H": idx_h.copy(), "LF": curve["lf"]}
    return out


def calibrated_persistence_curve(tr, ds):
    """逐视界拟合 a_h·cur + b_h。"""
    h_vals = np.unique(tr["H"])
    pred = np.zeros(len(ds["Y"]), np.float32)
    for h in h_vals:
        tr_m = tr["H"] == h
        ds_m = ds["H"] == h
        x, y = tr["cur"][tr_m].astype(np.float64), tr["Y"][tr_m].astype(np.float64)
        A = np.stack([x, np.ones_like(x)], 1)
        coef = np.linalg.lstsq(A, y, rcond=None)[0]
        pred[ds_m] = (coef[0] * ds["cur"][ds_m].astype(np.float64)
                      + coef[1]).astype(np.float32)
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", required=True)
    ap.add_argument("--train-npz", required=True)
    ap.add_argument("--eval-npz", required=True, metavar="TAG=PATH",
                    action="append",
                    help="可重复。多格共用**同一批**预测头 —— 头只训一次,"
                         "省掉逐格重训(每格 5 臂 × 3 种子 × 6000 步),而且各格的"
                         "成绩来自逐位相同的头,格间差异不含头种子噪声")
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--z-dim", type=int, default=64)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    cells = [t.split("=", 1) for t in a.eval_npz]
    wm = load_cell_wm(a.wm, z_dim=a.z_dim)
    wm.eval()
    print("[曲线特征] 训练集")
    tr_arms = build_curve_arms(wm, a.train_npz, a.k, a.horizon)

    # **先把所有头训完,再逐格评测。** 本机物理内存 17 GB,而每格的 5 个臂特征
    # 各 1 GB 量级(train 478k 行 × 162 维 × 5 臂),四格同时驻留会把机器打死
    # (2026-08-15 实际发生:并行三个进程冲到 80 GB)。头本身很小(162→64→1),
    # 存下来逐格复用既省算力又不占内存。
    ARMS = ("Rk", "D1k", "Ok", "Z0k", "Zshk")
    heads = {}
    for n in ARMS:
        heads[n] = [train_head(tr_arms[n], s, steps=a.steps, hidden=a.hidden,
                               weight_decay=a.weight_decay, log_every=0)
                    for s in range(a.seeds)]
        print("  头训完 %s(%d 个种子)" % (n, a.seeds), flush=True)
    tr_D1k = tr_arms["D1k"]                    # 标定持续性基线要用,只留这一个臂
    del tr_arms
    gc.collect()

    RES, var_y = {}, {}
    for tag, path in cells:
        print("[曲线特征] %s" % tag, flush=True)
        ev = build_curve_arms(wm, path, a.k, a.horizon)
        base = calibrated_persistence_curve(tr_D1k, ev["D1k"])
        var_y[tag] = float(np.var(ev["D1k"]["Y"]))
        print("\n留出集 %s:样本 %d  Var(Y)=%.4f  标定持续性 R²=%.3f"
              % (tag, len(base), var_y[tag], r2_rel(base, ev["D1k"]["Y"])[0]),
              flush=True)
        RES[tag] = {}
        for n in ARMS:
            rs = []
            for s, (head, norm) in enumerate(heads[n]):
                p = predict(head, norm, ev[n])
                h_perf = {}
                for h in range(1, a.horizon + 1):
                    m = ev[n]["H"] == h
                    h_perf["h%d" % h] = r2_rel(p[m], ev[n]["Y"][m])[0]
                d, _, _ = paired_bootstrap(p, base, ev[n]["Y"], ev[n]["LF"], seed=s)
                rs.append((r2_rel(p, ev[n]["Y"])[0], h_perf,
                           d / max(1e-12, var_y[tag])))
            RES[tag][n] = {
                "r2_mean": float(np.mean([r[0] for r in rs])),
                "r2_per_h": {h: float(np.mean([r[1][h] for r in rs]))
                             for h in ["h%d" % i for i in range(1, a.horizon + 1)]},
                "W_head": float(max(r[0] for r in rs) - min(r[0] for r in rs)),
                "vs_base_norm": float(np.mean([r[2] for r in rs]))}
            print("  [%s] %-4s 总体 R²=%7.3f (W_head %.3f)  相对基线归一 %+.3f"
                  % (tag, n, RES[tag][n]["r2_mean"], RES[tag][n]["W_head"],
                     RES[tag][n]["vs_base_norm"]), flush=True)
        del ev, base
        gc.collect()

    out_cells = {}
    for tag, _ in cells:
        res = RES[tag]
        D1k, Z0k = res["D1k"]["r2_mean"], res["Z0k"]["r2_mean"]
        Zshk = res["Zshk"]["r2_mean"]
        z_used = (D1k - max(Z0k, Zshk)) > W_ENC
        print("\n=== [%s] 曲线目标 z 消融 ===" % tag)
        print("  D1k %.3f | Z0k %.3f | Zshk %.3f" % (D1k, Z0k, Zshk))
        print("  D1k − max(消融) = %+.3f  vs W_enc %.3f  -> z %s"
              % (D1k - max(Z0k, Zshk), W_ENC,
                 "**确实被用到**" if z_used else "仍然基本没被用到"))
        print("  Rk − D1k = %+.3f (W_head %.3f) -> 动力学%s"
              % (res["Rk"]["r2_mean"] - D1k, res["Rk"]["W_head"],
                 "有贡献" if res["Rk"]["r2_mean"] - D1k > res["Rk"]["W_head"]
                 else "无贡献"))
        print("  逐视界 D1k vs Z0k:")
        for h in range(1, a.horizon + 1):
            hk = "h%d" % h
            d = res["D1k"]["r2_per_h"][hk] - res["Z0k"]["r2_per_h"][hk]
            print("    h=%2d  D1k %.3f  Z0k %.3f  差 %+.3f%s"
                  % (h, res["D1k"]["r2_per_h"][hk], res["Z0k"]["r2_per_h"][hk],
                     d, " *** z 被用到" if d > W_ENC else ""))
        v = ("z 在曲线目标上被用到" if z_used else "曲线目标仍不依赖 z")
        print("  === 预注册判读 -> %s ===" % v)
        out_cells[tag] = {"var_y": var_y[tag], "z_used": bool(z_used),
                          "arms": {n: {k: vv for k, vv in res[n].items()
                                       if k != "r2_per_h"} for n in res},
                          "r2_per_h": {n: res[n]["r2_per_h"] for n in res},
                          "verdict": v}

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump({"horizon": a.horizon, "W_enc": W_ENC, "wm": a.wm,
                   "train_npz": a.train_npz, "cells": out_cells},
                  open(a.out, "w"), indent=2, ensure_ascii=False)
        print("->", a.out)


if __name__ == "__main__":
    main()
