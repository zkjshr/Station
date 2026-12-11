# python/station_rl/wm_flow_rollout.py
"""展开 vs 直接:流量预测到底用了世界模型的**动力学**,还是只用了它的**编码器**?

为什么这件事决定第三章的措辞
--------------------------
2026-08-15 三编码器复测抓到一个反例:enc2 的想象展开是发散的(h=10 的 cum_mse
0.551 > cum_var 0.432,比猜均值还差),但它的流量主门成绩却是三者最好之一
(L_geom 0.493 / L_scale 0.402)。这说明当前的流量预测走的是 z_t 这个**表征**,
跟动力学质量无关 —— 那就不能叫"世界模型的预测能力"。

四个臂,**只有潜状态那一格不同**,其余输入(c 与出口嵌入)全部取自同一时刻,
这样差异才能归因到潜状态本身而不是旁路信息:

  D0  [z_t          ‖ c_t     ‖ h_exit_t   ]   此前一直报的配置
  D1  [z_t          ‖ c_{t+h} ‖ h_exit_{t+h}]  直接预测,上下文对齐到解码时刻
  R   [z_t 滚 h 步  ‖ c_{t+h} ‖ h_exit_{t+h}]  真正的想象展开
  O   [z_true_{t+h} ‖ c_{t+h} ‖ h_exit_{t+h}]  "展开完美"时的天花板(教师强制)

预注册判读(写在跑之前,事后不许移动;带宽用**编码器层面**的 W_enc=0.074)
  R >= D1 - W_enc                  -> 展开不劣于直接,**可以叫世界模型**
  O - R > W_enc 且 O >= D1 - W_enc -> 解码设计没问题,**纯粹是动力学退化** -> 修 dynamics
  O < D1 - W_enc                   -> 单个未来潜状态本身装不下流量信息
                                      (z_t 反而含更多轨迹信息)-> 该改**解码器输入**
                                      (喂潜状态序列),而不是改动力学
  R < D1 - W_enc 且 O < D1 - W_enc -> 两条都要改

效率:ctx/state 图按 (row, t) 只建一次(20 个 t × N 行),展开阶段是纯张量运算。
朴素写法会为每个 (r, t0) 重建 15 张图,建图量多 3.75 倍。
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

np.seterr(all="ignore")

from station_rl.cell_world_model import build_batch, load_cell_wm
from station_rl.train_cell_wm import DEFAULT_K, _CellsView, load_cells_data
from station_rl.wm_flow_ceiling import build_flow_table

CHUNK = 64


def encode_all_times(wm, npz_path: str, k: int):
    """-> (Z, C, HE, ne_of_row, n_rows, T)。逐 t 把整批行编码一次并缓存。"""
    d = load_cells_data(npz_path, k=k)
    view = _CellsView(d)
    T, N = d["T_use"], len(d["sel"])
    geo = bool(getattr(wm, "geo_feat", False))
    Z, C, HE = {}, {}, {}
    ne_of = [len(view(r, 0)["exit_ids"]) for r in range(N)]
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
            cs.append(c)
            hs.append(hx)
        Z[t], C[t], HE[t] = torch.cat(zs), torch.cat(cs), torch.cat(hs)
        print("    编码 t=%d/%d" % (t, T - 1), flush=True)
    return Z, C, HE, ne_of, N, T


def rollout(wm, z0, C, t0: int, horizon: int):
    """用**已知动作**把潜状态从 t0 滚到 t0+horizon。规划时动作是已知量。"""
    z = z0
    with torch.no_grad():
        for i in range(horizon):
            z, _, _, _ = wm.step(z, C[t0 + i])
    return z


def build_arms(wm, npz_path: str, k: int, horizon: int):
    """-> (arms: dict[name] = X, Y, cur, G, LF)。行序与 build_flow_table 一致(r->t->j)。"""
    T_tab = build_flow_table(npz_path, k, 1, horizon)
    Z, C, HE, ne_of, N, T = encode_all_times(wm, npz_path, k)
    _d = load_cells_data(npz_path, k=k)
    d_lidx, d_sel = _d["layout_idx"], _d["sel"]
    n_t0 = T - 1 - horizon                      # = range(T - agg - horizon), agg=1
    Zr = {}
    for t0 in range(n_t0):
        Zr[t0] = rollout(wm, Z[t0], C, t0, horizon)
        print("    展开 t0=%d -> t0+%d" % (t0, horizon), flush=True)
    # Z0 / Zsh 是**必需的消融**:四个主臂全落在 0.56 附近且差异远小于 W_enc,
    # 那既可能是"动力学保住了信息",也可能是"解码器压根没用 z、全靠 h_exit 里的
    # 布局身份"。不排除后者,"可以叫世界模型"这个判读就是空的。
    #   Z0  潜状态置零        -> z 到底贡献了多少
    #   Zsh 潜状态换成同布局另一 episode 的 z(同时刻)-> z 里的 episode 级状态是否被用到
    names = ("D0", "D1", "R", "O", "Z0", "Zsh")
    lay_of = [int(d_lidx[d_sel[r]]) for r in range(N)]
    same_lay = {}
    for r in range(N):
        same_lay.setdefault(lay_of[r], []).append(r)
    rng = np.random.default_rng(0)
    alt = {}
    for r in range(N):
        pool = [x for x in same_lay[lay_of[r]] if x != r] or [r]
        alt[r] = int(rng.choice(pool))
    rows = {n: [] for n in names}
    G, gid = [], 0
    for r in range(N):
        ne = ne_of[r]
        if ne == 0:
            continue
        for t0 in range(n_t0):
            td = t0 + horizon
            slots = {"D0": (Z[t0][r], C[t0][r], HE[t0][r]),
                     "D1": (Z[t0][r], C[td][r], HE[td][r]),
                     "R": (Zr[t0][r], C[td][r], HE[td][r]),
                     "O": (Z[td][r], C[td][r], HE[td][r]),
                     "Z0": (torch.zeros_like(Z[t0][r]), C[td][r], HE[td][r]),
                     "Zsh": (Z[t0][alt[r]], C[td][r], HE[td][r])}
            for j in range(ne):
                for n in names:
                    z, c, hx = slots[n]
                    rows[n].append(torch.cat([z, c, hx[j]]).numpy())
                G.append(gid)
            gid += 1
    out = {}
    Y = T_tab["y_share"].astype(np.float32).ravel()
    for n in names:
        X = np.asarray(rows[n], np.float32)
        if len(X) != len(Y):
            raise RuntimeError("%s 行数不对齐:%d vs %d" % (n, len(X), len(Y)))
        out[n] = {"X": X, "Y": Y, "cur": T_tab["cur_share"].astype(np.float32).ravel(),
                  "G": np.asarray(G, np.int64), "LF": T_tab["lf"]}
    return out


W_ENC = 0.074      # 编码器层面抖动带宽(2026-08-15 三编码器实测,L_geom)


def main():
    from station_rl.wm_flow_head import (calibrated_persistence, paired_bootstrap,
                                         predict, r2_rel, train_head)
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", required=True)
    ap.add_argument("--train-npz", required=True)
    ap.add_argument("--eval-npz", required=True, metavar="TAG=PATH")
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--z-dim", type=int, default=64)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    tag, path = a.eval_npz.split("=", 1)
    wm = load_cell_wm(a.wm, z_dim=a.z_dim)
    wm.eval()
    print("[臂特征] 训练集")
    tr_arms = build_arms(wm, a.train_npz, a.k, a.horizon)
    print("[臂特征] %s" % tag)
    ev_arms = build_arms(wm, path, a.k, a.horizon)

    base = calibrated_persistence(tr_arms["D1"], ev_arms["D1"])
    var_y = float(np.var(ev_arms["D1"]["Y"]))
    print("\n留出集 %s:样本 %d  Var(Y)=%.4f  标定持续性 R²=%.3f"
          % (tag, len(base), var_y, r2_rel(base, ev_arms["D1"]["Y"])[0]))

    res, preds = {}, {}
    for n in ("D0", "D1", "R", "O", "Z0", "Zsh"):
        r2s, pn = [], []
        preds[n] = []
        for s in range(a.seeds):
            head, norm = train_head(tr_arms[n], s, steps=a.steps, hidden=a.hidden,
                                    weight_decay=a.weight_decay, log_every=0)
            p = predict(head, norm, ev_arms[n])
            preds[n].append(p)
            r2s.append(r2_rel(p, ev_arms[n]["Y"])[0])
            d, _, _ = paired_bootstrap(p, base, ev_arms[n]["Y"], ev_arms[n]["LF"],
                                       seed=s)
            pn.append(d / var_y)
        res[n] = {"r2_mean": float(np.mean(r2s)), "r2_seeds": r2s,
                  "W_head": float(max(r2s) - min(r2s)),
                  "vs_base_norm": float(np.mean(pn))}
        print("  %-3s R²=%7.3f (W_head %.3f)  相对基线归一 %+.3f"
              % (n, res[n]["r2_mean"], res[n]["W_head"], res[n]["vs_base_norm"]))

    D1, R, O = res["D1"]["r2_mean"], res["R"]["r2_mean"], res["O"]["r2_mean"]
    Z0, ZSH = res["Z0"]["r2_mean"], res["Zsh"]["r2_mean"]
    print("\n=== 前置消融:z 到底有没有被用到 ===")
    print("  D1 %.3f | z 置零 %.3f | z 换同布局他 episode %.3f" % (D1, Z0, ZSH))
    z_used = (D1 - max(Z0, ZSH)) > W_ENC
    print("  D1 − max(消融) = %+.3f  vs W_enc %.3f  -> z %s"
          % (D1 - max(Z0, ZSH), W_ENC, "确实被用到" if z_used else "**基本没被用到**"))
    if not z_used:
        print("  !! 主臂判读作废:四臂无差异是因为预测不依赖潜状态,"
              "而不是因为动力学保住了信息")
    print("\n=== 预注册判读(带宽 W_enc=%.3f)===" % W_ENC)
    print("  D1 直接 %.3f | R 展开 %.3f | O 完美展开 %.3f" % (D1, R, O))
    print("  R − D1 = %+.3f    O − R = %+.3f    O − D1 = %+.3f"
          % (R - D1, O - R, O - D1))
    if R >= D1 - W_ENC:
        v = "展开不劣于直接 -> **可以叫世界模型**(展开路径可用)"
    elif O - R > W_ENC and O >= D1 - W_ENC:
        v = "解码没问题、纯粹动力学退化 -> **修 dynamics**"
    elif O < D1 - W_ENC:
        v = ("单个未来潜状态装不下流量信息(z_t 含更多轨迹信息)-> "
             "**改解码器输入为潜状态序列**")
    else:
        v = "动力学与解码**两条都要改**"
    print("  ->", v)

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump({"eval": tag, "horizon": a.horizon, "var_y": var_y,
                   "W_enc": W_ENC, "arms": res, "verdict": v},
                  open(a.out, "w"), indent=2, ensure_ascii=False)
        print("->", a.out)


if __name__ == "__main__":
    main()
