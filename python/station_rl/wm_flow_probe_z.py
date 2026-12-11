# python/station_rl/wm_flow_probe_z.py
"""Stage A(spec 2026-08-15-wm-exit-flow-decoder §5):**零训练**地问一句 ——
现有 ckpt 的 z 里,到底有没有"90 秒后各出口分到多少人流"这个信息?

为什么必须先做这一步
------------------
修复包 F1/F2/F3/F6/F10 五轮全废,根因是"先改模型、后测信息"。本轮反过来:先用
教师强制 + 岭回归量出 `[z ‖ c ‖ h_exit]` 的信息级上界,再决定要不要加解码头。
若 z 里根本没有,加头就是第六个无效修复。

目标定义**逐字复用** wm_flow_ceiling.build_flow_table(agg=1, horizon=15) ——
不在这里重写一份。obs 偏移量漂移已经犯过三次(见记忆 obs-offset-drift-bugs),
两处各写一份目标定义是同一类事故的温床。

四个臂(预注册,阈值写在跑之前)
  A1  [z ‖ c ‖ h_exit_j]   现有 z 有没有逐出口流量信息
  A2  [z ‖ h_exit_j]       c 有没有贡献
  A3  真值特征(= F13 上界)  量具自检,应落在 0.523 ± 0.03
  A4  持续性基线            量具自检,应落在 0.182 ± 0.03
判读:A3/A4 对不上 -> 先修量具,不许解释模型;A1 >= 0.30 -> 进 Stage B;
     0.15 <= A1 < 0.30 -> 进 Stage B 且加 z_dim 对照臂;A1 < 0.15 -> STOP。

h_exit_j 取自 **ctx 编码器**的出口节点嵌入。为什么不取 state 编码器的:ctx 图
清零了所有随时间变的列,所以 h_exit 只承载出口静态身份 + 指向它的动作边 —— 这
两样在规划时全程已知,想象展开到任意 h 都拿得到。state 图的出口嵌入含当前排队,
未来那一帧在推理时并不存在,拿它量上界会量出一个用不上的数。
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

np.seterr(all="ignore")   # macOS Accelerate BLAS 的假 divide-by-zero

from station_rl.cell_world_model import build_batch, load_cell_wm
from station_rl.train_cell_wm import DEFAULT_K, _CellsView, load_cells_data
from station_rl.wm_flow_ceiling import build_flow_table, loo


def collect_z_c_hexit(wm, npz_path: str, k: int, horizon: int, agg: int = 1):
    """-> (Z, C, HE, G) 前三个是 [n_samples, dim],G 是 (episode, 宏步) 的组号。

    G 干什么用:分配比例的正确读出是"在同一个 (episode, 宏步) 的各出口之间做
    masked softmax",所以下游训练需要知道哪些行属于同一组。探针里的岭回归不需要它。

    行序与 build_flow_table 逐行对齐。

    对齐靠的是**照抄同一套嵌套循环**(r -> t -> j)和同一个 `ne == 0` 跳过条件。
    返回后调用方必须断言行数相等 —— 这是唯一防止两边错位的护栏。
    """
    d = load_cells_data(npz_path, k=k)
    view = _CellsView(d)
    T = d["T_use"]
    geo = bool(getattr(wm, "geo_feat", False))
    Z, C, HE, G = [], [], [], []
    gid = 0
    for r in range(len(d["sel"])):
        for t in range(T - agg - horizon):
            c_t = view(r, t)
            ne = len(c_t["exit_ids"])
            if ne == 0:
                continue
            acts = [d["actions"][r, min(t, T - 1)]]
            sb, cb = build_batch([c_t], acts, geo=geo)
            with torch.no_grad():
                z = wm.encode_state(sb)                     # [1, z_dim]
                c, h = wm.encode_ctx(cb)                    # [1, c_dim], [B*N, H]
                ei = torch.as_tensor(cb["exit_idx"])        # [1, MAX_EXITS]
                h_exit = h.index_select(0, ei.reshape(-1)).reshape(*ei.shape, -1)
            zn, cn = z[0].numpy(), c[0].numpy()
            for j in range(ne):
                Z.append(zn)
                C.append(cn)
                HE.append(h_exit[0, j].numpy())
                G.append(gid)
            gid += 1
        if (r + 1) % 40 == 0:
            print("    ...编码 %d/%d episode" % (r + 1, len(d["sel"])), flush=True)
    return (np.asarray(Z, np.float64), np.asarray(C, np.float64),
            np.asarray(HE, np.float64), np.asarray(G, np.int64))


#: 预注册的量具自检窗口(F13 实测值 ± 容差)
GAUGE = {"A3": (0.523, 0.03), "A4": (0.182, 0.03)}
#: 预注册的判读阈值
GO, PARTIAL = 0.30, 0.15


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--horizon", type=int, default=15, help="宏步;15 = 90 仿真秒")
    ap.add_argument("--z-dim", type=int, default=64)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    wm = load_cell_wm(a.wm, z_dim=a.z_dim)
    wm.eval()
    print("ckpt flags: pool_keep_scale=%s geo_feat=%s rgcn_layers=%s coarse_k=%s"
          % (wm.pool_keep_scale, wm.geo_feat,
             getattr(wm, "rgcn_layers", "?"), getattr(wm, "coarse_k", "?")))

    print("[1/2] 造流量目标表(复用 F13 量具, agg=1, horizon=%d)" % a.horizon)
    T = build_flow_table(a.npz, a.k, 1, a.horizon)
    Y, LF = T["y_share"], T["lf"]
    print("    样本 %d  布局 %d  目标 std %.5f"
          % (len(Y), len(set(LF.tolist())), float(Y.std())))

    print("[2/2] 教师强制编码 z / c / h_exit")
    Z, C, HE, _G = collect_z_c_hexit(wm, a.npz, a.k, a.horizon)
    if len(Z) != len(Y):
        raise RuntimeError("行数不对齐:z 侧 %d,目标侧 %d —— 循环结构漂了,"
                           "先修对齐再看数" % (len(Z), len(Y)))
    print("    z %s  c %s  h_exit %s" % (Z.shape, C.shape, HE.shape))

    arms = {
        "A1 [z‖c‖h_exit]": [Z, C, HE],
        "A2 [z‖h_exit]": [Z, HE],
        "A3 真值特征(F13 上界)": [T["state"], T["own"], T["width"],
                            T["demand"], T["act"]],
        "A4 持续性基线": [T["cur_share"]],
    }
    res = {}
    print("\n=== 分配比例 @ h=%d 宏步(%d 秒),留一布局 CV ===" % (a.horizon, a.horizon * 6))
    for name, blocks in arms.items():
        r2, rel = loo(blocks, Y, LF)
        res[name] = {"r2": r2, "rel": rel}
        print("  %-24s R²=%7.3f  相对误差=%6.3f" % (name, r2, rel))

    # --- 量具自检先行:对不上就不许解释模型 -------------------------------
    gauge_ok, gauge_msg = True, []
    for tag, (exp, tol) in GAUGE.items():
        got = next(v["r2"] for kk, v in res.items() if kk.startswith(tag))
        ok = abs(got - exp) <= tol
        gauge_ok &= ok
        gauge_msg.append("%s 实测 %.3f vs 预期 %.3f±%.3f %s"
                         % (tag, got, exp, tol, "OK" if ok else "**偏离**"))
    print("\n量具自检: " + "; ".join(gauge_msg))

    a1 = res["A1 [z‖c‖h_exit]"]["r2"]
    if not gauge_ok:
        verdict = "量具偏离 -> 先修量具,本轮 A1 数值暂不采信"
    elif a1 >= GO:
        verdict = "A1 >= %.2f -> 信息在 z 里,进 Stage B(lambda_flow=0.5)" % GO
    elif a1 >= PARTIAL:
        verdict = ("%.2f <= A1 < %.2f -> 信息部分在,进 Stage B 且加 --z-dim 96 对照臂"
                   % (PARTIAL, GO))
    else:
        verdict = "A1 < %.2f -> **STOP**,z 没留住信息,问题在表征不在解码" % PARTIAL
    print("A1 = %.3f  ->  %s" % (a1, verdict))
    print("参照:A3 上界 %.3f,A4 持续性 %.3f,c 的贡献 %+.3f"
          % (res["A3 真值特征(F13 上界)"]["r2"], res["A4 持续性基线"]["r2"],
             a1 - res["A2 [z‖h_exit]"]["r2"]))

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump({"horizon": a.horizon, "n": len(Y), "arms": res,
                   "gauge_ok": bool(gauge_ok), "gauge": gauge_msg,
                   "a1": a1, "verdict": verdict},
                  open(a.out, "w"), indent=2, ensure_ascii=False)
        print("->", a.out)


if __name__ == "__main__":
    main()
