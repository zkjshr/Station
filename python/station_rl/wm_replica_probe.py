# python/station_rl/wm_replica_probe.py
"""2a:用**副本对照组**测量潜状态的真实可得空间。

要回答什么
--------
出口分配比例目标上,潜状态 z 的可得空间此前测出只有 0.027(L_geom),比判据带宽
0.074 还小 —— 但那个 0.027 是在**混淆的数据**上算的:旧采集里环境种子与策略种子
都由 episode 序号决定,换 episode 就同时换了人群实现和动作序列,所以「同布局、同
动作、不同人群」的对照组只能靠"碰巧共享动作序列"凑出 51/319 组。

副本采集(`collect_cells --replicas R`)把两个种子解耦:同组只换环境种子(人群实现
+ 热点圆心),策略种子不变。对开环臂动作序列逐位相同,对照组第一次是**设计出来的**
而不是碰巧的。于是:

    z 的可得空间 = R²上限(episode 身份) − R²上限(副本组身份)

前者知道"这一次人群到底怎么走",后者只知道"哪个布局 + 哪条动作序列"。差值就是
人群状态实现携带、而(布局, 动作)不携带的那部分信息 —— z 唯一能挣钱的地方。

护栏(顺序不能颠倒)
  1. 先逐臂验证"同组动作序列真的逐位相同",不同的臂**必须排除**。反应式臂(rule)
     与依赖热点的臂(oracle_detour)会变,那不是 bug,但它们不能当对照组。
  2. 再看"同组目标是否真的不同":若副本之间出口流量曲线几乎一样,说明环境种子没
     带来实质差异,空间小是**仿真器的**性质而不是数据组织的问题,结论完全不同。
  3. 最后才报空间。
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

np.seterr(all="ignore")

from station_rl.train_cell_wm import DEFAULT_K, load_cells_data
from station_rl.wm_flow_ceiling import build_flow_curve_table


def var_ceiling(Y, keys):
    """按 keys 分组取组均值当预测 -> R² 上限。零训练,是任何模型的天花板。"""
    key = np.stack(keys, 1)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    m = np.bincount(inv, weights=Y) / np.bincount(inv)
    return 1.0 - ((m[inv] - Y) ** 2).mean() / max(1e-12, np.var(Y)), len(m)


def check_action_identity(npz_path, k):
    """-> {arm: {"groups":n, "identical":n, "ok":bool}}。同副本组动作是否逐位相同。"""
    raw = np.load(npz_path, allow_pickle=True)
    if "replica_group_per_episode" not in raw.files:
        raise SystemExit("这份 npz 没有 replica_group_per_episode —— 不是副本采集的数据。"
                         "用 collect_cells --replicas R 重采。")
    rg = raw["replica_group_per_episode"]
    arm = raw["arm_per_episode"]
    acts = raw["actions"]
    out = {}
    for a in sorted(set(arm.tolist())):
        n_g = n_id = 0
        for g in sorted(set(rg[arm == a].tolist())):
            idx = np.where((rg == g) & (arm == a))[0]
            if len(idx) < 2:
                continue
            n_g += 1
            ref = acts[idx[0]]
            if all(np.array_equal(acts[i], ref) for i in idx[1:]):
                n_id += 1
        out[a] = {"groups": n_g, "identical": n_id,
                  "ok": bool(n_g > 0 and n_id == n_g)}
    return out


def residual_ridge(wm, npz_path, k, horizon, curve, keep, grp, j, h, Y, lay):
    """潜状态能挣到 0.198 里的**哪一部分**?对副本组内残差做留一布局岭回归。

    为什么残差检验能干净地隔离 z(不需要任何训练)
    ------------------------------------------
    0.198 是用"episode 身份"当预测算出来的**上界**,里面混着 t0 之后才发生的随机性 ——
    那部分任何编码器都不可能知道。要分离出"t0 时刻的状态真能提供多少",就看:

        残差 = Y − 该 (副本组, 出口, 视界) 的组均值

    关键性质:ctx 图清零了所有随时间变的列,所以 `c` 与出口嵌入 `h_exit` 只依赖
    (布局, 动作序列) —— 在同一个副本组内它们**逐位恒定**。于是它们对残差的预测能力
    恒等于 0,残差上任何非零的 R² 都只能来自 z。不必再做消融臂来排除旁路。

    留一布局:残差虽已去掉组均值,但"哪个布局"仍可能被岭回归当身份用。
    """
    from station_rl.wm_ceiling_probe import _ridge_fit, _ridge_pred, _zscore_fit
    from station_rl.wm_flow_curve import encode_all_times
    Z, C, HE, ne_of, N, T = encode_all_times(wm, npz_path, k)
    z_np = np.stack([Z[t].numpy() for t in range(T)], 0)
    zt0 = z_np[curve["idx_t0"][keep], curve["idx_r"][keep]]     # t0 时刻的潜状态

    key = np.stack([grp, j, h], 1)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    cnt = np.bincount(inv)
    mu = np.bincount(inv, weights=Y) / cnt
    resid = Y - mu[inv]
    multi = cnt[inv] >= 2          # 单副本组的残差恒为 0,带上会稀释分母
    print("\n=== 残差检验:z 能挣到上界里的哪一部分(留一布局岭回归)===")
    print("  残差样本 %d(仅含≥2 副本的组),残差方差 %.5f = 总方差的 %.1f%%"
          % (int(multi.sum()), float(resid[multi].var()),
             100.0 * resid[multi].var() / max(1e-12, Y[multi].var())))
    best = None
    for lam in (1.0, 10.0, 100.0, 1000.0):
        pred = np.zeros(int(multi.sum()))
        Xa, Ya, La = zt0[multi], resid[multi], lay[multi]
        for l in np.unique(La):
            te, tr = La == l, La != l
            m_, s_ = _zscore_fit(Xa[tr])
            W = _ridge_fit((Xa[tr] - m_) / s_, Ya[tr].reshape(-1, 1), lam)
            pred[te] = _ridge_pred(W, (Xa[te] - m_) / s_).ravel()
        r2 = 1.0 - ((pred - Ya) ** 2).mean() / max(1e-12, Ya.var())
        if best is None or r2 > best[0]:
            best = (r2, lam)
    print("  z 对残差的 R² = %.3f (lam=%g)" % best)
    frac = max(0.0, best[0])
    print("  -> 折算到份额方差上 = 残差占比 %.3f × %.3f = **%.3f**"
          % (resid[multi].var() / max(1e-12, Y[multi].var()), frac,
             frac * resid[multi].var() / max(1e-12, Y[multi].var())))
    return {"resid_r2": float(best[0]), "lam": float(best[1]),
            "resid_var_frac": float(resid[multi].var() / max(1e-12, Y[multi].var())),
            "z_realizable_space": float(frac * resid[multi].var()
                                        / max(1e-12, Y[multi].var()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--wm", default="", help="给了就做残差检验:z 能挣到上界的哪一部分")
    ap.add_argument("--z-dim", type=int, default=64)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    print("=== 护栏 1:同副本组的动作序列是否逐位相同 ===")
    ident = check_action_identity(a.npz, a.k)
    for arm, r in ident.items():
        print("  %-16s 组 %3d  逐位相同 %3d  -> %s"
              % (arm, r["groups"], r["identical"],
                 "可作对照组" if r["ok"] else "**排除**(动作随人群变)"))
    good_arms = {arm for arm, r in ident.items() if r["ok"]}
    if not good_arms:
        raise SystemExit("没有任何臂的动作在副本间保持不变 —— 对照组不成立,先查 "
                         "episode_seeds 是否真的只动了环境种子。")

    curve = build_flow_curve_table(a.npz, a.k, a.horizon)
    d = load_cells_data(a.npz, k=a.k)
    raw = np.load(a.npz, allow_pickle=True)
    rg_ep = raw["replica_group_per_episode"]
    arm_ep = raw["arm_per_episode"]
    # 行 -> episode(sel 是"参与建表的 episode 下标")-> 组名 / 臂名
    ep_of_row = np.asarray(d["sel"], np.int64)[curve["idx_r"]]
    rg_row = rg_ep[ep_of_row]
    arm_row = arm_ep[ep_of_row]
    keep = np.isin(arm_row, list(good_arms))
    Y = curve["y_share"].ravel()[keep]
    j, h = curve["idx_j"][keep], curve["H"][keep]
    r_row = curve["idx_r"][keep]
    _, lay = np.unique(curve["lf"][keep], return_inverse=True)
    _, grp = np.unique(rg_row[keep], return_inverse=True)

    print("\n=== 护栏 2:副本之间目标是否真的不同 ===")
    # 同组同出口同视界的目标标准差 vs 全局标准差
    key = np.stack([grp, j, h], 1)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    cnt = np.bincount(inv)
    mu = np.bincount(inv, weights=Y) / cnt
    within = np.sqrt(np.bincount(inv, weights=(Y - mu[inv]) ** 2) / np.maximum(cnt, 1))
    multi = cnt[inv] >= 2
    # **不要用中位数。**份额目标大量饱和(恰为 0 或 1:2026-08-15 train 划分 67.9% 的行),
    # 于是过半数组的组内差异恰好是 0,中位数读出 0.0% —— 会把一份**合格**的副本数据
    # 判成「副本没差异」而误停。聚合量才与方差分解里的增量同义,用它做判据。
    okg = cnt >= 2
    agg = float((Y - mu[inv])[multi].var()) if multi.any() else 0.0
    ratio = agg / max(1e-12, float(Y.var()))
    print("  组内标准差:均值 %.4f  中位 %.4f  全局标准差 %.4f"
          % (float(within[okg].mean()) if okg.any() else 0.0,
             float(np.median(within[okg])) if okg.any() else 0.0, Y.std()))
    print("  组内完全无差异的组占比 %.1f%%(目标饱和所致,不是采集失败)"
          % (100.0 * float((within[okg] < 1e-12).mean()) if okg.any() else 0.0))
    print("  **聚合组内方差 / 总方差 = %.3f**(判据用这个;≈方差分解里 episode 相对副本组的增量)"
          % ratio)
    print("  参与的行 %d / %d,组数 %d,臂 %s"
          % (int(multi.sum()), len(Y), len(np.unique(grp)), sorted(good_arms)))
    if ratio < 1e-6:
        raise SystemExit("护栏 2 不过:副本之间目标逐位相同 -> 环境种子没起作用,先查 episode_seeds")

    print("\n=== 方差分解(零训练上限) ===")
    rows = []
    for name, keys in [
        ("布局×出口×视界              (纯静态)", (lay, j, h)),
        ("副本组×出口×视界            (布局+动作序列)", (grp, j, h)),
        ("episode×出口×视界           (完美 z)", (r_row, j, h)),
    ]:
        v, ng = var_ceiling(Y, keys)
        rows.append((name, v, ng))
        print("  %-44s R²上限=%.3f  (组数 %d)" % (name, v, ng))
    v_static, v_grp, v_ep = rows[0][1], rows[1][1], rows[2][1]
    space = v_ep - v_grp
    print("\n  动作序列贡献 = %.3f - %.3f = %+.3f" % (v_grp, v_static, v_grp - v_static))
    print("  **z 的可得空间 = %.3f - %.3f = %+.3f**" % (v_ep, v_grp, space))
    print("  旧(混淆)数据上的同一个量 = +0.027   判据带宽 W_enc = 0.074")

    print("\n=== 逐视界 ===")
    per_h = {}
    for hh in range(1, a.horizon + 1):
        m = h == hh
        if m.sum() < 10:
            continue
        vg, _ = var_ceiling(Y[m], (grp[m], j[m]))
        ve, _ = var_ceiling(Y[m], (r_row[m], j[m]))
        per_h[hh] = {"grp": float(vg), "ep": float(ve), "space": float(ve - vg)}
        print("  h=%2d  副本组上限 %.3f  完美z上限 %.3f  空间 %+.3f"
              % (hh, vg, ve, ve - vg))

    verdict = ("空间 > 0.074:份额目标有救,值得堵旁路+联合训练" if space > 0.074 else
               "空间 ≤ 0.074:份额目标即使有对照组也撑不起世界模型,转 3a 换目标")
    print("\n=== 判读(门槛 = 判据带宽 0.074,事前写定)===\n  ->", verdict)

    res = None
    if a.wm:
        from station_rl.cell_world_model import load_cell_wm
        wm = load_cell_wm(a.wm, z_dim=a.z_dim)
        wm.eval()
        res = residual_ridge(wm, a.npz, a.k, a.horizon, curve, keep,
                             grp, j, h, Y, lay)

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump({"npz": a.npz, "horizon": a.horizon,
                   "action_identity": ident, "good_arms": sorted(good_arms),
                   "ceiling_static": v_static, "ceiling_replica_group": v_grp,
                   "ceiling_episode": v_ep, "z_space": space,
                   "z_space_old_confounded": 0.027, "W_enc": 0.074,
                   "per_h": per_h, "verdict": verdict, "residual": res},
                  open(a.out, "w"), indent=2, ensure_ascii=False)
        print("->", a.out)


if __name__ == "__main__":
    main()