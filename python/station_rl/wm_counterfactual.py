"""B1 动作反事实保真度 —— 决策能力的前提。

为什么必须单独测（plan 2026-08-20 §0）
------------------------------------
优化布局与动态调度问的是「换一个动作会怎样」。而此前全部证据都是「给定**实际发生**
的动作序列预测未来」—— 一个模型可以靠读懂当前态势预测得准，同时对反事实彻底瞎，
因为它只需跟着已知动作走。`action_sensitivity` 与 `inv_acc` 都不能替代这个检验。

对照组从哪来
------------
`collect_data.episode_seeds` 的环境种子 = `seed + 31337·e + li + 7919·rep`，**没有
策略项** —— 所以同一个 (e, rep) 下**所有臂共享同一批人、同一个热点圆心**。实测同组
各臂 t=0 的栅格逐位相同。这就是「同初始状态、不同动作」的天然对照组，不用重采。

为什么反事实想象不需要仿真
------------------------
`encode_ctx` 读的是 ctx 图:随时间变的列已清零,只剩布局 + 动作边。实测「同动作、
不同时刻状态」的 c 差异恰好为 0,「同状态、不同动作」为 1.25。所以任意动作序列的
c 都能离线算出来,想象展开只需要一个真实的初始 z。这条性质是模型内搜索可行的前提。

先量上界与带宽,再定门槛
----------------------
- 上界(信号):同组内各臂真值指标的离散程度。若各臂真值差不多,排序任务本身没意义。
- 带宽(噪声):同一臂跨副本组的离散程度,以及**真值排序自身**在不同组间的一致性 ——
  后者是任何模型能达到的实际天花板(连真值都排不稳的话,模型排对了也是碰巧)。
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np
import torch

from station_rl.cell_state import DENS_COL, unpack_cells
from station_rl.cell_world_model import build_batch, load_cell_wm, wm_step


def spearman(a, b) -> float:
    """秩相关。并列用平均秩(scipy 不一定在,自己算)。"""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.size < 2:
        return float("nan")

    def rank(x):
        order = np.argsort(x, kind="stable")
        r = np.empty_like(order, np.float64)
        r[order] = np.arange(len(x), dtype=np.float64)
        # 并列取平均秩
        for v in np.unique(x):
            m = x == v
            if m.sum() > 1:
                r[m] = r[m].mean()
        return r

    ra, rb = rank(a), rank(b)
    ra -= ra.mean()
    rb -= rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


def mmrv(pred, true) -> float:
    """MMRV（Mean Maximum Rank Violation）—— 策略排名的标准配套量。

    出处:IRASim（Zhu et al., ICCV 2025,arXiv:2406.14540,Zotero `24B5B7F2`），
    后续 Scalable Policy Evaluation with Video World Models（arXiv:2511.11520,
    `Z2VZJW2L`）沿用。文献报的最好模型 MMRV 低至 **0.015–0.2**,越低越好。

    定义:对每个策略 i,在所有被它逆序的策略 j 上取"真值差的最大值",再对 i 平均。
    逆序 = 模型认为 i 更好(pred_i > pred_j) 但真值相反(true_i < true_j)。
    与 Spearman 互补:Spearman 只看名次,MMRV 惩罚"把差距很大的一对排反"。
    归一化用真值极差,使其无量纲、可跨任务比较。
    """
    p = np.asarray(pred, np.float64).ravel()
    t = np.asarray(true, np.float64).ravel()
    n = len(p)
    if n < 2:
        return float("nan")
    rng = t.max() - t.min()
    if rng <= 0:
        return 0.0
    viol = np.zeros(n)
    for i in range(n):
        worst = 0.0
        for j in range(n):
            if i == j:
                continue
            if p[i] > p[j] and t[i] < t[j]:
                worst = max(worst, (t[j] - t[i]) / rng)
        viol[i] = worst
    return float(viol.mean())


def load_runs(npz_paths: list[str]) -> dict:
    """把多次采集(同一布局)合并成 {(e, rep): {arm: 记录}}。"""
    groups: dict = defaultdict(dict)
    for p in npz_paths:
        d = np.load(p, allow_pickle=True)
        arms = d["arm_per_episode"]
        rg = d["replica_group_per_episode"]
        ri = d["replica_idx_per_episode"]
        for i in range(len(arms)):
            e = str(rg[i]).split("|")[-1]
            key = (e, int(ri[i]))
            groups[key][str(arms[i])] = (p, int(i))
    return dict(groups)


def _cells(d, i, t, li=0):
    return unpack_cells(d["cells_raster"][i, t], d["cells_exits"][i, t],
                        d["cells_signs"][i, t],
                        d["cells_static_exit_mask"][li],
                        d["cells_static_sign_mask"][li],
                        d["cells_static_grid"][li],
                        d["cells_static_connect"][li],
                        d["actions"][i, t])


@torch.no_grad()
def imagine(wm, cells0, actions, horizon: int, geo: bool = False,
            readout: str = "reward"):
    """从真实初始状态 + **任意**动作序列想象 horizon 步。

    -> (预测累计读数, 末步解出的密度场 [N], 掩码 [N])
    actions: [horizon, n_signs] —— 不需要它真的被仿真过。
    readout(B1 教训,2026-08-26): "reward"=塑形奖励头(天花板 0.42,历史口径);
    "throughput"=F12 逐出口吞吐逐步累加 × max_ped —— ch4 模型内搜索的正式读数。
    """
    sb, _ = build_batch([cells0], [actions[0]], geo=geo)
    z = wm.encode_state(sb)
    ret, dens, m = 0.0, None, np.asarray(sb["cell_mask"], np.float32)
    for h in range(horizon):
        _, cb = build_batch([cells0], [actions[min(h, len(actions) - 1)]], geo=geo)
        c, hn = wm.encode_ctx(cb)
        z, r, _, _ = wm_step(wm, z, c, hn, cb)
        if readout == "throughput":
            if not getattr(wm, "exit_head", False):
                raise SystemExit("throughput 读数需要 --exit-head 训的 ckpt")
            ep = wm.decode_exits(z, hn, cb)
            em = np.asarray(cb["exit_mask"], np.float32)
            if getattr(wm, "exit_arrivals", False):
                # 方案11:到达经解析服务层换吞吐(宽度只经此层 → 改宽度即可重算)
                import torch as _t
                if h == 0:
                    q_cf = _t.as_tensor(
                        np.asarray(cells0["exits"], np.float32)[:, 3]).detach().clone()
                thr_cf, q_cf = wm.service_step(q_cf, ep[..., 1], cb)
                ret += float((thr_cf.detach().cpu().numpy() * em).sum())
            else:
                ret += float((ep[..., 1].detach().cpu().numpy() * em).sum())
        else:
            ret += float(r.squeeze())
        if h == horizon - 1 and getattr(wm, "dens_recon", False):
            dens = wm.decode_density(z, hn, None).numpy()
    return ret, dens, m


def run(npz_paths: list[str], ckpt: str, horizon: int = 20,
        z_dim: int = 64, max_ped: float = 1000.0) -> dict:
    wm = load_cell_wm(ckpt, z_dim=z_dim)
    wm.eval()
    geo = bool(getattr(wm, "geo_feat", False))
    cache = {p: np.load(p, allow_pickle=True) for p in npz_paths}
    groups = load_runs(npz_paths)
    arms_all = sorted({a for g in groups.values() for a in g})

    per_group = {}
    for key, g in sorted(groups.items()):
        # 同组各臂初始状态必须逐位相同 —— 这是整个检验的地基,失败就没有对照组
        ref = None
        rows = {}
        for arm, (p, i) in sorted(g.items()):
            d = cache[p]
            r0 = d["cells_raster"][i, 0]
            if ref is None:
                ref = r0
            elif not np.array_equal(r0, ref):
                raise SystemExit(
                    "同组 (e=%s, rep=%d) 的臂 %s 初始状态与其它臂不同 —— "
                    "环境种子不共享,反事实对照组不成立" % (key[0], key[1], arm))
            n = int(d["length"][i])
            H = min(horizon, n - 1)
            true_ret = float(np.asarray(d["rewards"][i, :H]).sum())
            ef = d["cells_exits"][i, :n, :, 4]
            true_evac = float(ef[H].sum() * max_ped) if H < n else float("nan")
            rows[arm] = {"npz": p, "i": i, "H": H, "true_ret": true_ret,
                         "true_evac": true_evac}
        H = min(r["H"] for r in rows.values())
        c0 = _cells(cache[next(iter(rows.values()))["npz"]],
                    next(iter(rows.values()))["i"], 0)
        for arm, r in rows.items():
            d = cache[r["npz"]]
            acts = np.asarray(d["actions"][r["i"]])[:H]
            pred_ret, dens, m = imagine(wm, c0, acts, H, geo=geo)
            r["pred_ret"] = pred_ret
            r["pred_dens"] = dens
            if dens is not None:
                # 真值密度必须从**图节点**读,不能从栅格读:cells_to_graph 会丢掉
                # walkable==0 的单元(396 格 -> 384 节点),两个空间对不上会直接崩,
                # 更糟的情况是维度恰好相等而语义错位。
                sbH, _ = build_batch([_cells(d, r["i"], H)],
                                     [d["actions"][r["i"], H]], geo=geo)
                r["true_dens"] = np.asarray(
                    sbH["nodes"][0, :, DENS_COL], np.float64)
            else:
                r["true_dens"] = None
            r["mask"] = m
            r["H_used"] = H
        per_group[key] = rows
    return {"groups": per_group, "arms": arms_all}


def report(res: dict) -> dict:
    groups = res["groups"]
    keys = sorted(groups)
    arms = res["arms"]

    # ---- 先量上界与带宽（在看模型成绩之前）--------------------------------
    evac = {k: {a: groups[k][a]["true_evac"] for a in groups[k]} for k in keys}
    common = sorted(set.intersection(*[set(evac[k]) for k in keys]))
    M = np.array([[evac[k][a] for a in common] for k in keys])   # [组, 臂]
    print("=== 上界与带宽（真值，与模型无关）===")
    print("  可比臂 %d 个,副本组 %d 个,视界 H=%d 宏步"
          % (len(common), len(keys), groups[keys[0]][common[0]]["H_used"]))
    print("  组内跨臂离散(信号): 标准差均值 %.1f 人,极差均值 %.1f 人"
          % (M.std(1, ddof=1).mean(), (M.max(1) - M.min(1)).mean()))
    print("  同臂跨组离散(噪声): 标准差均值 %.1f 人" % M.std(0, ddof=1).mean())
    sn = M.std(1, ddof=1).mean() / max(1e-9, M.std(0, ddof=1).mean())
    print("  信噪比 = %.2f" % sn)
    pair = [spearman(M[i], M[j]) for i in range(len(keys))
            for j in range(i + 1, len(keys))]
    ceil = float(np.mean(pair))
    print("  **真值排序在不同组之间的一致性 = %.3f**(任何模型的实际天花板)" % ceil)

    # ---- 模型成绩 -------------------------------------------------------
    print("\n=== 模型反事实排序 ===")
    rho_e, rho_r = [], []
    for k in keys:
        p = [groups[k][a]["pred_ret"] for a in common]
        rho_e.append(spearman(p, [evac[k][a] for a in common]))
        rho_r.append(spearman(p, [groups[k][a]["true_ret"] for a in common]))
    def ci(x):
        x = np.asarray(x, np.float64)
        return x.mean(), x.mean() - 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    me, le = ci(rho_e)
    mr, lr = ci(rho_r)
    print("  预测累计奖励 vs 真实疏散人数: Spearman %.3f (95%%下界 %.3f)" % (me, le))
    print("  预测累计奖励 vs 真实累计奖励: Spearman %.3f (95%%下界 %.3f)" % (mr, lr))
    print("  逐组(疏散人数): " + " ".join("%.2f" % x for x in rho_e))

    # ---- 密度场反事实 ---------------------------------------------------
    cos, sgn, slope = [], [], []
    for k in keys:
        rows = groups[k]
        if rows[common[0]]["pred_dens"] is None:
            break
        m = rows[common[0]]["mask"].ravel() > 0
        for i in range(len(common)):
            for j in range(i + 1, len(common)):
                a, b = rows[common[i]], rows[common[j]]
                ds = (a["true_dens"] - b["true_dens"])[m]
                dw = (a["pred_dens"].ravel() - b["pred_dens"].ravel())[m]
                if np.abs(ds).max() < 1e-9:
                    continue
                cos.append(float(ds @ dw / max(1e-12, np.linalg.norm(ds) * np.linalg.norm(dw))))
                big = np.abs(ds) > np.percentile(np.abs(ds), 75)
                sgn.append(float((np.sign(ds[big]) == np.sign(dw[big])).mean()))
                slope.append(float((ds @ dw) / max(1e-12, ds @ ds)))
    out = {"ceiling_rank_consistency": ceil, "signal_noise": float(sn),
           "rho_evac_mean": me, "rho_evac_lo": le,
           "rho_ret_mean": mr, "rho_ret_lo": lr,
           "rho_evac_per_group": [float(x) for x in rho_e]}
    if cos:
        print("\n=== 密度场反事实（臂对之间的差异场）===")
        print("  余弦相似度 %.3f  |  大差异单元符号一致率 %.3f  |  回归斜率 %.3f（1.0 = 幅度校准）"
              % (np.mean(cos), np.mean(sgn), np.mean(slope)))
        out.update(cos_mean=float(np.mean(cos)), sign_agree=float(np.mean(sgn)),
                   slope_mean=float(np.mean(slope)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, action="append")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--horizon", type=int, default=20,
                    help="宏步数。决策目标在 episode 末(21 宏步 = 126 s),"
                         "只看 15 步会低估各臂差异(实测 90 s 时极差 30 人,"
                         "末尾是 72 人)")
    ap.add_argument("--z-dim", type=int, default=64)
    ap.add_argument("--max-ped", type=float, default=1000.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    res = run(a.npz, a.ckpt, horizon=a.horizon, z_dim=a.z_dim, max_ped=a.max_ped)
    out = report(res)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
        print("->", a.out)


if __name__ == "__main__":
    main()
