"""R6 基线公平性:SFPE 变体族 + 分层置换(2026-09-24)。

回答评审 R2-W2 / R1-W5 / DA-#3:
  1. SFPE-base   —— 与 sfpe_h9_rerun_2026-09-21.json 同式复现(锚点)
  2. SFPE-q1.46  —— 比流量与真值仿真器训练口径 q_max=1.46 匹配(容量公平性)
  3. SFPE+       —— 出口再平衡(迭代均衡分配:逐格按 travel+queue/cap
                     有效代价重指派,收敛后同一排队服务模型),回答
                     "ρ=0.008 是否来自静态最近出口分配的构造性劣势"
  4. 逐布局 ρ    —— SFPE 各变体的布局内排序(排除混合口径混淆)
  5. 分层置换    —— ρ_all 的布局块内置换检验(可交换性修正)

全部为解析计算,零采集零训练。真值口径与 C13 审计一致(吞吐列前 9 步
求和 × max_ped,h9=54 s)。

用法:
  python3 -m station_rl.sfpe_plus_eval --npz <data_L_geom.npz> --out <json>
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from station_rl.cell_state import _DENSITY_NORM
from station_rl.geodesic import geodesic_to_exits
from station_rl.train_cell_wm import DEFAULT_K, _CellsView, _spearman, \
    _spearman_within, load_cells_data

V_FREE = 1.34
BOUNDARY_M = 0.15
H9_STEPS = 9


def _episode_inputs(cells: dict):
    gd = geodesic_to_exits(cells)
    dens = np.asarray(cells["density"], np.float64) * _DENSITY_NORM
    g = cells["grid"]
    area = float(g["cell"]) ** 2
    walk = np.asarray(cells["walkable"], np.float64) > 0
    ne = len(cells["exit_ids"])
    gd = np.where(np.isfinite(gd), gd, np.inf)
    widths = np.asarray(cells["exits"], np.float64)[:, 2] - 2 * BOUNDARY_M
    caps = np.maximum(SPECIFIC_GLOBAL * np.maximum(widths, 0.1), 1e-6)
    persons = np.where(walk, dens * area, 0.0).reshape(-1)
    return gd, persons, caps, ne


SPECIFIC_GLOBAL = 1.3


def _serve(gd, persons, caps, ne, assign, t_end, v_free=V_FREE):
    """与 sfpe_baseline.sfpe_evac 同式的排队服务(分配矩阵外置)。

    注意:与原实现逐位一致 —— 零权重的格子**保留**在到达序列里(它们的
    t_arr 会推进服务链时钟),过滤它们会系统性加快服务、抬高疏散数。
    """
    walk = persons >= 0  # 所有点位进入服务链;非可行走格 gd=inf 自然被滤
    total = 0.0
    for j in range(ne):
        m = (assign == j) & walk & np.isfinite(gd[:, j])
        if not m.any():
            continue
        d = gd[m, j]
        w = persons[m]
        cap = caps[j]
        order = np.argsort(d)
        t_leave = -np.inf
        evac = 0.0
        for dj, wj in zip(d[order], w[order]):
            t_arr = dj / v_free
            t_leave = max(t_arr, t_leave + wj / cap)
            if t_leave <= t_end:
                evac += wj
        total += evac
    return float(total)


def sfpe_pred(cells: dict, t_end: float, mode: str = "nearest",
              specific: float = 1.3) -> float:
    global SPECIFIC_GLOBAL
    SPECIFIC_GLOBAL = specific
    gd, persons, caps, ne = _episode_inputs(cells)
    if ne == 0:
        return 0.0
    if mode == "nearest":
        assign = np.argmin(gd, axis=1)
    else:  # rebalance:迭代均衡(逐格最小化 travel + queue/cap 有效代价)
        assign = np.argmin(gd, axis=1)
        load = np.zeros(ne)
        for j in range(ne):
            load[j] = persons[assign == j].sum()
        for _ in range(30):
            changed = False
            for i in np.where(persons > 0)[0]:
                cur = assign[i]
                # 有效代价 = 行走时间 + 当前队列服务时间(逐出口)
                cost = np.where(np.isfinite(gd[i]),
                                gd[i] / V_FREE + load / caps, np.inf)
                j = int(np.argmin(cost))
                if j != cur:
                    load[cur] -= persons[i]
                    load[j] += persons[i]
                    assign[i] = j
                    changed = True
            if not changed:
                break
    return _serve(gd, persons, caps, ne, assign, t_end)


def stratified_perm_p(preds, truths, lay, n_perm=10000, seed=0):
    """布局块内置换:打乱真值标签仅在布局内进行。"""
    rng = np.random.default_rng(seed)
    obs = _spearman(preds, truths)
    cnt = 0
    groups = [np.where(lay == li)[0] for li in sorted(set(lay.tolist()))]
    for _ in range(n_perm):
        tt = truths.copy()
        for idx in groups:
            tt[idx] = rng.permutation(truths[idx])
        r = _spearman(preds, tt)
        if abs(r) >= abs(obs):
            cnt += 1
    return (cnt + 1) / (n_perm + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--steps", type=int, default=H9_STEPS)
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    t0 = time.time()
    data = load_cells_data(a.npz, k=DEFAULT_K)
    view = _CellsView(data)
    max_ped = float(data["meta"].get("config", {}).get("max_pedestrians",
                                                       1000.0))
    n_ep = len(data["sel"])
    lay = np.array([int(data["layout_idx"][data["sel"][r]])
                    for r in range(n_ep)])
    truths = np.array([sum(
        float(np.asarray(view(r, t)["exits"], np.float64)[:, 5].sum())
        * max_ped for t in range(a.steps)) for r in range(n_ep)])
    print(f"[data] {n_ep} eps, truth mean={truths.mean():.1f}", flush=True)

    variants = {
        "SFPE_base": dict(mode="nearest", specific=1.3),
        "SFPE_q146": dict(mode="nearest", specific=1.46),
        "SFPE_plus_rebalanced": dict(mode="rebalance", specific=1.3),
        "SFPE_plus_rebalanced_q146": dict(mode="rebalance", specific=1.46),
    }
    out = {"date": "2026-09-24", "todo": "R6 基线公平性变体族",
           "npz": a.npz, "steps": a.steps,
           "truth_mean": float(truths.mean()),
           "reference_sfpe_h9_rerun": {"bias_mean_pct": 273.4,
                                       "spearman": 0.0077, "n": 160},
           "variants": {}}
    for name, kw in variants.items():
        preds = np.array([sfpe_pred(view(r, 0), a.steps * 6, **kw)
                          for r in range(n_ep)])
        rho_all = _spearman(preds, truths)
        rho_lay = _spearman_within(preds, truths, lay)
        per = {}
        for li in sorted(set(lay.tolist())):
            m = lay == li
            per[f"layout_idx_{li}"] = {
                "n": int(m.sum()),
                "rho": float(_spearman(preds[m], truths[m])),
                "pred_mean": float(preds[m].mean()),
                "truth_mean": float(truths[m].mean())}
        bias = float((preds.mean() - truths.mean()) / truths.mean() * 100)
        entry = {"bias_pct_mean_pooled": bias,
                 "rho_all_160mixed": float(rho_all),
                 "rho_all_stratified_perm_p": stratified_perm_p(
                     preds, truths, lay, a.n_perm, seed=42),
                 "rho_layout_macroavg": float(rho_lay),
                 "per_layout": per}
        out["variants"][name] = entry
        print(f"[{name}] bias={bias:+.1f}% rho_all={rho_all:.4f} "
              f"rho_layout={rho_lay:.3f}", flush=True)

    out["note"] = ("真值与预测口径与 C13 审计一致;SFPE_base 复现 "
                   "sfpe_h9_rerun_2026-09-21.json 作锚点。")
    out["runtime_s"] = time.time() - t0
    with open(a.out, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
