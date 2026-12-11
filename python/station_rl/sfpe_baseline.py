"""T3/F7:SFPE 水力模型基线(2026-08-23)。

对手戏:"快模型不含行为"的代表 —— SFPE(SFPE Handbook 水力模型)在疏散
预测里是标准解析工具:自由步速 v_free + 出口容量 F_s×w 的排队服务。
它在**同一批 episode**上预测疏散人数,与 WM/真值对比。

模型(与手册同构的最小实现):
1. 初始密度场(数据 t=0)按测地距离分配到最近出口(geodesic_to_exits,
   复用 F2 的 Dijkstra,不是欧氏直线 —— 隔墙不算近)。
2. 到达时间:每人 t_arr = d_geo / v_free(SFPE 无阻碍步速 1.34 m/s;
   密度衰减由出口排队承担 —— 这正是水力模型的分工)。
3. 排队服务:第 k 个到达者的离开时刻 = max(t_arr_k, t_leave_{k-1} + 1/cap),
   cap = SPECIFIC_FLOW(1.3 人/s/m) × 有效宽度(宽度的边界层折减 2×0.15 m)。
4. 疏散人数(t) = 各出口离开时刻 ≤ t 的人数之和。

输出:逐 episode 的 SFPE 预测疏散数 vs 真值(累计吞吐),报 RMSE/Spearman/
平均偏差 —— 以及与 WM(另行评测)的同尺对比行。

用法:
    python3 -m station_rl.sfpe_baseline --npz runs/v3cal/data_L_geom.npz \
        [--horizon-s 126] [--out out.json]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from station_rl.cell_state import _DENSITY_NORM
from station_rl.geodesic import geodesic_to_exits
from station_rl.train_cell_wm import _CellsView, load_cells_data

V_FREE = 1.34          # m/s, SFPE 无阻碍步速
BOUNDARY_M = 0.15      # 每侧边界层(门)
SPECIFIC = 1.3         # 人/s/m, SFPE 比流量上限(与 F13a 同源)


def sfpe_evac(cells: dict, t_end: float,
              v_free: float = V_FREE) -> float:
    """一个 episode 的 SFPE 疏散人数(初始密度场 -> 分配 -> 排队服务)。"""
    gd = geodesic_to_exits(cells)                        # [n, E] 米
    dens = np.asarray(cells["density"], np.float64) \
        * _DENSITY_NORM                                  # 还原 人/m²
    g = cells["grid"]
    area = float(g["cell"]) ** 2
    walk = np.asarray(cells["walkable"], np.float64) > 0
    ne = len(cells["exit_ids"])
    if ne == 0:
        return 0.0
    gd = np.where(np.isfinite(gd), gd, np.inf)
    assign = np.argmin(gd, axis=1)                       # 最近出口(测地)
    total = 0.0
    widths = np.asarray(cells["exits"], np.float64)[:, 2] - 2 * BOUNDARY_M
    for j in range(ne):
        m = (assign == j) & walk & np.isfinite(gd[:, j])
        if not m.any():
            continue
        n_persons = dens[m] * area                       # 每格期望人数
        d = gd[m, j]
        # 人格化为到达时刻流:按距离排序,容量折算成"每米的排队容量"
        cap = max(SPECIFIC * max(widths[j], 0.1), 1e-6)  # 人/s
        order = np.argsort(d)
        d_sorted = d[order]
        w_sorted = n_persons[order]
        # 离开时刻:walk through 到达序列(cap 逐人服务)
        t_leave = -np.inf
        evac = 0.0
        for dj, wj in zip(d_sorted, w_sorted):
            t_arr = dj / v_free
            t_leave = max(t_arr, t_leave + wj / cap)
            if t_leave <= t_end:
                evac += wj
        total += evac
    return float(total)


def truth_evac(view, row: int, t_end_steps: int, max_ped: float) -> float:
    """状态 t + 动作 t 后，t+1 的出口增量累计到 t_end_steps。"""
    cum = 0.0
    for t in range(t_end_steps):
        c = view(row, t + 1)
        thr = np.asarray(c["exits"], np.float64)[:, 5]
        cum += float(thr.sum()) * max_ped
    return cum


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, action="append", metavar="TAG=PATH")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--horizon-s", type=float, default=126.0,
                    help="评测时刻(秒)。21 宏步 × 6 s = 126")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    res = {}
    for spec in a.npz:
        tag, path = spec.split("=", 1)
        d = load_cells_data(path, k=a.k)
        view = _CellsView(d)
        max_ped = float(d["meta"].get("config", {}).get("max_pedestrians",
                                                        1000.0))
        t_steps = int(round(a.horizon_s / 6.0))
        preds, truths = [], []
        for r in range(len(d["sel"])):
            cells0 = view(r, 0)
            preds.append(sfpe_evac(cells0, a.horizon_s))
            truths.append(truth_evac(view, r, t_steps, max_ped))
        preds = np.asarray(preds)
        truths = np.asarray(truths)
        rmse = float(np.sqrt(((preds - truths) ** 2).mean()))
        bias = float((preds - truths).mean())
        rho = float(np.corrcoef(np.argsort(np.argsort(preds)),
                                np.argsort(np.argsort(truths)))[0, 1]) \
            if len(preds) > 2 and preds.std() > 0 else float("nan")
        res[tag] = {"rmse": rmse, "bias_mean": bias, "spearman": rho,
                    "n": len(preds),
                    "sfpe_mean": float(preds.mean()),
                    "truth_mean": float(truths.mean())}
        print("[SFPE 基线] %s: n=%d RMSE=%.1f 偏差=%+.1f Spearman=%.3f "
              "(SFPE均值 %.0f vs 真值均值 %.0f)"
              % (tag, len(preds), rmse, bias, rho,
                 preds.mean(), truths.mean()), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
