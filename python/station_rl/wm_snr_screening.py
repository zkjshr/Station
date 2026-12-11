"""决策空间信噪比筛查(advisory 2026-08-22 §3.5;ch4 动态调度线的阻塞项)。

只读 npz、零训练:逐布局计算跨臂读数极差(信号)对同臂跨副本标准差(噪声)
之比,门槛 SNR >= 3(advisory §3.5 写死;实验纪律 1 的"信息级上界先行")。
读数三窗口:h9(前 9 宏步 = 54 s,与论文口径 A 对齐)、full(126 s 全程)、
tail(full − h9,判调度收益主要显现时段)。

真值口径与 capacity_metrics.episode_metrics 同源:cells_exits 末维列序
x, z, width, queue_frac, evac_frac, throughput;疏散人数 = 吞吐列(下标 5)
求和 × max_ped。刻意不用 evac_frac 累计列(已知双口径坑:两口径布局均值
差约 14%,论文官方口径 A 是吞吐求和族)。

用法:
    python3 -m station_rl.wm_snr_screening \
        --npz archive/2026-09-10/runs/python_runs/v3cal/data_all.npz \
        --out docs/milestones/2026-09-25-ch4-scheduling/eval/snr_screening.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

#: cells_exits 末维列序(权威定义见 capacity_metrics.episode_metrics)。
THR_COL = 5          # throughput = 本宏步疏散人数 / max_ped(增量)
WIDTH_COL = 2
H9 = 9               # 54 s 窗口(6 s 宏步 × 9)
DT = 6.0             # action_repeat × 2 s
MAX_PED = 1000.0     # 站型族(枢纽族为 180,本脚本针对站型族数据)


def evac_readings(exits_rows: np.ndarray, n_macro: int,
                  max_ped: float = MAX_PED) -> dict:
    """单条 episode 的三窗口疏散读数(吞吐求和口径,含 length 掩码与 live 门)。"""
    X = np.asarray(exits_rows, np.float64)[:n_macro]
    live = X[0, :, WIDTH_COL] > 0.0
    thr = X[:, live, THR_COL] * max_ped          # 每宏步疏散人数 (T, n_live)
    step = thr.sum(1)                            # (T,)
    full = float(step.sum())
    h9 = float(step[:H9].sum())
    return {"evac_h9": h9, "evac_full": full, "evac_tail": full - h9}


def _arm_stats(vals: np.ndarray) -> dict:
    """vals: (n_arms, n_reps) -> 每臂均值/标准差与聚合量。"""
    mean = vals.mean(1)
    std = vals.std(1, ddof=1) if vals.shape[1] > 1 else np.zeros(len(mean))
    return {
        "arm_mean": mean.tolist(),
        "arm_std": std.tolist(),
        "range": float(mean.max() - mean.min()),
        "noise_mean_std": float(std.mean()),
        "noise_max_std": float(std.max()),
    }


def _perm_p(vals: np.ndarray, obs_range: float, n_perm: int,
            rng: np.random.Generator) -> float:
    """置换检验:打乱臂标签(保持臂大小),极差统计量的 p 值。"""
    n_arms, n_reps = vals.shape
    flat = vals.reshape(-1)
    hits = 0
    for _ in range(n_perm):
        pm = rng.permutation(flat).reshape(n_arms, n_reps).mean(1)
        if pm.max() - pm.min() >= obs_range:
            hits += 1
    return (hits + 1) / (n_perm + 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-perm", type=int, default=10_000)
    ap.add_argument("--snr-gate", type=float, default=3.0,
                    help="advisory §3.5 写死的筛查门槛")
    ap.add_argument("--seed", type=int, default=20260925)
    args = ap.parse_args()

    z = np.load(args.npz, allow_pickle=True)
    E = z["cells_exits"]
    length = z["length"]
    arms = z["arm_per_episode"].astype(str)
    lay_idx = z["layout_idx"]
    lay_file = z["layout_file_per_episode"].astype(str)
    rep = z["replica_idx_per_episode"]

    # 逐 episode 读数
    n = len(length)
    rows = {k: np.zeros(n) for k in ("evac_h9", "evac_full", "evac_tail")}
    for i in range(n):
        r = evac_readings(E[i], int(length[i]))
        for k, v in r.items():
            rows[k][i] = v

    rng = np.random.default_rng(args.seed)
    layouts = sorted(set(lay_idx.tolist()))
    per_layout = {}
    for li in layouts:
        m = lay_idx == li
        arm_names = sorted(set(arms[m].tolist()))
        entry = {"layout_file": lay_file[m][0], "n_arms": len(arm_names),
                 "arms": arm_names}
        for key in rows:
            # (臂, 副本) 矩阵;副本按 replica_idx 排齐,缺位以 NaN 占位
            mat = np.full((len(arm_names), int(rep[m].max()) + 1), np.nan)
            for ai, a in enumerate(arm_names):
                for ri in sorted(set(rep[m].tolist())):
                    sel = m & (arms == a) & (rep == ri)
                    if sel.any():
                        mat[ai, int(rep[sel][0])] = rows[key][sel][0]
            ok = ~np.isnan(mat).any(1)          # 只保留副本齐全的臂
            st = _arm_stats(mat[ok])
            st["snr"] = (st["range"] / st["noise_mean_std"]
                         if st["noise_mean_std"] > 0 else float("inf"))
            st["perm_p"] = _perm_p(mat[ok], st["range"], args.n_perm, rng)
            entry[key] = st
        per_layout[str(li)] = entry

    # 汇总:以 evac_full 为主读数排 SNR
    ranked = sorted(per_layout.items(),
                    key=lambda kv: -kv[1]["evac_full"]["snr"])
    summary = {
        "npz": args.npz,
        "n_episodes": int(n),
        "n_layouts": len(layouts),
        "max_ped": MAX_PED,
        "snr_gate": args.snr_gate,
        "n_pass_gate_full": sum(
            1 for e in per_layout.values()
            if e["evac_full"]["snr"] >= args.snr_gate),
        "n_pass_gate_h9": sum(
            1 for e in per_layout.values()
            if e["evac_h9"]["snr"] >= args.snr_gate),
        "n_arms_hist": {},
        "ranked_layouts": [
            {"layout": k, "file": v["layout_file"], "n_arms": v["n_arms"],
             "snr_full": round(v["evac_full"]["snr"], 2),
             "snr_h9": round(v["evac_h9"]["snr"], 2),
             "range_full": round(v["evac_full"]["range"], 1),
             "noise_full": round(v["evac_full"]["noise_mean_std"], 1),
             "p_full": v["evac_full"]["perm_p"]}
            for k, v in ranked],
    }
    hist: dict[str, int] = {}
    for e in per_layout.values():
        hist[str(e["n_arms"])] = hist.get(str(e["n_arms"]), 0) + 1
    summary["n_arms_hist"] = hist

    # 每臂 pooled 均值(全部布局),给"哪类臂强"的全局直觉
    pooled = {}
    for a in sorted(set(arms.tolist())):
        sel = arms == a
        pooled[a] = {"mean_full": round(float(rows["evac_full"][sel].mean()), 1),
                     "n": int(sel.sum())}
    summary["pooled_per_arm_full"] = pooled

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"summary": summary, "per_layout": per_layout}, f,
                  indent=1, ensure_ascii=False)
    print(json.dumps(summary["ranked_layouts"][:12], indent=1), flush=True)
    print(f"[snr] pass gate({args.snr_gate}) full-window: "
          f"{summary['n_pass_gate_full']}/{summary['n_layouts']}, "
          f"h9: {summary['n_pass_gate_h9']}/{summary['n_layouts']}", flush=True)
    print(f"[snr] out -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
