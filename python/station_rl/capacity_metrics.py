"""容量利用指标 —— 能看见「闲置容量被浪费」的那把尺子。

为什么需要它（2026-08-15 的场景诊断）
------------------------------------
世界模型的份额目标是**归一化比例**，结构上表达不了「总吞吐只有额定的 45%」：
四个门各分 25% 和总容量浪费一半，在份额上是同一个数。疏散时间指标同样被容量
约束主导。默认布局实测：61% 的有效时段里存在「一门排队 >100 人、另一门利用率
<10%」，55% 的门·秒被浪费 —— 这些现象在现有指标上全是隐形的。

分析陷阱（踩过两次，务必按此实现）
--------------------------------
1. `cells_exits` 按**宏步**记录，每行 = action_repeat × 2 秒（默认 6 秒），不是 2 秒。
2. episode 结束后数组**零填充**到 T 行，必须按 `length` 掩码；不掩码会把统计量
   稀释成垃圾（首次误算出「平均排队 7 人、利用率 0.15」）。
3. `queue_frac` = 排队人数 / max_pedestrians，`throughput` = 本窗口疏散人数 /
   max_pedestrians，两者都要乘回 max_pedestrians 才是人数。
"""
from __future__ import annotations

import numpy as np

SPECIFIC_FLOW = 1.3          # 人/(米·秒),与 Godot 侧 SimParams.SPECIFIC_FLOW 同源
IDLE_UTIL = 0.1              # 利用率低于此视为「闲置」
BUSY_QUEUE = 100             # 排队人数超过此视为「排长队」


def exit_capacity(widths: np.ndarray) -> np.ndarray:
    """-> 每个门的额定通行能力(人/秒)。"""
    return np.asarray(widths, np.float64) * SPECIFIC_FLOW


def episode_metrics(exits_rows: np.ndarray, n_macro: int, dt: float,
                    max_ped: float) -> dict:
    """单条 episode 的容量指标。

    exits_rows: [T, n_exit, 6] = x, z, width, queue_frac, evac_frac, throughput
    n_macro: 该 episode 的有效宏步数(来自 npz 的 `length`)
    dt: 一个宏步的秒数 = action_repeat × 2
    """
    X = np.asarray(exits_rows, np.float64)[:n_macro]
    if X.size == 0:
        raise ValueError("有效宏步数为 0")
    w = X[0, :, 2]
    live = w > 0.0                                  # 填充出口槽(width=0)不计
    cap = exit_capacity(w[live])                    # 人/秒
    q = X[:, live, 3] * max_ped                     # 排队人数
    thr = X[:, live, 5] * max_ped / dt              # 人/秒
    util = thr / np.maximum(cap, 1e-9)              # 逐门逐宏步利用率

    dur = n_macro * dt
    gate_sec_cap = float(cap.sum() * dur)           # 可用门·秒(折算成人数上限)
    served = float(thr.sum() * dt)                  # 实际疏散人数
    busy_idle = ((q > BUSY_QUEUE).any(1) & (util < IDLE_UTIL).any(1))
    return {
        "n_macro": int(n_macro),
        "duration_s": float(dur),
        "evacuated": served,
        "capacity_persons": gate_sec_cap,
        "utilization": served / max(1e-9, gate_sec_cap),
        "wasted_person_slots": gate_sec_cap - served,
        "imbalance_frac": float(busy_idle.mean()),
        "util_per_exit": (util.mean(0)).tolist(),
        "peak_queue_per_exit": (q.max(0)).tolist(),
    }


def dataset_metrics(npz, layout_substr: str = "", dt: float = 6.0,
                    max_ped: float = 1000.0) -> dict:
    """整个 npz 按臂汇总。npz 可以是路径或已 load 的对象。"""
    if isinstance(npz, str):
        npz = np.load(npz, allow_pickle=True)
    E, L = npz["cells_exits"], npz["length"]
    arms = npz["arm_per_episode"]
    lf = npz["layout_file_per_episode"]
    out: dict[str, list] = {}
    for i in range(len(L)):
        if layout_substr and layout_substr not in str(lf[i]):
            continue
        m = episode_metrics(E[i], int(L[i]), dt, max_ped)
        out.setdefault(str(arms[i]), []).append(m)
    agg = {}
    for arm, rows in out.items():
        agg[arm] = {
            "n_ep": len(rows),
            "evacuated_mean": float(np.mean([r["evacuated"] for r in rows])),
            "evacuated_std": float(np.std([r["evacuated"] for r in rows], ddof=1))
            if len(rows) > 1 else 0.0,
            "utilization_mean": float(np.mean([r["utilization"] for r in rows])),
            "wasted_mean": float(np.mean([r["wasted_person_slots"] for r in rows])),
            "imbalance_frac_mean": float(np.mean([r["imbalance_frac"] for r in rows])),
        }
    return agg


def main():
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--layout-substr", default="")
    ap.add_argument("--action-repeat", type=int, default=3)
    ap.add_argument("--max-ped", type=float, default=1000.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dt = a.action_repeat * 2.0
    agg = dataset_metrics(a.npz, a.layout_substr, dt=dt, max_ped=a.max_ped)
    print("宏步 = %d × 2 s = %.0f s;人数上限 %.0f" % (a.action_repeat, dt, a.max_ped))
    print("%-26s %5s %14s %10s %12s %10s"
          % ("臂", "条数", "疏散人数", "利用率", "浪费(人)", "失衡时段"))
    for arm in sorted(agg, key=lambda k: -agg[k]["evacuated_mean"]):
        v = agg[arm]
        print("%-26s %5d %8.0f±%-5.0f %9.0f%% %12.0f %9.0f%%"
              % (arm, v["n_ep"], v["evacuated_mean"], v["evacuated_std"],
                 100 * v["utilization_mean"], v["wasted_mean"],
                 100 * v["imbalance_frac_mean"]))
    if a.out:
        json.dump(agg, open(a.out, "w"), indent=1, ensure_ascii=False)
        print("->", a.out)


if __name__ == "__main__":
    main()
