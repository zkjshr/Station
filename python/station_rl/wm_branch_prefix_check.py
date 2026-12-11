"""分支 episode 前缀不变量校验(ch4 暖启动判别的数据准入门槛)。

断言两件事(2026-09-25 实测修订:Godot 仿真为**统计复现**而非逐位复现 ——
同种子两次运行的轨迹差异来自物理/RVO 浮点非确定,吞吐列中位 ~0.02 人、
上界 ~0.08 人,远小于臂间真值差与噪声带宽 —— 故断言从逐位改为容差):

1. 组内前缀容差相同:同 (布局, 前缀臂 A, t0, e) 下,不同分叉臂 B 的
   cells_exits 前 t0 宏步最大绝对差 <= tol ——「同状态(近似)、不同未来」
   反事实组成立的前提,差异分布如实落盘;
2. 自延续臂等价:fork@A+A+t0 在 (布局, A, e) 内跨 t0 整条 episode 的差异
   <= tol_full(它们是同动作轨迹的独立重放,兼作采集哨兵)。

用法:
    python3 -m station_rl.wm_branch_prefix_check --npz runs/ch4_branch/data_eval_only.npz \
        --out ../docs/milestones/2026-09-25-ch4-scheduling/eval/branch_prefix_check.json \
        [--tol 0.5]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np


def parse_fork(name: str):
    """'fork@A+B+t0' -> (A, B, t0);非 fork 臂返回 None。"""
    if not name.startswith("fork@"):
        return None
    a, b, t0 = name.split("@", 1)[1].split("+")
    return a, b, int(t0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=0.5,
                    help="前缀段 cells_exits 最大绝对差容差(人数)")
    ap.add_argument("--tol-full", type=float, default=1.0,
                    help="自延续组整条比较的容差(人数)")
    args = ap.parse_args()

    z = np.load(args.npz, allow_pickle=True)
    arm = z["arm_per_episode"].astype(str)
    lay = z["layout_file_per_episode"].astype(str)
    rgroup = z["replica_group_per_episode"].astype(str)   # "li|pi|e"
    E = z["cells_exits"]
    T_full = E.shape[1] - 1

    def pair_diff(i: int, j: int, t0: int, full: bool = False) -> float:
        hi = T_full if full else t0
        return float(np.abs(E[i, :hi].astype(np.float64)
                            - E[j, :hi].astype(np.float64)).max())

    # 断言 1:同 (布局, A, t0, e) 组内前缀容差相同
    groups = defaultdict(list)
    for i, nm in enumerate(arm):
        p = parse_fork(nm)
        if p:
            a, _b, t0 = p
            li, _pi, e = rgroup[i].split("|")
            groups[(lay[i], a, t0, e)].append(i)
    n_groups, diffs, bad = len(groups), [], []
    for key, idx in groups.items():
        for x in range(len(idx)):
            for y in range(x + 1, len(idx)):
                d = pair_diff(idx[x], idx[y], key[2])
                diffs.append(d)
                if d > args.tol:
                    bad.append({"group": list(key), "i": int(idx[x]),
                                "j": int(idx[y]), "diff": d})

    # 断言 2:自延续臂跨 t0 整条容差相同
    self_groups = defaultdict(list)
    for i, nm in enumerate(arm):
        p = parse_fork(nm)
        if p and p[0] == p[1]:
            li, _pi, e = rgroup[i].split("|")
            self_groups[(lay[i], p[0], e)].append(i)
    self_diffs, bad_self = [], []
    for key, idx in self_groups.items():
        for x in range(len(idx)):
            for y in range(x + 1, len(idx)):
                d = pair_diff(idx[x], idx[y], 0, full=True)
                self_diffs.append(d)
                if d > args.tol_full:
                    bad_self.append({"group": list(key), "i": int(idx[x]),
                                     "j": int(idx[y]), "diff": d})
    diffs_a, self_diffs_a = np.array(diffs), np.array(self_diffs)

    def _dist(a: np.ndarray) -> dict:
        if not len(a):
            return {}
        return {"median": float(np.median(a)), "p90": float(np.percentile(a, 90)),
                "max": float(a.max()), "zero_frac": float((a == 0).mean())}

    out = {
        "npz": args.npz,
        "tolerance": {"prefix": args.tol, "self_full": args.tol_full},
        "note": "Godot 仿真统计复现(非逐位):差异为物理/RVO 浮点非确定,"
                "远小于臂间真值差;反事实组按近似配对解释",
        "n_episodes": int(len(arm)),
        "prefix_groups": n_groups,
        "prefix_pairs_checked": int(len(diffs_a)),
        "prefix_pairs_failed": len(bad),
        "prefix_diff_dist": _dist(diffs_a),
        "self_groups": len(self_groups),
        "self_pairs_checked": int(len(self_diffs_a)),
        "self_pairs_failed": len(bad_self),
        "self_diff_dist": _dist(self_diffs_a),
        "failures": (bad + bad_self)[:5],
        "verdict": "PASS" if not bad and not bad_self else "FAIL",
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in
                      ("verdict", "tolerance", "prefix_pairs_checked",
                       "prefix_pairs_failed", "prefix_diff_dist",
                       "self_pairs_failed", "self_diff_dist")},
                     indent=1, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
