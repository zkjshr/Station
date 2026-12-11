"""量化「理想服从假设」造成的偏差 —— 新定位下最核心的对照实验。

为什么这是核心实验（2026-08-21 反思后的定位）
------------------------------------------
两份文献调研合起来指出的空白不是"宏观模型能不能响应动态标识"（Hughes 类模型结构上
内禀支持，Continuum Crowds 2006 就演示过），而是：

  **宏观/连续介质模型的引导响应是"全员理性服从 + 全局感知"下的理想上界，
  而这个假设造成的偏差从未被定量测量过。**
  （流体报告 §5.3：动态标识的定量证据"几乎全部来自微观模型与真人实验"，
   流体模型的标识响应验证"停留在机制演示层面，缺少与真人实验数据的定量对标"）

本模块就是测那个偏差。做法：同一布局、同一批人（环境种子固定）、同一套动作，
只切换 `SIGN_COMPLIANCE_ENABLED`：
  * "ideal" → 100% 服从 = 连续介质模型的理想假设(注意:不要用 0 表示这个,
    字面 0 是"无人服从",反义哨兵迟早被误用)
  * 开 → 服从率 0.60（Galea et al. 2017 现场 48.6%–66.7% 的中位）
两者的差就是"理想假设的代价"。若差值显著，则：
  1. 现有基于理想假设的引导优化结论系统性高估收益；
  2. 学习型宏观模型（从含服从率机制的微观数据蒸馏）才有存在理由。

用法
----
    python -m station_rl.compliance_gap --layout <布局> --arms "a;b;c" --out d/

它会跑两轮采集（compliance 开 / 关），然后对比疏散人数、各门份额、失衡时段。
切换靠 `--sim-arg`，不改代码常量 —— 常量改动会污染同批其它实验。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

from station_rl.capacity_metrics import dataset_metrics


def collect_one(out_dir: str, layout: str, arms: str, episodes: int, replicas: int,
                port: int, extra_env: dict | None = None) -> str:
    """跑一轮采集,返回 npz 路径。"""
    os.makedirs(out_dir, exist_ok=True)
    cmd = [sys.executable, "-m", "station_rl.collect_cells", "--out", out_dir,
           "--cell", "eval_only", "--layouts", layout, "--stress-arms", arms,
           "--episodes-per", str(episodes), "--replicas", str(replicas),
           "--n-instances", "4", "--base-port", str(port)]
    env = dict(os.environ)
    env.update(extra_env or {})
    with open(os.path.join(out_dir, "collect.log"), "w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, env=env)
    return os.path.join(out_dir, "data_eval_only.npz")


def compare(npz_on: str, npz_off: str, dt: float = 6.0, max_ped: float = 1000.0) -> dict:
    a = dataset_metrics(npz_on, dt=dt, max_ped=max_ped)     # 有服从率机制
    b = dataset_metrics(npz_off, dt=dt, max_ped=max_ped)    # 100% 服从(理想)
    arms = sorted(set(a) & set(b))
    rows = []
    for arm in arms:
        ev_on, ev_off = a[arm]["evacuated_mean"], b[arm]["evacuated_mean"]
        rows.append({
            "arm": arm, "evac_compliance": ev_on, "evac_ideal": ev_off,
            "ideal_overestimate": ev_off - ev_on,
            "ideal_overestimate_pct": 100.0 * (ev_off - ev_on) / max(1.0, ev_on),
            "util_compliance": a[arm]["utilization_mean"],
            "util_ideal": b[arm]["utilization_mean"],
        })
    # 策略排序是否被理想假设改变 —— 比"平均高估多少"更要紧:
    # 若排序都变了,基于理想假设做的**优化结论**就不可信,而不只是数值偏高。
    on_rank = np.argsort(np.argsort([-r["evac_compliance"] for r in rows]))
    off_rank = np.argsort(np.argsort([-r["evac_ideal"] for r in rows]))
    same_best = (rows[int(np.argmin(on_rank))]["arm"]
                 == rows[int(np.argmin(off_rank))]["arm"]) if rows else False
    tau = float(np.corrcoef(on_rank, off_rank)[0, 1]) if len(rows) > 2 else float("nan")
    return {"rows": rows, "rank_corr_ideal_vs_real": tau, "same_best_arm": bool(same_best),
            "mean_overestimate_pct": float(np.mean([r["ideal_overestimate_pct"]
                                                    for r in rows])) if rows else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", required=True)
    ap.add_argument("--arms", required=True, help="分号分隔")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--replicas", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-port", type=int, default=12500)
    ap.add_argument("--skip-collect", action="store_true")
    a = ap.parse_args()
    on = os.path.join(a.out, "compliance_on", "data_eval_only.npz")
    off = os.path.join(a.out, "compliance_off", "data_eval_only.npz")
    if not a.skip_collect:
        print("[1/2] 采集:服从率机制**开**（0.60）", flush=True)
        collect_one(os.path.dirname(on), a.layout, a.arms, a.episodes, a.replicas,
                    a.base_port)
        print("[2/2] 采集:服从率机制**关**（100% 服从 = 连续介质理想假设）", flush=True)
        collect_one(os.path.dirname(off), a.layout, a.arms, a.episodes, a.replicas,
                    a.base_port + 40, {"STATION_SIGN_COMPLIANCE": "ideal"})
    res = compare(on, off)
    print("\n%-26s %12s %12s %14s" % ("臂", "服从率0.60", "理想100%", "理想高估"))
    for r in sorted(res["rows"], key=lambda x: -x["evac_ideal"]):
        print("%-26s %12.0f %12.0f %10.0f (%+.0f%%)"
              % (r["arm"], r["evac_compliance"], r["evac_ideal"],
                 r["ideal_overestimate"], r["ideal_overestimate_pct"]))
    print("\n平均高估 %.0f%%;理想假设下的策略排序与真实排序的相关 %.2f;最优臂是否相同 %s"
          % (res["mean_overestimate_pct"], res["rank_corr_ideal_vs_real"],
             "是" if res["same_best_arm"] else "**否**"))
    json.dump(res, open(os.path.join(a.out, "gap.json"), "w"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
