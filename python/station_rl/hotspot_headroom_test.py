"""四臂 headroom 测量(spec 2026-08-10,只测不训):static_nearest /
shortest_queue / oracle / central_dispatch × 5 seed × 1000 peds(burst 热点工
况)。闸门:central_dispatch > max(static, sq) 且差 ≥3σ → go/no-go;oracle 退出
闸门仍测仍报(牌媒介上界)。复用 sign_bare_test.run_episode 协议。
oracle 臂每 seed 用 seed hash 复现圆心 set_hotspot 注入(不占 act(obs) 通道);
central_dispatch 臂 reset 带 central_dispatch=true(Godot 侧调度,零动作)。
注意:服从率已移除(COMPLIANCE_PROB→1.0,2026-08-10),本轮数值与前两轮不可比。

Run: cd python && python3 -m station_rl.hotspot_headroom_test \
  --layout ../stages/station/station_layout_hotspot.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from station_rl.hotspot_policies import (
    EXIT_ORDER, OracleDetourPolicy, StaticNearestPolicy, hotspot_center)
from station_rl.layout_encoder import layout_meta, load_layout
from station_rl.mappo import load_mappo
from station_rl.rule_policy import RulePolicy
from station_rl.sign_bare_test import CentralDispatchPolicy, run_episode, summarize
from station_rl.vec_env import VecEnv

N_SEEDS = 5
MAX_PEDESTRIANS = 1000
BASE_PORT = 11040
LAYOUT_PATH = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "..", "stages", "station",
    "station_layout_hotspot.json"))
OUT_PATH = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "runs", "hotspot_headroom", "results.json"))
WIDTHS = {"exit_east": 1.5, "exit_north": 0.8, "exit_south": 2.0, "exit_west": 1.0}
NARROW = {e for e, w in WIDTHS.items() if w < 1.5}  # {north, west}
SPECIFIC_FLOW = 1.3   # 人/(m·s),镜像 SimParams.SPECIFIC_FLOW
WALK_SPEED_MAX = 1.6  # m/s,镜像 SimParams.WALK_SPEED_MAX(取最快=乐观上界)


# ---- 理论上限(策略无关,纯函数可单测) ----

def _evac_by(T, caps, t_e):
    """时刻 T 累计疏散人数:Σ_e c_e·max(0, T−t_e)(出口 e 在行人抵达后才开闸)。"""
    return sum(c * max(0.0, T - t) for c, t in zip(caps, t_e))


def theoretical_ub(widths, dists, n_peds, budget,
                   v_max=WALK_SPEED_MAX, specific_flow=SPECIFIC_FLOW):
    """绝对性能上限(与任何策略无关):c_e=width×SPECIFIC_FLOW 是出口 e 的服务率,
    t_e=dists_e/v_max 是行程时间(dists 用 Euclidean=最短可能路径,给乐观上界)。
    evac_ub=预算内理论最多能疏散的比例;T_lb=全疏散的最短 sim-s(bisection)。
    纯吞吐界:C=Σc_e=总服务率,T_lb≈max(t_e)+N/C(行程只会让 T_lb 更大、ub 更小)。"""
    caps = [w * specific_flow for w in widths]
    t_e = [d / v_max for d in dists]
    evac_ub = min(1.0, _evac_by(budget, caps, t_e) / float(n_peds))
    lo, hi = 0.0, max(t_e) + n_peds / max(caps) + 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _evac_by(mid, caps, t_e) >= n_peds:
            hi = mid
        else:
            lo = mid
    return {"evac_ub": evac_ub, "T_lb": hi, "total_capacity": sum(caps)}



# ---- 纯函数(可单测,无 Godot) ----

def _pooled_std(a, b):
    """pooled σ,ddof=1(承 burst 线口径,spec §4)。"""
    sa = float(np.std(np.asarray(a, np.float64), ddof=1))
    sb = float(np.std(np.asarray(b, np.float64), ddof=1))
    return ((sa ** 2 + sb ** 2) / 2.0) ** 0.5


def decide(arms):
    """主判据:oracle > max(static, sq) 且差 ≥ 3σ → GO,否则 STOP。"""
    o = np.asarray(arms["oracle"], np.float64)
    s = np.asarray(arms["static_nearest"], np.float64)
    q = np.asarray(arms["shortest_queue"], np.float64)
    om, sm, qm = float(o.mean()), float(s.mean()), float(q.mean())
    stronger, stronger_vals = ("shortest_queue", q) if qm >= sm else ("static_nearest", s)
    diff = om - max(sm, qm)
    sigma = _pooled_std(o, stronger_vals)
    go = diff > 0.0 and diff >= 3.0 * sigma
    return {"verdict": "GO" if go else "STOP", "oracle_mean": om,
            "static_mean": sm, "sq_mean": qm, "stronger_baseline": stronger,
            "diff": float(diff), "sigma3": float(3.0 * sigma)}


def decide_dispatch(arms):
    """central_dispatch 闸门(spec 2026-08-10):dispatch > max(static, sq) 且差
    ≥ 3σ → GO。人人直控媒介的价值 = dispatch 相对反应式 sq 的差距。oracle 已退出
    闸门(仅作牌媒介上界仍测仍报)。纯函数可单测。"""
    d = np.asarray(arms["central_dispatch"], np.float64)
    s = np.asarray(arms["static_nearest"], np.float64)
    q = np.asarray(arms["shortest_queue"], np.float64)
    dm, sm, qm = float(d.mean()), float(s.mean()), float(q.mean())
    stronger, stronger_vals = ("shortest_queue", q) if qm >= sm else ("static_nearest", s)
    diff = dm - max(sm, qm)
    sigma = _pooled_std(d, stronger_vals)
    go = diff > 0.0 and diff >= 3.0 * sigma
    return {"verdict": "GO" if go else "STOP", "dispatch_mean": dm,
            "static_mean": sm, "sq_mean": qm, "stronger_baseline": stronger,
            "diff": float(diff), "sigma3": float(3.0 * sigma)}


def decide_dispatch_paired(per_seed, baseline="shortest_queue"):
    """配对闸门(配对设计的正确检验):同 seed = 同热点圆心,逐 seed 算
    dispatch − baseline,hotspot 难度被配对消掉。判 mean_diff>0 且 t = mean/SEM
    ≥ 3(≈p<0.02 @ n≥10)→ GO。与 decide_dispatch 的未配对 3σ 效应量闸门并列:
    后者把 seed 难度方差算进基线,对高方差基线过保守。纯函数可单测。"""
    diffs = np.array([r["central_dispatch"] - r[baseline] for r in per_seed],
                     np.float64)
    n = int(diffs.size)
    if n < 2:
        return {"verdict": "INSUFFICIENT", "n": n}
    mean = float(diffs.mean())
    sd = float(diffs.std(ddof=1))
    sem = sd / (n ** 0.5)
    t = (mean / sem) if sem > 0.0 else (float("inf") if mean > 0 else 0.0)
    go = mean > 0.0 and t >= 3.0
    return {"verdict": "GO" if go else "STOP", "baseline": baseline, "n": n,
            "mean_diff": mean, "sd_diff": sd, "sem": sem, "t": float(t),
            "diffs": [float(x) for x in diffs]}


def split_narrow_wide(rows, narrow=None):
    narrow = NARROW if narrow is None else narrow
    n = [r for r in rows if r["overloaded_exit"] in narrow]
    w = [r for r in rows if r["overloaded_exit"] not in narrow]
    return n, w


def _subset_decide(rows):
    if len(rows) < 2:
        return {"verdict": "INSUFFICIENT", "n": len(rows)}
    return decide({k: [r[k] for r in rows]
                   for k in ("oracle", "static_nearest", "shortest_queue")})


def decide_stratified(per_seed, narrow=None):
    """分层:窄/宽过载出口子集各自判一次(spec §4 辅助判读)。"""
    narrow_rows, wide_rows = split_narrow_wide(per_seed, narrow)
    nd = _subset_decide(narrow_rows)
    if nd.get("verdict") == "GO":
        nd["verdict"] = "CONDITIONAL_GO"
    return {"narrow": nd, "wide": _subset_decide(wide_rows)}


class _Greedy:  # 把采样式 MAPPO 包成确定性评估策略(argmax)
    def __init__(self, pol):
        self.pol = pol

    def act(self, obs):
        return self.pol.act(obs, deterministic=True)


def decide_mappo(per_seed, baseline="shortest_queue"):
    """MAPPO 双闸(配对,与 decide_dispatch_paired 同口径):逐 seed 算
    mappo − baseline,配对消掉热点难度。t = mean_diff/SEM。
      G2(显著优)= t ≥ 3  → GO(论文主声明);
      G1(非劣)  = t > −3(不显著劣于基线);
      G2 不过但 G1 过 → FLAT(打平);G1 不过(t ≤ −3)→ FAIL(显著劣)。
    纯函数可单测。G3 上界定位在 main 由 summary 另算(需 frac_of_ub)。"""
    diffs = np.array([r["mappo"] - r[baseline] for r in per_seed], np.float64)
    n = int(diffs.size)
    if n < 2:
        return {"verdict": "INSUFFICIENT", "n": n}
    mean = float(diffs.mean())
    sd = float(diffs.std(ddof=1))
    sem = sd / (n ** 0.5)
    if sem > 0.0:
        t = mean / sem
    else:
        t = float("inf") if mean > 0 else (float("-inf") if mean < 0 else 0.0)
    g2 = t >= 3.0
    g1 = t > -3.0
    verdict = "GO" if g2 else ("FLAT" if g1 else "FAIL")
    return {"verdict": verdict, "g1_noninferior": bool(g1), "g2_superior": bool(g2),
            "baseline": baseline, "n": n, "mean_diff": mean, "sd_diff": sd,
            "sem": sem, "t": float(t), "diffs": [float(x) for x in diffs]}


# ---- 测量驱动(真 Godot) ----

def _overloaded_exit(center, layout_path):
    d = load_layout(layout_path)
    exits = sorted(d["exits"], key=lambda e: e["id"])
    i = min(range(len(exits)),
            key=lambda e: (center[0] - exits[e]["pos"][0]) ** 2
            + (center[1] - exits[e]["pos"][1]) ** 2)
    return exits[i]["id"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layout", default=LAYOUT_PATH)
    p.add_argument("--out", default=OUT_PATH)
    p.add_argument("--time-scale", type=float, default=1.0)
    p.add_argument("--seeds", type=int, default=N_SEEDS)  # 配对检验要更大 n
    p.add_argument("--ckpt", default="",
                   help="给定则加跑第五臂 mappo(load_mappo,贪心评估)")
    args = p.parse_args()
    n_seeds = args.seeds

    layout = load_layout(args.layout)
    meta = layout_meta(layout)
    ns, ne = meta["n_spaces"], meta["n_exits"]
    q_lo, q_hi = ns, ns + ne
    expected_obs = meta["expected_obs"]  # 52 维 → 204 维(2026-08-13 obs 扩充)
    region = tuple(layout["hotspot_region"])
    centers = {seed: hotspot_center(seed, region) for seed in range(n_seeds)}
    k = args.time_scale
    budget = 120.0 * k  # 有效 episode 预算(sim-s),与 Godot 侧一致
    # 窄/宽分层从所测布局读(消硬编码;w<1.5 = 窄)
    widths = {e["id"]: float(e.get("width", 1.0)) for e in layout["exits"]}
    narrow_set = {e for e, w in widths.items() if w < 1.5}
    # 理论上限(策略无关):每 seed 用热点圆心→各出口的 Euclidean 距离作行程
    ub_per_seed = {}
    exit_sorted = sorted(layout["exits"], key=lambda e: e["id"])
    ub_widths = [float(e.get("width", 1.0)) for e in exit_sorted]
    for seed in range(n_seeds):
        cx, cz = centers[seed]
        dists = [((cx - e["pos"][0]) ** 2 + (cz - e["pos"][1]) ** 2) ** 0.5
                 for e in exit_sorted]
        ub_per_seed[seed] = theoretical_ub(ub_widths, dists, MAX_PEDESTRIANS, budget)
    mean_ub = float(np.mean([u["evac_ub"] for u in ub_per_seed.values()]))
    mean_Tlb = float(np.mean([u["T_lb"] for u in ub_per_seed.values()]))

    arms, per_seed = {}, []
    arm_list = ["static_nearest", "shortest_queue", "oracle", "central_dispatch"]
    if args.ckpt:
        arm_list.append("mappo")  # 第五臂:学出的策略(贪心评估)
    for arm in arm_list:
        venv = VecEnv(n_instances=1, base_port=BASE_PORT,
                      layout_path=args.layout, time_scale=k)
        try:
            assert venv.single_obs_size == expected_obs
            n_agents = len(venv.possible_agents)
            if arm == "static_nearest":
                policy = StaticNearestPolicy(args.layout, n_agents, venv.n_actions)
            elif arm == "shortest_queue":
                policy = RulePolicy(venv.single_obs_size, n_agents, venv.n_actions,
                                    queue_lo=venv.obs_offsets.get("exit_queue_lo"))
            elif arm == "oracle":
                policy = OracleDetourPolicy(args.layout, n_agents, venv.n_actions)
            elif arm == "mappo":
                policy = _Greedy(load_mappo(args.ckpt, venv.single_obs_size,
                                            n_agents, venv.n_actions,
                                            dynamic_len=meta["dynamic_len"],
                                            static_len=meta["static_len"]))
            else:
                policy = CentralDispatchPolicy(n_agents)  # Godot 侧调度,零动作
            records = []
            for seed in range(n_seeds):
                if arm == "oracle":
                    policy.set_hotspot(centers[seed])
                rec = run_episode(venv, policy, n_agents, q_lo, q_hi, seed,
                                  episode_budget=budget,
                                  central_dispatch=(arm == "central_dispatch"))
                records.append(rec)
                if arm == "oracle":
                    per_seed.append({"seed": seed, "center": list(centers[seed]),
                                     "overloaded_exit": _overloaded_exit(
                                         centers[seed], args.layout),
                                     "oracle": rec["final_evacuated_ratio"],
                                     "sim_time": rec["sim_time"],
                                     "story_time": rec["sim_time"] / k})
                print(f"[{arm}] seed={seed} evac={rec['final_evacuated_ratio']:.3f} "
                      f"queue={rec['max_queue']:.3f} sim_t={rec['sim_time']:.1f}",
                      flush=True)
            arms[arm] = records
        finally:
            venv.close()

    # 把 static/sq/dispatch(/mappo)的 evac 回填进 per_seed(供分层);理论上限随行
    for i, row in enumerate(per_seed):
        row["static_nearest"] = arms["static_nearest"][i]["final_evacuated_ratio"]
        row["shortest_queue"] = arms["shortest_queue"][i]["final_evacuated_ratio"]
        row["central_dispatch"] = arms["central_dispatch"][i]["final_evacuated_ratio"]
        if "mappo" in arms:
            row["mappo"] = arms["mappo"][i]["final_evacuated_ratio"]
        row["evac_ub"] = ub_per_seed[i]["evac_ub"]
        row["T_lb"] = ub_per_seed[i]["T_lb"]

    summary = {a: summarize(recs) for a, recs in arms.items()}
    # 相对理论上限:占上限比 + 全疏散完成时间(仅统计真跑完的 episode)vs T_lb
    for a in arms:
        summary[a]["frac_of_ub"] = (
            summary[a]["final_evacuated_ratio"]["mean"] / mean_ub)
        ft = [r["sim_time"] for r in arms[a] if r["end_reason"] == "full_evac"]
        summary[a]["n_full_evac"] = len(ft)
        summary[a]["time_to_full_evac_mean"] = float(np.mean(ft)) if ft else None
    evac = {a: [r["final_evacuated_ratio"] for r in recs]
            for a, recs in arms.items()}
    gate = decide_dispatch(evac)  # 未配对 3σ 效应量闸门(预注册,并列报告)
    gate_paired = decide_dispatch_paired(per_seed)  # 配对 t 闸门(配对设计正确检验)
    strat = decide_stratified(per_seed, narrow=narrow_set)
    gate_mappo = decide_mappo(per_seed) if "mappo" in arms else None  # MAPPO 双闸

    results = {"arms": summary, "per_seed": per_seed, "centers":
               {str(s): list(c) for s, c in centers.items()},
               "gate": gate, "gate_paired": gate_paired, "stratified": strat,
               "theory": {"evac_ub_mean": mean_ub, "T_lb_mean": mean_Tlb,
                          "total_capacity": ub_per_seed[0]["total_capacity"],
                          "note": "策略无关绝对上限;Euclidean 行程=乐观上界,v_max=1.6"},
               "caliber_note": "COMPLIANCE_PROB removed 2026-08-10 (服从率 1.0);sn/sq/oracle 与前两轮几乎逐位相同(服从率非瓶颈)",
               "n_seeds": n_seeds, "max_pedestrians": MAX_PEDESTRIANS,
               "time_scale": k, "episode_budget_sim_s": budget}
    if gate_mappo is not None:
        # G3 上界定位:MAPPO 在 [sq, dispatch] 区间的落点 + worst-case
        results["mappo_gate"] = gate_mappo
        results["mappo_positioning"] = {
            "mappo_frac_of_ub": summary["mappo"]["frac_of_ub"],
            "sq_frac_of_ub": summary["shortest_queue"]["frac_of_ub"],
            "dispatch_frac_of_ub": summary["central_dispatch"]["frac_of_ub"],
            "mappo_worst_seed": min(r["final_evacuated_ratio"] for r in arms["mappo"]),
            "sq_worst_seed": min(r["final_evacuated_ratio"] for r in arms["shortest_queue"]),
            "dispatch_worst_seed": min(r["final_evacuated_ratio"] for r in arms["central_dispatch"])}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== hotspot_headroom ===")
    for a in arms:
        s = summary[a]["final_evacuated_ratio"]
        print(f"{a:<16} evac {s['mean']:.4f} ± {s['std']:.4f}  "
              f"queue {summary[a]['max_queue']['mean']:.3f}")
    print(f"GATE(unpaired 3σ): {gate['verdict']}  diff={gate['diff']:.4f} "
          f"3σ={gate['sigma3']:.4f} (vs {gate['stronger_baseline']})")
    print(f"GATE(paired t):      {gate_paired['verdict']}  "
          f"mean_diff={gate_paired.get('mean_diff', float('nan')):.4f} "
          f"t={gate_paired.get('t', float('nan')):.2f} "
          f"(n={gate_paired.get('n')}, vs {gate_paired.get('baseline')})")
    if gate_mappo is not None:
        pos = results["mappo_positioning"]
        print(f"MAPPO GATE:          {gate_mappo['verdict']}  "
              f"mean_diff={gate_mappo.get('mean_diff', float('nan')):.4f} "
              f"t={gate_mappo.get('t', float('nan')):.2f} "
              f"(G1非劣={gate_mappo['g1_noninferior']} G2显著优={gate_mappo['g2_superior']})")
        print(f"  G3 定位: 占上限 mappo {pos['mappo_frac_of_ub']*100:.1f}%  "
              f"sq {pos['sq_frac_of_ub']*100:.1f}%  dispatch {pos['dispatch_frac_of_ub']*100:.1f}%  |  "
              f"worst-seed mappo {pos['mappo_worst_seed']:.3f} sq {pos['sq_worst_seed']:.3f} "
              f"dispatch {pos['dispatch_worst_seed']:.3f}")
    print(f"\n理论上限: evac_ub={mean_ub:.3f}  T_lb={mean_Tlb:.0f} sim-s  "
          f"(总吞吐 {ub_per_seed[0]['total_capacity']:.2f} 人/s)")
    for a in arms:
        fu = summary[a]["frac_of_ub"]
        tt = summary[a]["time_to_full_evac_mean"]
        tts = f"{tt:.0f}s" if tt is not None else "—(未全疏散)"
        print(f"  {a:<16} 占上限 {fu*100:5.1f}%  全疏散时间 {tts} "
              f"(n_full={summary[a]['n_full_evac']}/{n_seeds})")
    print(f"narrow subset: {strat['narrow'].get('verdict')} "
          f"(n={strat['narrow'].get('n', len(split_narrow_wide(per_seed, narrow_set)[0]))})")
    print(f"time_scale={k} budget={budget:.0f} sim-s")
    print(f"JSON: {args.out}")


if __name__ == "__main__":
    main()
