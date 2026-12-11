"""Bare causal test: do guide signs have a measurable effect in the REAL Godot
sim (no world model)? Two arms, same seeds, same initial conditions, 1000
pedestrians, 5 seeds each:

  rule       — existing RulePolicy (shortest-queue guidance).
  all_to_one — constant policy, every sign points to exit 0 (worst case).

Per episode records evac_steps, max_queue, final_evacuated_ratio, total_reward.
Env protocol mirrors collect_data._rollout_episode exactly. Read-only
measurement: modifies nothing else in the repo.

Run: cd python && python3 -m station_rl.sign_bare_test
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from station_rl.layout_encoder import layout_meta, load_layout
from station_rl.rule_policy import RulePolicy
from station_rl.vec_env import VecEnv

N_SEEDS = 5
MAX_PEDESTRIANS = 1000
BASE_PORT = 11040
LAYOUT_PATH = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "..", "stages", "station", "station_layout.json"))
OUT_PATH = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "runs", "sign_bare_test", "results.json"))


class AllToOnePolicy:  # constant worst-case arm, duck type = RulePolicy
    def __init__(self, n_agents):
        self.n_agents = n_agents

    def act(self, obs):
        return (np.full(self.n_agents, 0, np.int64),
                np.zeros(self.n_agents, np.float32), 0.0)


class CentralDispatchPolicy:  # 系统最优贪心代理臂(Godot 侧调度),duck type = RulePolicy
    def __init__(self, n_agents):
        self.n_agents = n_agents

    def act(self, obs):  # 零动作:调度在 Godot central_dispatcher,不占牌通道
        return (np.zeros(self.n_agents, np.int64),
                np.zeros(self.n_agents, np.float32), 0.0)


def run_episode(venv, policy, n_agents, q_lo, q_hi, seed,
                episode_budget: float = 120.0, central_dispatch: bool = False):
    """Mirror of collect_data._rollout_episode (instance 0), plus metric extraction.

    env.step clears e.agents on done, so VecEnv returns a ZERO obs on the
    terminal step — the last real obs is the one the final action was taken
    from. final_evacuated_ratio is therefore taken from the terminal info's
    absolute evacuated count (exact), not from the zeroed obs.
    central_dispatch=True 透传 reset 的 central_dispatch 键(第四臂开关)。"""
    opts = {"max_pedestrians": MAX_PEDESTRIANS}
    if central_dispatch:
        opts["central_dispatch"] = True
    obs, _ = venv.envs[0].reset(seed=seed, options=opts)
    o = obs[venv.possible_agents[0]]
    evac_steps = 0
    max_queue = float(np.max(o[q_lo:q_hi]))
    total_reward = 0.0
    done = False
    evacuated = 0
    sim_time = 0.0
    while not done:
        a, _, _ = policy.act(o)
        joint = np.zeros((venv.n, n_agents), np.int64); joint[0] = a
        nobs, rews, dones, infos = venv.step(joint)
        total_reward += float(rews[0])
        evac_steps += 1
        max_queue = max(max_queue, float(np.max(nobs[0][q_lo:q_hi])))
        if dones[0]:
            info = infos[0].get(venv.possible_agents[0], {})
            evacuated = info.get("evacuated", 0)
            sim_time = info.get("sim_time", 0.0)
        else:
            o = nobs[0]
        done = bool(dones[0])
    return {"evac_steps": evac_steps, "max_queue": max_queue,
            "final_evacuated_ratio": evacuated / MAX_PEDESTRIANS,
            "total_reward": total_reward,
            "sim_time": sim_time,
            "end_reason": "full_evac" if sim_time < episode_budget else "timeout"}


def summarize(records):
    out = {"seeds": records}
    for k in ("evac_steps", "max_queue", "final_evacuated_ratio", "total_reward"):
        v = np.array([r[k] for r in records], np.float64)
        out[k] = {"mean": float(v.mean()), "std": float(v.std())}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layout", default=LAYOUT_PATH)
    p.add_argument("--out", default=OUT_PATH)
    args = p.parse_args()

    meta = layout_meta(load_layout(args.layout))
    ns, ne = meta["n_spaces"], meta["n_exits"]
    q_lo, q_hi = ns, ns + ne  # parse_obs: queues = obs[ns:ns+ne]
    expected_obs = ns + 2 * ne + meta["n_signs"] * ne + meta["n_signs"] + 2
    results = {"arms": {}, "n_seeds": N_SEEDS, "max_pedestrians": MAX_PEDESTRIANS}

    for arm in ("rule", "all_to_one"):
        venv = VecEnv(n_instances=1, base_port=BASE_PORT, layout_path=args.layout)
        try:
            assert venv.single_obs_size == expected_obs, (
                f"obs_size {venv.single_obs_size} != layout formula {expected_obs}")
            n_agents = len(venv.possible_agents)
            policy = (RulePolicy(venv.single_obs_size, n_agents, venv.n_actions,
                              queue_lo=venv.obs_offsets.get("exit_queue_lo"))
                      if arm == "rule" else AllToOnePolicy(n_agents))
            records = []
            for seed in range(N_SEEDS):
                rec = run_episode(venv, policy, n_agents, q_lo, q_hi, seed)
                records.append(rec)
                print(f"[{arm}] seed={seed} evac_steps={rec['evac_steps']} "
                      f"max_queue={rec['max_queue']:.3f} "
                      f"final_ratio={rec['final_evacuated_ratio']:.3f} "
                      f"reward={rec['total_reward']:.1f} "
                      f"sim_time={rec['sim_time']:.0f} "
                      f"end={rec['end_reason']}", flush=True)
            results["arms"][arm] = summarize(records)
        finally:
            venv.close()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)

    keys = ("evac_steps", "max_queue", "final_evacuated_ratio", "total_reward")
    print("\n=== sign_bare_test (n_seeds=%d, max_pedestrians=%d) ===" % (N_SEEDS, MAX_PEDESTRIANS))
    print(f"{'arm':<10} " + " ".join(f"{k:>24}" for k in keys))
    for arm, s in results["arms"].items():
        print(f"{arm:<10} " + " ".join(
            f"{s[k]['mean']:>12.2f} ± {s[k]['std']:<8.2f}" for k in keys))
    print(f"\nJSON: {args.out}")


if __name__ == "__main__":
    main()
