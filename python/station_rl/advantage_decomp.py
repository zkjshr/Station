"""Advantage capacity-decomposition diagnostic (boots Godot, measurement).

On the CURRENT (pre-rebase) burst reward, how much of r_t is explained by the
policy-independent capacity term avail_t = sum_e min(width_e*SPECIFIC_FLOW*DT,
queue_e)? R2_avail > 0.9 -> reward is capacity-bound -> rebasing (Task 3) is
the right move. Run BEFORE Task 3 (rebase changes reward semantics).

Run: cd python && python3 -m station_rl.advantage_decomp
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from station_rl.vec_env import VecEnv
from station_rl.layout_encoder import load_layout

SPECIFIC_FLOW = 1.3   # mirrors SimParams.SPECIFIC_FLOW
DECISION_PERIOD = 2.0  # mirrors SimParams.DECISION_PERIOD
N_PEDS = 1000
STEPS = 60
BASE_PORT = 11092
LAYOUT_PATH = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "..", "stages", "station",
    "station_layout_burst.json"))
OUT_PATH = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "runs", "advantage_decomp", "results.json"))
NS, NE = 2, 4  # burst layout: 2 spaces, 4 exits -> queues at obs[NS:NS+NE]


class NoopPolicy:  # constant arm: action 0 points every sign at exit_east (all_to_one)
    def __init__(self, n_agents):
        self.n_agents = n_agents

    def act(self, obs):
        return (np.zeros(self.n_agents, np.int64),
                np.zeros(self.n_agents, np.float32), 0.0)


def main():
    layout = load_layout(LAYOUT_PATH)
    # exit widths in ALPHABETICAL order (matches obs queue slot order)
    widths = [float(e.get("width", 1.0))
              for e in sorted(layout["exits"], key=lambda e: e["id"])]
    cap = np.array([w * SPECIFIC_FLOW * DECISION_PERIOD for w in widths])
    venv = VecEnv(n_instances=1, base_port=BASE_PORT, layout_path=LAYOUT_PATH)
    r_ts, avails, d_evacs = [], [], []
    try:
        n_agents = len(venv.possible_agents)
        policy = NoopPolicy(n_agents)
        obs, _ = venv.envs[0].reset(seed=0, options={"max_pedestrians": N_PEDS})
        o = obs[venv.possible_agents[0]]
        prev_evac_frac = float(o[-2])
        for _ in range(STEPS):
            start_q = np.asarray(o[NS:NS + NE], np.float64) * N_PEDS  # window-start queues
            avail = float(np.minimum(cap, start_q).sum())
            a, _, _ = policy.act(o)
            joint = np.zeros((venv.n, n_agents), np.int64); joint[0] = a
            nobs, rews, dones, infos = venv.step(joint)
            o = nobs[0]
            r_ts.append(float(rews[0]))
            avails.append(avail)
            evac_frac = float(o[-2])
            d_evacs.append((evac_frac - prev_evac_frac) * N_PEDS)
            prev_evac_frac = evac_frac
            if dones[0]:
                break
    finally:
        venv.close()

    r = np.asarray(r_ts); av = np.asarray(avails)
    # 一元回归 R^2(容量分量解释力)
    ss_res = float(((r - av) ** 2).sum())
    ss_tot = float(((r - r.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 0.0
    resid_frac = float(np.var(r - av) / np.var(r)) if float(np.var(r)) > 1e-9 else 0.0
    result = {"n_steps": len(r_ts), "r2_avail": r2, "residual_frac": resid_frac,
              "mean_r": float(r.mean()), "mean_avail": float(av.mean()),
              "mean_d_evac": float(np.mean(d_evacs))}
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
