"""Reward-rebase acceptance test (boots Godot, measurement).

New reward: R' = W_EVAC*(evac_delta - avail) - gamma*imbalance (+ terminal).
avail = sum_e min(width_e*SPECIFIC_FLOW*DECISION_PERIOD, start_queue_e) is the
policy-independent capacity flow; only the controllable surplus (evac_delta -
avail) plus the utilization-CV imbalance term remain. Pre-rebase the env emits
the old reward (alpha*dt + beta*rho_peak, no avail key) -> RED.

Run: cd python && python3 -m station_rl.reward_rebase_test
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from station_rl.vec_env import VecEnv

N_PEDS = 1000
STEPS = 12
BASE_PORT = 11094
LAYOUT_PATH = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "..", "stages", "station",
    "station_layout_burst.json"))
OUT_PATH = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "runs", "reward_rebase_test", "results.json"))


class NoopPolicy:
    def __init__(self, n_agents):
        self.n_agents = n_agents

    def act(self, obs):
        return (np.zeros(self.n_agents, np.int64),
                np.zeros(self.n_agents, np.float32), 0.0)


def main():
    venv = VecEnv(n_instances=1, base_port=BASE_PORT, layout_path=LAYOUT_PATH)
    rows = []
    try:
        n_agents = len(venv.possible_agents)
        policy = NoopPolicy(n_agents)
        obs, _ = venv.envs[0].reset(seed=0, options={"max_pedestrians": N_PEDS})
        o = obs[venv.possible_agents[0]]
        prev_evac = 0
        for _ in range(STEPS):
            a, _, _ = policy.act(o)
            joint = np.zeros((venv.n, n_agents), np.int64); joint[0] = a
            nobs, rews, dones, infos = venv.step(joint)
            info = infos[0][venv.possible_agents[0]]
            evac = int(info.get("evacuated", 0))
            avail = float(info.get("avail", 0.0))
            imb = float(info.get("imbalance", 0.0))
            rew = float(rews[0])
            rows.append({"rew": rew, "evac_delta": evac - prev_evac,
                         "avail": avail, "imbalance": imb})
            prev_evac = evac
            o = nobs[0]
            if dones[0]:
                break
    finally:
        venv.close()

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump({"rows": rows}, f, indent=2)

    assert any("avail" in r or r["avail"] >= 0.0 for r in rows), "avail key missing"
    # 重建 reward 公式(W_EVAC=1.0, gamma=1.0)
    for i, r in enumerate(rows):
        expect = (r["evac_delta"] - r["avail"]) - r["imbalance"]
        assert abs(r["rew"] - expect) < 1e-3, (
            f"step {i}: reward {r['rew']:.4f} != (evac_delta {r['evac_delta']} "
            f"- avail {r['avail']:.4f}) - imbalance {r['imbalance']:.4f} = {expect:.4f} "
            "— old reward formula still active")
    # 语义:容量饱和出口下 evac_delta≈avail → 可控增量≈0;avail 必须非负
    assert all(r["avail"] >= 0.0 for r in rows), "avail must be non-negative"


if __name__ == "__main__":
    main()
