"""Burst-spawn scenario acceptance test (boots Godot, measurement).

station_layout_burst.json: spawn_mode=burst prepopulates the full cohort at
reset (t=0 saturated), 70/30 platform/hall by zone weight, and a narrow
0.8m north exit right next to the platform crowd. Under trickle spawn the
reset obs shows ~0 pedestrians (10/s arrival) -> RED before the mechanism.

Run: cd python && python3 -m station_rl.burst_spawn_test
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from station_rl.vec_env import VecEnv

N_PEDS = 1000
STEPS = 8
BASE_PORT = 11090
LAYOUT_PATH = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "..", "stages", "station",
    "station_layout_burst.json"))
OUT_PATH = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "runs", "burst_spawn_test", "results.json"))
PLATFORM_AREA, HALL_AREA = 1600.0, 3200.0  # 80x20 / 80x40 from layout spaces
NORTH_QUEUE_IDX = 3  # exits sorted: east, north, south, west; queues at obs[2:6]


class NoopPolicy:  # signs stay at layout defaults (greedy nearest-exit)
    def __init__(self, n_agents):
        self.n_agents = n_agents

    def act(self, obs):
        return (np.zeros(self.n_agents, np.int64),
                np.zeros(self.n_agents, np.float32), 0.0)


def main():
    venv = VecEnv(n_instances=1, base_port=BASE_PORT, layout_path=LAYOUT_PATH)
    north_queues = []
    try:
        # obs = ns + 2*ne + n_signs*ne + n_signs + 2 = 2+8+16+4+2 = 32(含每牌局部密度)
        assert venv.single_obs_size == 32, f"obs_size {venv.single_obs_size} != 32"
        n_agents = len(venv.possible_agents)
        policy = NoopPolicy(n_agents)
        obs, _ = venv.envs[0].reset(seed=0, options={"max_pedestrians": N_PEDS})
        o = obs[venv.possible_agents[0]]
        platform_n = float(o[0]) * PLATFORM_AREA
        hall_n = float(o[1]) * HALL_AREA
        north_queues.append(float(o[NORTH_QUEUE_IDX]))
        for _ in range(STEPS):
            a, _, _ = policy.act(o)
            joint = np.zeros((venv.n, n_agents), np.int64); joint[0] = a
            nobs, rews, dones, infos = venv.step(joint)
            north_queues.append(float(nobs[0][NORTH_QUEUE_IDX]))
            if dones[0]:
                break
            o = nobs[0]
    finally:
        venv.close()

    total = platform_n + hall_n
    result = {"platform_at_reset": platform_n, "hall_at_reset": hall_n,
              "total_at_reset": total,
              "platform_frac": platform_n / max(total, 1.0),
              "north_queue_traj": north_queues}
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))

    assert total > 0.95 * N_PEDS, (
        f"only {total:.0f} pedestrians at reset — burst prepopulation missing "
        "(trickle would show ~0)")
    assert 0.62 <= result["platform_frac"] <= 0.78, (
        f"platform fraction {result['platform_frac']:.3f} not ~0.70 "
        "(zone weights broken)")
    assert north_queues[-1] > 0.01, (
        f"north queue {north_queues[-1]:.4f} never formed — greedy default "
        "not biting (or north exit unreachable)")


if __name__ == "__main__":
    main()
