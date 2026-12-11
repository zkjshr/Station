"""Door-queue absorption model acceptance test (boots Godot, measurement).

Two exits, widths 2.0 vs 1.0, no signs: pedestrians split ~50/50 by nearest
exit, both queues saturate, so evacuated ratio must approach the width ratio
2:1. On the old walk-through-door mechanics both exits drain at walking pace
and the ratio stays ~1 — this test is RED before the model and GREEN after.

Run: cd python && python3 -m station_rl.door_queue_test
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from station_rl.vec_env import VecEnv

# 600 (not 300): combined drain capacity (2.0+1.0)*1.3 = 3.9 peds/s clears 300
# inside the 120s episode cap, degenerating the ratio to the 50/50 arrival
# split. At 600, absorption is still binding at timeout so the width ratio shows.
N_PEDS = 600
BASE_PORT = 11060
LAYOUT_PATH = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "..", "stages", "station",
    "station_layout_door_test.json"))
OUT_PATH = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "runs", "door_queue_test", "results.json"))


class NoopPolicy:  # no signs in the test layout; actions are irrelevant
    def __init__(self, n_agents):
        self.n_agents = n_agents

    def act(self, obs):
        return (np.zeros(self.n_agents, np.int64),
                np.zeros(self.n_agents, np.float32), 0.0)


def main():
    venv = VecEnv(n_instances=1, base_port=BASE_PORT, layout_path=LAYOUT_PATH)
    try:
        n_agents = len(venv.possible_agents)
        policy = NoopPolicy(n_agents)
        obs, _ = venv.envs[0].reset(seed=0, options={"max_pedestrians": N_PEDS})
        o = obs[venv.possible_agents[0]]
        peak_queues = np.zeros(venv.n_actions, np.float64)
        evacuated_per_exit = {}
        done = False
        while not done:
            a, _, _ = policy.act(o)
            joint = np.zeros((venv.n, n_agents), np.int64); joint[0] = a
            nobs, rews, dones, infos = venv.step(joint)
            # queue lengths live at obs[ns : ns+ne]; door test: ns=2, ne=2
            peak_queues = np.maximum(peak_queues, np.asarray(nobs[0][2:4], np.float64))
            if dones[0]:
                info = infos[0].get(venv.possible_agents[0], {})
                evacuated_per_exit = info.get("evacuated_per_exit", {})
            else:
                o = nobs[0]
            done = bool(dones[0])
    finally:
        venv.close()

    ea = float(evacuated_per_exit.get("exit_south_a", 0))
    eb = float(evacuated_per_exit.get("exit_south_b", 0))
    ratio = ea / max(eb, 1.0)
    result = {"evac_a": ea, "evac_b": eb, "ratio": ratio,
              "peak_queues": peak_queues.tolist(), "n_peds": N_PEDS}
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))

    assert ea + eb > 0, "nobody evacuated — absorption broken"
    assert peak_queues.max() > 0.01, "no queue ever formed — join scan broken"
    assert 1.4 <= ratio <= 2.6, f"evac ratio {ratio:.2f} not in [1.4, 2.6] (width 2:1)"


if __name__ == "__main__":
    main()
