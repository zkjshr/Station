"""Utilization-balanced reward acceptance test (boots Godot, measurement).

Door-test layout: 2 exits widths 2.0/1.0, NoopPolicy. Both queues saturate, so
both exits absorb at their own capacity -> utilization ~1.0 each -> the new
imbalance (utilization CV) stays near 0, while the OLD head-count CV of queue
lengths stays large (narrow door's queue grows ~2x faster). RED before the
reward restructure (imbalance = queue CV > 0.2), GREEN after.

Run: cd python && python3 -m station_rl.reward_utilization_test
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from station_rl.vec_env import VecEnv

N_PEDS = 600
WARMUP_STEPS = 15   # let both queues saturate before sampling imbalance
SAMPLE_STEPS = 20
BASE_PORT = 11070
LAYOUT_PATH = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "..", "stages", "station",
    "station_layout_door_test.json"))
OUT_PATH = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "runs", "reward_utilization_test", "results.json"))


class NoopPolicy:  # door-test layout: sign actions irrelevant to the split
    def __init__(self, n_agents):
        self.n_agents = n_agents

    def act(self, obs):
        return (np.zeros(self.n_agents, np.int64),
                np.zeros(self.n_agents, np.float32), 0.0)


def _cv(xs):
    v = np.asarray(xs, np.float64)
    return float(v.std() / max(v.mean(), 1.0))


def main():
    venv = VecEnv(n_instances=1, base_port=BASE_PORT, layout_path=LAYOUT_PATH)
    imbalances, queue_cvs = [], []
    try:
        n_agents = len(venv.possible_agents)
        policy = NoopPolicy(n_agents)
        obs, _ = venv.envs[0].reset(seed=0, options={"max_pedestrians": N_PEDS})
        o = obs[venv.possible_agents[0]]
        # door-test layout: ns=2 spaces, ne=2 exits -> queues at obs[2:4]
        for t in range(WARMUP_STEPS + SAMPLE_STEPS):
            a, _, _ = policy.act(o)
            joint = np.zeros((venv.n, n_agents), np.int64); joint[0] = a
            nobs, rews, dones, infos = venv.step(joint)
            if t >= WARMUP_STEPS:
                queues = np.asarray(nobs[0][2:4], np.float64) * N_PEDS
                queue_cvs.append(_cv(queues))
                info = infos[0].get(venv.possible_agents[0], {})
                imbalances.append(float(info.get("imbalance", np.nan)))
            if dones[0]:
                break
            o = nobs[0]
    finally:
        venv.close()

    result = {"imbalance_mean": float(np.mean(imbalances)),
              "queue_cv_mean": float(np.mean(queue_cvs)),
              "n_samples": len(imbalances)}
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))

    assert result["n_samples"] >= SAMPLE_STEPS // 2, "episode ended before sampling"
    assert result["queue_cv_mean"] > 0.2, (
        f"head-count queue CV {result['queue_cv_mean']:.3f} not large — "
        "test cannot discriminate utilization-CV from queue-CV")
    assert result["imbalance_mean"] < 0.2, (
        f"imbalance {result['imbalance_mean']:.3f} >= 0.2 — "
        "still head-count CV (or utilization badly unbalanced)")


if __name__ == "__main__":
    main()
