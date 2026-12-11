"""M5 C-line pass/fail evaluation: converged MAPPO vs rule baseline, real
Godot, 5 seeds x 1000 pedestrians. Protocol reuses sign_bare_test.run_episode
exactly (same metric extraction, same terminal-info handling).

Pass line (dual, spec §3.2):
  1. mappo final_evacuated_ratio.mean > 0.6862  (new rule anchor, M5c Task 2)
  2. mappo max_queue.mean <= rule max_queue.mean  (peak queue not worsened)

Honest reporting: both arms' full stats land in results.json regardless.

Run: cd python && python3 -m station_rl.converged_eval [--ckpt PATH]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from station_rl.layout_encoder import layout_meta, load_layout
from station_rl.mappo import load_mappo
from station_rl.rule_policy import RulePolicy
from station_rl.sign_bare_test import (run_episode, summarize, N_SEEDS,
                                       MAX_PEDESTRIANS, LAYOUT_PATH)
from station_rl.vec_env import VecEnv

RULE_ANCHOR = 0.6862  # M5c Task 2 bare re-baseline, door-queue env
BASE_PORT = 11080
DEFAULT_CKPT = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "runs", "m5c_line_train", "ckpt_final.pt"))
OUT_PATH = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "runs", "converged_eval", "results.json"))


class GreedyMAPPO:  # deterministic eval: argmax instead of sample
    def __init__(self, pol):
        import torch
        self._pol = pol
        self._torch = torch

    def act(self, obs):
        o = self._torch.as_tensor(obs, dtype=self._torch.float32).unsqueeze(0)
        with self._torch.no_grad():
            logits = self._pol.actor(self._pol._actor_in(o)).squeeze(0)
        a = logits.argmax(dim=-1).numpy()
        return (a, np.zeros(len(a), np.float32), 0.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--seeds", type=int, default=N_SEEDS)
    p.add_argument("--layout", default=LAYOUT_PATH)
    p.add_argument("--anchor", type=float, default=RULE_ANCHOR)
    p.add_argument("--out", default=OUT_PATH)
    args = p.parse_args()

    meta = layout_meta(load_layout(args.layout))
    ns, ne = meta["n_spaces"], meta["n_exits"]
    q_lo, q_hi = ns, ns + ne
    results = {"arms": {}, "n_seeds": args.seeds,
               "max_pedestrians": MAX_PEDESTRIANS, "ckpt": args.ckpt}

    for arm in ("mappo", "rule"):
        venv = VecEnv(n_instances=1, base_port=BASE_PORT,
                      layout_path=args.layout)
        try:
            n_agents = len(venv.possible_agents)
            if arm == "mappo":
                pol = load_mappo(args.ckpt, venv.single_obs_size, n_agents,
                                 venv.n_actions)
                policy = GreedyMAPPO(pol)
            else:
                policy = RulePolicy(venv.single_obs_size, n_agents, venv.n_actions,
                                    queue_lo=venv.obs_offsets.get("exit_queue_lo"))
            records = []
            for seed in range(args.seeds):
                rec = run_episode(venv, policy, n_agents, q_lo, q_hi, seed)
                records.append(rec)
                print(f"[{arm}] seed={seed} ratio={rec['final_evacuated_ratio']:.3f} "
                      f"max_queue={rec['max_queue']:.3f} reward={rec['total_reward']:.1f}",
                      flush=True)
            results["arms"][arm] = summarize(records)
        finally:
            venv.close()

    m, r = results["arms"]["mappo"], results["arms"]["rule"]
    results["pass"] = {
        "evac_beats_anchor": bool(m["final_evacuated_ratio"]["mean"] > args.anchor),
        "queue_not_worse": bool(m["max_queue"]["mean"] <= r["max_queue"]["mean"]),
    }
    results["pass"]["overall"] = bool(all(results["pass"].values()))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["pass"], indent=2))
    print(f"JSON: {args.out}")


if __name__ == "__main__":
    main()
