"""MAPPO learning proof — the M5 acceptance signal (spec 10.2 #3).

  cd python && python3 -m station_rl.run_proof \
      --instances 2 --pedestrians 200 --steps 600 --rounds 6

Small-scale, local CPU. Trains MAPPO on the M-tier station VecEnv and, under
the SAME harness, evaluates two frozen reference policies: the fixed rule
baseline and a uniform-random policy. Prints + saves (runs/m5_proof/) a
learning curve (round -> MAPPO mean episode return) and a final comparison:
MAPPO's episode return must rise over training and end ABOVE rule and random.

Rule and random are never updated; MAPPO is additionally evaluated frozen
after training with the same episode protocol, so all three final numbers are
directly comparable.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from station_rl.vec_env import VecEnv
from station_rl.mappo import MAPPO, collect
from station_rl.rule_policy import RulePolicy


class RandomPolicy:
    """Uniform random actions, duck-typed like MAPPO (no learning)."""

    def __init__(self, obs_size, n_agents, n_actions, seed=0, **_kw):
        self.n_agents, self.n_actions = n_agents, n_actions
        self._rng = np.random.default_rng(seed)

    def act(self, obs):
        a = self._rng.integers(0, self.n_actions, size=self.n_agents)
        return a.astype(np.int64), np.zeros(self.n_agents, np.float32), 0.0

    def update(self, batch):
        return {}


def evaluate(venv, policy, n_episodes, seed, max_pedestrians):
    """Frozen-policy evaluation: run until each instance finishes n_episodes
    full episodes; return the flat list of completed episode returns."""
    n = venv.n
    agent0 = venv.possible_agents[0]
    n_agents = len(venv.possible_agents)
    opts = {"max_pedestrians": max_pedestrians} if max_pedestrians else None
    obs = venv.reset(seed=seed, max_pedestrians=max_pedestrians)
    ep_ret = np.zeros(n, np.float32)
    completed = [[] for _ in range(n)]
    steps = 0
    while min(len(c) for c in completed) < n_episodes:
        actions = np.zeros((n, n_agents), np.int64)
        for i in range(n):
            a, _, _ = policy.act(obs[i])
            actions[i] = a
        obs, rews, dones, infos = venv.step(actions)
        ep_ret += rews
        steps += 1
        for i in range(n):
            if not dones[i]:
                continue
            crashed = bool(infos[i].get(agent0, {}).get("crashed", False))
            if not crashed:
                completed[i].append(float(ep_ret[i]))
            ep_ret[i] = 0.0
            o, _ = venv.envs[i].reset(seed=seed + 31337 * steps + i,
                                      options=opts)
            obs[i] = o[agent0]
    return [r for c in completed for r in c[:n_episodes]]


def main() -> None:
    p = argparse.ArgumentParser(description="M5 MAPPO learning proof")
    p.add_argument("--instances", type=int, default=2)
    p.add_argument("--pedestrians", type=int, default=200)
    p.add_argument("--steps", type=int, default=600,
                   help="approx. total MAPPO env steps per instance")
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--eval-episodes", type=int, default=3,
                   help="frozen-eval episodes per instance per policy")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/m5_proof")
    p.add_argument("--base-port", type=int, default=11008)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    metrics_path = os.path.join(args.out, "metrics.jsonl")
    summary_path = os.path.join(args.out, "summary.txt")

    rollout_steps = max(1, args.steps // args.rounds)
    t_start = time.perf_counter()
    venv = VecEnv(n_instances=args.instances, base_port=args.base_port)
    lines = []
    try:
        dims = dict(obs_size=venv.single_obs_size,
                    n_agents=len(venv.possible_agents),
                    n_actions=venv.n_actions)
        # RulePolicy 需要真实的队列槽位起点;MAPPO/Random 会忽略这个键。
        rule_dims = dict(dims, queue_lo=venv.obs_offsets.get("exit_queue_lo"))
        mappo = MAPPO(**dims, seed=args.seed)
        header = (f"proof: instances={args.instances} pedestrians={args.pedestrians} "
                  f"rounds={args.rounds} rollout_steps={rollout_steps} "
                  f"eval_episodes={args.eval_episodes} {dims}")
        print(header)
        lines.append(header)

        curve = []
        with open(metrics_path, "a", encoding="utf-8") as fh:
            # ---- MAPPO training curve -------------------------------------
            for rnd in range(1, args.rounds + 1):
                t0 = time.perf_counter()
                batch = collect(venv, mappo, rollout_steps,
                                seed=args.seed + 1000 * rnd,
                                max_pedestrians=args.pedestrians)
                stats = mappo.update(batch)
                wall = time.perf_counter() - t0
                ep_returns = batch["ep_returns"]
                mean_ret = float(np.mean(ep_returns)) if ep_returns else None
                curve.append(mean_ret)
                rec = {"kind": "train", "round": rnd, "algo": "mappo",
                       "n_episodes": len(ep_returns),
                       "mean_ep_return": mean_ret,
                       "wall_time": round(wall, 3),
                       "stats": {k: float(v) for k, v in stats.items()}}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                ret_str = f"{mean_ret:.3f}" if mean_ret is not None else "n/a"
                line = (f"round {rnd}/{args.rounds} MAPPO mean_ep_return={ret_str} "
                        f"(n_eps={len(ep_returns)}, wall={wall:.1f}s)")
                print(line)
                lines.append(line)

            # ---- frozen evaluation under the same harness -----------------
            finals = {}
            for name, policy in [("mappo_final", mappo),
                                 ("rule", RulePolicy(**rule_dims)),
                                 ("random", RandomPolicy(**dims, seed=args.seed))]:
                t0 = time.perf_counter()
                rets = evaluate(venv, policy, args.eval_episodes,
                                seed=args.seed + 555,
                                max_pedestrians=args.pedestrians)
                wall = time.perf_counter() - t0
                mean_ret = float(np.mean(rets)) if rets else float("nan")
                std_ret = float(np.std(rets)) if rets else float("nan")
                finals[name] = (mean_ret, std_ret, len(rets))
                rec = {"kind": "eval", "algo": name, "n_episodes": len(rets),
                       "mean_ep_return": mean_ret, "std_ep_return": std_ret,
                       "wall_time": round(wall, 3)}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                line = (f"eval {name:12s} mean_ep_return={mean_ret:.3f} "
                        f"+/- {std_ret:.3f} (n={len(rets)}, wall={wall:.1f}s)")
                print(line)
                lines.append(line)

        # ---- verdict ------------------------------------------------------
        valid = [r for r in curve if r is not None]
        rising = len(valid) >= 2 and valid[-1] > valid[0]
        m_mean = finals["mappo_final"][0]
        beats_rule = m_mean > finals["rule"][0]
        beats_random = m_mean > finals["random"][0]
        lines.append("")
        lines.append(f"MAPPO curve (round -> mean_ep_return): "
                     f"{['%.2f' % r if r is not None else None for r in curve]}")
        verdict = (f"VERDICT: rising={rising} beats_rule={beats_rule} "
                   f"beats_random={beats_random}  "
                   f"(mappo={m_mean:.3f} rule={finals['rule'][0]:.3f} "
                   f"random={finals['random'][0]:.3f})")
        print(verdict)
        lines.append(verdict)
    finally:
        venv.close()
    total = time.perf_counter() - t_start
    tail = f"total wall-clock: {total:.1f}s"
    print(tail)
    lines.append(tail)
    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"metrics: {metrics_path}")
    print(f"summary: {summary_path}")


if __name__ == "__main__":
    main()
