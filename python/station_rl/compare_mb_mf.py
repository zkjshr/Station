# python/station_rl/compare_mb_mf.py
"""Headline ablation: model-based vs model-free sample efficiency, SAME env /
network / reward (spec §3, §9). Sweeps seeds, reports the real-env-step count
each needs to reach a target evacuation efficiency, mean±std, plus wall-clock.
model-free arm reuses station_rl's MAPPO path (mappo.collect + MAPPO.update)
unchanged; model-based arm uses train_wm stage A/B. Frozen evaluation for BOTH
arms goes through run_proof.evaluate, so the eval protocol is identical.
Results -> <out>/compare.jsonl."""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from station_rl.imagine import imagine_collect
from station_rl.layout_gen import split_heldout
from station_rl.mappo import MAPPO
from station_rl.mappo import collect as mappo_collect
from station_rl.run_proof import evaluate
from station_rl.train_wm import (DEFAULT_BASE_LAYOUT, LAMBDAS, ZedPolicy,
                                 _subset_init, ensure_layouts, load_wm_batch,
                                 train_world_model)
from station_rl.validate_wm import stage3_sample_efficiency
from station_rl.world_model import WorldModel


def run_modelfree(args, seed, layout_path):
    """Plain MAPPO on the real env (train.py's path, unchanged)."""
    from station_rl.vec_env import VecEnv  # deferred: launches Godot
    t0 = time.perf_counter()
    venv = VecEnv(n_instances=args.instances, base_port=args.base_port,
                  layout_path=layout_path)
    try:
        policy = MAPPO(obs_size=venv.single_obs_size,
                       n_agents=len(venv.possible_agents),
                       n_actions=venv.n_actions, seed=seed)
        rollout = max(1, args.steps // args.rounds)
        steps, reached, curve = 0, None, []
        for rnd in range(args.rounds):
            batch = mappo_collect(venv, policy, rollout, seed=seed + 1000 * rnd,
                                  max_pedestrians=args.pedestrians)
            policy.update(batch)
            steps += rollout * venv.n
            m = _eval_return(venv, policy, args, seed)
            curve.append({"round": rnd + 1, "real_env_steps": steps,
                          "eval_return": m})
            print(f"  [mf] seed={seed} round={rnd + 1} steps={steps} ret={m:.3f}")
            if args.target_return is not None and m >= args.target_return:
                reached = steps
                break
        return {"arm": "modelfree", "seed": seed,
                "real_env_steps": reached if reached is not None else steps,
                "reached_target": reached is not None,
                "final_return": curve[-1]["eval_return"], "curve": curve,
                "wall_time": round(time.perf_counter() - t0, 3)}
    finally:
        venv.close()


def run_modelbased(args, seed, paths, train_paths):
    """Stage A (offline wm on collected data) + stage B (imagination). The ONLY
    real env steps charged to this arm are the dataset collection steps;
    imagination and wm training are free. Frozen evals on the real env use the
    same run_proof.evaluate protocol as the model-free arm (eval steps are
    excluded from both arms' counts)."""
    from station_rl.collect_data import (collect, collect_config,
                                         data_cache_path)
    from station_rl.layout_encoder import load_layout, layout_meta
    from station_rl.vec_env import VecEnv  # deferred: launches Godot
    t0 = time.perf_counter()
    cfg = collect_config(paths, args.episodes_per, seed, args.pedestrians,
                         ("random",), action_repeat=args.action_repeat)
    npz_path = data_cache_path(args.out, "data_seed", cfg)
    if not os.path.exists(npz_path):
        collect(npz_path, paths, args.episodes_per, seed,
                max_pedestrians=args.pedestrians, base_port=args.base_port,
                action_repeat=args.action_repeat)
    meta = json.load(open(npz_path.replace(".npz", "") + ".meta.json"))
    abs_train = {os.path.abspath(p) for p in train_paths}
    train_idx = {i for i, p in enumerate(meta["layouts"])
                 if os.path.abspath(p) in abs_train}
    d = np.load(npz_path)
    real_steps = int(sum(int(d["length"][i]) for i in range(len(d["length"]))
                         if int(d["layout_idx"][i]) in train_idx)) * args.action_repeat

    data = load_wm_batch(npz_path, k=args.k, layout_filter=train_idx)
    torch.manual_seed(seed)
    wm = WorldModel(n_actions=meta["metas"][0]["n_exits"])
    train_world_model(wm, data, args.epochs, args.k, LAMBDAS, args.lr)

    n_agents = max(1, meta["metas"][0]["n_signs"])
    lay = train_paths[0]
    policy = MAPPO(obs_size=wm.z_dim, n_agents=n_agents,
                   n_actions=wm.n_actions, seed=seed)  # separate z-dim instance
    zed = ZedPolicy(wm, layout_meta(load_layout(lay)), load_layout(lay),
                    int(d["obs_size"]), policy)
    rng = np.random.default_rng(seed)
    reached, curve = None, []
    venv = VecEnv(n_instances=1, base_port=args.base_port, layout_path=lay)
    try:
        for rnd in range(args.rounds):
            init, c = _subset_init(
                wm, data, rng.integers(0, data["scalars"].shape[0],
                                       size=args.batch_rows))
            batch = imagine_collect(wm, policy, init, c, args.horizon)
            policy.update({k: v.reshape(-1, *v.shape[2:])
                           for k, v in batch.items()})
            m = _eval_return(venv, zed, args, seed)
            curve.append({"round": rnd + 1, "real_env_steps": real_steps,
                          "eval_return": m})
            print(f"  [mb] seed={seed} round={rnd + 1} "
                  f"real_steps={real_steps} ret={m:.3f}")
            if args.target_return is not None and m >= args.target_return:
                reached = real_steps
                break
    finally:
        venv.close()
    return {"arm": "modelbased", "seed": seed,
            "real_env_steps": reached if reached is not None else real_steps,
            "reached_target": reached is not None,
            "final_return": curve[-1]["eval_return"], "curve": curve,
            "wall_time": round(time.perf_counter() - t0, 3)}


def _eval_return(venv, policy, args, seed):
    rets = evaluate(venv, policy, args.eval_episodes, seed=seed + 555,
                    max_pedestrians=args.pedestrians)
    return float(np.mean(rets)) if rets else float("nan")


def run_compare(args):
    os.makedirs(args.out, exist_ok=True)
    paths = ensure_layouts(args.layouts,
                           getattr(args, "base_layout", DEFAULT_BASE_LAYOUT),
                           args.n_layouts)
    train_paths, _ = split_heldout(paths, args.heldout)
    lay = train_paths[0]
    out_path = os.path.join(args.out, "compare.jsonl")
    mb, mf = [], []
    with open(out_path, "a") as fh:
        for seed in range(args.seeds):
            for rec in (run_modelfree(args, seed, lay),
                        run_modelbased(args, seed, paths, train_paths)):
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                (mb if rec["arm"] == "modelbased" else mf).append(
                    rec["real_env_steps"])
    summary = stage3_sample_efficiency(mb, mf)
    summary["target_return"] = args.target_return
    summary["note"] = ("steps are censored at the round cap for arms that "
                       "never reached the target (reached_target=false)")
    with open(os.path.join(args.out, "compare_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"compare: {out_path}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="M5b headline: MB vs MF sample efficiency")
    p.add_argument("--pedestrians", type=int, default=1000)
    p.add_argument("--action-repeat", type=int, default=1,
                   help="宏决策步:每 N 个 env 步一次决策(窗口修复,B1)")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--out", default="runs/m5b_compare")
    p.add_argument("--layouts", default="runs/m5b_layouts")
    p.add_argument("--base-layout", default=DEFAULT_BASE_LAYOUT)
    p.add_argument("--n-layouts", type=int, default=3)
    p.add_argument("--heldout", type=int, default=1)
    p.add_argument("--instances", type=int, default=1)
    p.add_argument("--steps", type=int, default=2000,
                   help="model-free arm: total env steps per instance")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--episodes-per", type=int, default=4)
    p.add_argument("--eval-episodes", type=int, default=2)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--batch-rows", type=int, default=16)
    p.add_argument("--base-port", type=int, default=11008)
    p.add_argument("--target-return", type=float, default=None,
                   help="eval return both arms race to; omit to just record curves")
    run_compare(p.parse_args())


if __name__ == "__main__":
    main()
