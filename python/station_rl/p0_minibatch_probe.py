"""P0 diagnostic (plan 2026-08-15 §2): is the collapsed world model a
TRAINING-DOSE problem or an ARCHITECTURE problem?

Reuses the EXISTING m5c smoke dataset (756 valid transitions) — collects no new
data. Trains two world models from the same seed/init on the same data:
    arm "fullbatch": legacy path, `epochs` full-batch steps (the 30-step run
                     that collapsed)
    arm "minibatch": `steps` shuffled-minibatch updates
and reports stage0 metrics (reward_mse / latent_dim_var_min /
action_sensitivity) before and after each.

Read the fork like this:
  action_sensitivity recovers (>= ~1e-2)  -> dose problem, go collect data (P2)
  stays ~0 while train loss overfits low  -> architecture problem, P1 full
                                             version (inverse-dynamics head +
                                             VICReg variance term) is required

Run:  cd python && python3 -m station_rl.p0_minibatch_probe
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from station_rl.train_wm import LAMBDAS, load_wm_batch, train_world_model
from station_rl.validate_wm import stage0_metrics
from station_rl.world_model import WorldModel

DEFAULT_NPZ = "runs/m5c_gnn_smoke/data_seed0_c2a36002.npz"


def _fresh_wm(n_actions, seed):
    torch.manual_seed(seed)
    return WorldModel(n_actions=n_actions)


def _fmt(m):
    return (f"reward_mse={m['reward_mse']:.4g}  "
            f"latent_var_min={m['latent_dim_var_min']:.3g}  "
            f"act_sens={m['action_sensitivity']:.3g}  "
            f"act_sens_k={m['action_sensitivity_k']:.3g}")


def main() -> None:
    p = argparse.ArgumentParser(description="P0: full-batch vs minibatch probe")
    p.add_argument("--npz", default=DEFAULT_NPZ)
    p.add_argument("--k", type=int, default=10, help="unroll steps")
    p.add_argument("--epochs", type=int, default=30, help="full-batch arm")
    p.add_argument("--steps", type=int, default=20000, help="minibatch arm")
    p.add_argument("--batch-rows", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--n-actions", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/p0_minibatch_probe")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    data = load_wm_batch(args.npz, args.k)
    n_ep, T = data["actions"].shape
    print(f"[data] {args.npz}")
    print(f"[data] episodes={n_ep} usable_steps/ep={T} "
          f"valid_transitions={n_ep * T} reward_scale={data['reward_scale']:.3g}")
    print(f"[cfg ] k={args.k} lr={args.lr} lambdas={LAMBDAS}")

    results = {"data": {"npz": args.npz, "episodes": int(n_ep),
                        "steps_per_ep": int(T),
                        "valid_transitions": int(n_ep * T)},
               "cfg": vars(args), "arms": {}}

    for arm, kw in (("fullbatch", dict(steps=None)),
                    ("minibatch", dict(steps=args.steps,
                                       batch_rows=args.batch_rows))):
        wm = _fresh_wm(args.n_actions, args.seed)
        pre = stage0_metrics(wm, data)
        n_updates = args.epochs if kw["steps"] is None else args.steps
        print(f"\n=== arm {arm}: {n_updates} gradient updates ===")
        print(f"  pre : {_fmt(pre)}")
        hist = train_world_model(wm, data, args.epochs, args.k, LAMBDAS,
                                 args.lr, seed=args.seed, **kw)
        post = stage0_metrics(wm, data)
        print(f"  loss: {hist['loss'][0]:.4g} -> {hist['loss'][-1]:.4g}   "
              f"(l_c {hist['l_c'][0]:.3g}->{hist['l_c'][-1]:.3g}, "
              f"l_r {hist['l_r'][0]:.3g}->{hist['l_r'][-1]:.3g}, "
              f"l_inv {hist['l_inv'][0]:.3g}->{hist['l_inv'][-1]:.3g}, "
              f"l_var {hist['l_var'][0]:.3g}->{hist['l_var'][-1]:.3g})")

        print(f"  post: {_fmt(post)}")
        sens_ratio = post["action_sensitivity"] / max(pre["action_sensitivity"], 1e-12)
        print(f"  --> act_sens post/pre = {sens_ratio:.3g}  "
              f"({'恢复' if sens_ratio > 1 else '仍在塌陷'})")
        results["arms"][arm] = {
            "n_updates": int(n_updates), "pre": pre, "post": post,
            "loss_first": hist["loss"][0], "loss_last": hist["loss"][-1],
            "l_c_first": hist["l_c"][0], "l_c_last": hist["l_c"][-1],
            "l_r_first": hist["l_r"][0], "l_r_last": hist["l_r"][-1],
            "l_inv_last": hist["l_inv"][-1], "l_var_last": hist["l_var"][-1],
            "act_sens_ratio": float(sens_ratio)}
        torch.save({"wm": wm.state_dict()},
                   os.path.join(args.out, f"wm_{arm}.pt"))

    fb, mb = results["arms"]["fullbatch"], results["arms"]["minibatch"]
    verdict = ("DOSE: minibatch 恢复了动作敏感性 -> 进 P2 采数据"
               if mb["post"]["action_sensitivity"] >= 1e-2
               else "ARCH: 即使 minibatch 也不敏感 -> P1 必做完整版"
                    "(逆动力学头 + VICReg 方差项)")
    print(f"\n=== 判决 ===\n{verdict}")
    print(f"  fullbatch act_sens post = {fb['post']['action_sensitivity']:.3g}")
    print(f"  minibatch act_sens post = {mb['post']['action_sensitivity']:.3g}")
    results["verdict"] = verdict
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print(f"\n[out] {os.path.join(args.out, 'results.json')}")


if __name__ == "__main__":
    main()
