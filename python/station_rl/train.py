"""Unified M5 training runner.

  cd python && python3 -m station_rl.train --algo mappo --instances 2 \
      --steps 2000 --seed 0 --pedestrians 300 --out runs/mappo_s0

Algorithms: mappo | ippo | qmix | rule | single. All expose the same
duck-typed interface (constructed with obs_size / n_agents / n_actions,
.act(obs), .update(batch)), so this runner is algorithm-agnostic: --algo
selects the policy class from ALGOS, everything below the dispatch table is
generic. Learners (mappo/ippo/qmix/single) collect on-policy rollouts via
mappo.collect (per-instance GAE); the non-learning `rule` policy lacks
compute_gae, so it uses a plain rollout that only gathers episode returns.

Per round: collect rollout_steps env steps per VecEnv instance, call
policy.update(batch), log round / n_episodes / mean_ep_return / algo stats /
wall_time to <out>/metrics.jsonl (one JSON object per line), and print a
compact progress line. A checkpoint (state_dicts of every torch.nn.Module on
the policy) is saved every --ckpt-interval rounds. venv.close() is guaranteed
in a finally so no headless Godot process leaks.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from station_rl.vec_env import VecEnv
from station_rl.layout_encoder import layout_meta, load_layout
from station_rl.mappo import MAPPO, collect
from station_rl.ippo import IPPO
from station_rl.qmix import QMIX
from station_rl.rule_policy import RulePolicy
from station_rl.single_ppo import SinglePPO

ALGOS = {
    "mappo": MAPPO,
    "ippo": IPPO,
    "qmix": QMIX,
    "rule": RulePolicy,
    "single": SinglePPO,
}


def build_policy(algo: str, venv: VecEnv, seed: int,
                 local_reward_coef: float = 0.0, density_lo: int | None = None,
                 dynamic_len: int | None = None, static_len: int | None = None):
    """Construct the selected algorithm from the live env's dimensions.
    local_reward_coef/density_lo 仅 MAPPO 用(Stage 2 per-agent 奖励分解)。
    dynamic_len/static_len 仅 MAPPO 用(2026-08-13 per-agent actor 拆分)。"""
    cls = ALGOS[algo]
    kw = dict(obs_size=venv.single_obs_size,
              n_agents=len(venv.possible_agents),
              n_actions=venv.n_actions,
              seed=seed)
    if algo == "mappo":
        kw.update(local_reward_coef=local_reward_coef, density_lo=density_lo,
                  dynamic_len=dynamic_len, static_len=static_len)
    return cls(**kw)


def collect_simple(venv, policy, n_steps, seed=0, max_pedestrians=None):
    """Rollout for non-learning policies (no GAE/values needed).

    Mirrors mappo.collect's episode bookkeeping (per-instance autoreset on
    done, crash guard) but only returns ep_returns plus the raw transitions,
    so `rule` can share the runner's round loop.
    """
    n = venv.n
    agent0 = venv.possible_agents[0]
    n_agents = len(venv.possible_agents)
    opts = {"max_pedestrians": max_pedestrians} if max_pedestrians else None
    obs = venv.reset(seed=seed, max_pedestrians=max_pedestrians)
    ep_returns = []
    ep_ret = np.zeros(n, np.float32)
    reset_count = 0
    for _ in range(n_steps):
        actions = np.zeros((n, n_agents), np.int64)
        for i in range(n):
            a, _, _ = policy.act(obs[i])
            actions[i] = a
        next_obs, rews, dones, infos = venv.step(actions)
        ep_ret += rews
        for i in range(n):
            if not dones[i]:
                continue
            crashed = bool(infos[i].get(agent0, {}).get("crashed", False))
            if not crashed:
                ep_returns.append(float(ep_ret[i]))
            ep_ret[i] = 0.0
            if not crashed:
                reset_count += 1
                o, _ = venv.envs[i].reset(seed=seed + 9973 * reset_count + i,
                                          options=opts)
                next_obs[i] = o[agent0]
        obs = next_obs
    return {"ep_returns": ep_returns}


def save_checkpoint(policy, path: str) -> bool:
    """Save state_dicts of every torch.nn.Module held by the policy."""
    nets = {k: v.state_dict() for k, v in vars(policy).items()
            if isinstance(v, torch.nn.Module)}
    if not nets:
        return False
    torch.save(nets, path)
    return True


def parse_curriculum(s: str) -> list:
    """Parse --curriculum "300:600:1000" into a pedestrian-count stage list."""
    return [int(x) for x in s.split(":") if x.strip()]


class PlateauTracker:
    """Sliding-window plateau detector: True once the last `window` episode
    returns have std/mean < cv_thresh (and |mean| > 1e-9, guarding 0/0)."""

    def __init__(self, window: int, cv_thresh: float):
        self.window, self.cv_thresh = window, cv_thresh
        self.rets: list = []

    def add(self, ret) -> bool:
        self.rets.append(float(ret))
        if len(self.rets) > self.window:
            self.rets.pop(0)
        return self.is_plateau()

    def is_plateau(self) -> bool:
        if len(self.rets) < self.window:
            return False
        v = np.asarray(self.rets, np.float64)
        m = abs(v.mean())
        return m > 1e-9 and float(v.std() / m) < self.cv_thresh


ADVANCE_WINDOW, ADVANCE_CV = 5, 0.05    # stage-advance plateau (spec §2)
CONVERGE_WINDOW, CONVERGE_CV = 10, 0.05  # final-stage convergence (spec §3.1)
MIN_ROUNDS_PER_STAGE = 50  # 最低训练量地板:不到 50 轮不允许平台晋级/判收敛(防 hair-trigger)


def anneal_ent_coef(global_round: int, start: float, end: float,
                    anneal_rounds: int) -> float:
    """线性 entropy 退火:frac=global_round/anneal_rounds 钳 [0,1],从 start 降到
    end,永不低于 end(非零地板防探索塌缩)。anneal_rounds<=0 视为 1(立即到 end)。
    由 train.py 跨课程 stage 连续驱动(全局轮计数不随 stage 重置)。"""
    frac = min(1.0, global_round / max(1, anneal_rounds))
    return max(end, start - (start - end) * frac)


def run_curriculum(venv, policy, stages, rollout_steps, rounds, seed,
                   ckpt_interval, out, fh, algo="",
                   ent_start=None, ent_end=None, ent_anneal_rounds=0,
                   density_lo=None) -> dict:
    """Train `policy` through pedestrian-count `stages` (hot start: weights
    carry across stages). Each stage runs until the advance plateau (5-round
    CV<5%) or the round cap. Converged = the FINAL stage reached the stricter
    10-round plateau. Returns {"stages": [...], "converged": bool}."""
    learns = hasattr(policy, "compute_gae")
    result = {"stages": [], "converged": False}
    global_round = 0  # 跨 stage 连续的全局轮计数(退火不随 stage 重置)
    # TensorBoard 实时面板(2026-08-14):写入 <out>/tb;缺依赖时静默跳过,绝不让训练崩
    tb = None
    if out:
        try:
            from torch.utils.tensorboard import SummaryWriter
            tb = SummaryWriter(log_dir=os.path.join(out, "tb"))
        except Exception:
            tb = None
    for si, peds in enumerate(stages):
        final_stage = si == len(stages) - 1
        tracker = PlateauTracker(CONVERGE_WINDOW if final_stage else ADVANCE_WINDOW,
                                 CONVERGE_CV if final_stage else ADVANCE_CV)
        rounds_run = 0
        for rnd in range(1, rounds + 1):
            t0 = time.perf_counter()
            batch = (collect(venv, policy, rollout_steps, seed=seed + 1000 * rnd,
                             max_pedestrians=peds) if learns else
                     collect_simple(venv, policy, rollout_steps,
                                    seed=seed + 1000 * rnd, max_pedestrians=peds))
            if ent_start is not None and hasattr(policy, "ent_coef"):
                policy.ent_coef = anneal_ent_coef(global_round, ent_start,
                                                  ent_end, ent_anneal_rounds)
            stats = policy.update(batch)
            wall = time.perf_counter() - t0
            rounds_run = rnd
            ep_returns = batch["ep_returns"]
            mean_ret = float(np.mean(ep_returns)) if ep_returns else None
            rec = {"round": rnd, "stage": si, "pedestrians": peds,
                   "algo": algo,
                   "n_episodes": len(ep_returns), "mean_ep_return": mean_ret,
                   "env_steps": rollout_steps * venv.n,
                   "wall_time": round(wall, 3),
                   "stats": {k: float(v) for k, v in stats.items()}}
            if density_lo is not None:  # Stage 2 校准:各牌局部密度块均值
                ng = len(venv.possible_agents)
                rec["mean_local_density"] = float(
                    np.asarray(batch["obs"])[:, density_lo:density_lo + ng].mean())
            if hasattr(policy, "ent_coef"):
                rec["ent_coef"] = float(policy.ent_coef)
            global_round += 1  # 每轮递增(在任何 break 之前)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if tb is not None:  # 实时曲线;x 轴 = 跨 stage 全局轮
                if mean_ret is not None:
                    tb.add_scalar("train/mean_ep_return", mean_ret, global_round)
                for k, v in stats.items():
                    tb.add_scalar(f"train/{k}", float(v), global_round)
                if "ent_coef" in rec:
                    tb.add_scalar("train/ent_coef", rec["ent_coef"], global_round)
                tb.add_scalar("train/wall_time", wall, global_round)
            ret_str = f"{mean_ret:.3f}" if mean_ret is not None else "n/a"
            print(f"stage {si} ({peds}p) round {rnd}/{rounds} eps={len(ep_returns)} "
                  f"mean_ep_return={ret_str} wall={wall:.1f}s", flush=True)
            if ckpt_interval and rnd % ckpt_interval == 0 and out:
                save_checkpoint(policy, os.path.join(out, f"ckpt_stage{si}_round{rnd}.pt"))
            plateau_hit = tracker.add(mean_ret) if mean_ret is not None else False
            if plateau_hit and rnd >= MIN_ROUNDS_PER_STAGE:
                if out:
                    save_checkpoint(policy, os.path.join(out, f"ckpt_stage{si}.pt"))
                print(f"stage {si}: plateau at round {rnd} (mean {mean_ret:.3f})",
                      flush=True)
                break
        result["stages"].append({"pedestrians": peds, "rounds_run": rounds_run})
        if final_stage:
            result["converged"] = tracker.is_plateau() and rounds_run >= MIN_ROUNDS_PER_STAGE
    if tb is not None:
        tb.close()
    return result


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Unified M5 training runner")
    p.add_argument("--algo", choices=sorted(ALGOS), default="mappo")
    p.add_argument("--instances", type=int, default=2)
    p.add_argument("--steps", type=int, default=2000,
                   help="approx. total env steps per instance")
    p.add_argument("--rounds", type=int, default=5,
                   help="collect/update rounds; rollout steps/round = steps//rounds")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pedestrians", type=int, default=300)
    p.add_argument("--out", default="runs/m5_train")
    p.add_argument("--base-port", type=int, default=11008)
    p.add_argument("--ckpt-interval", type=int, default=2,
                   help="save a checkpoint every N rounds (0 = only final)")
    p.add_argument("--curriculum", default="",
                   help='e.g. "300:600:1000"; empty = single stage at --pedestrians')
    p.add_argument("--layout", default="", help="layout JSON path; empty = env default")
    p.add_argument("--time-scale", type=float, default=1.0,
                   help="引擎级时间膨胀 K(决策节奏钉 2 sim-s、预算 ×K;VecEnv 透传)")
    p.add_argument("--local-reward-coef", type=float, default=0.0,
                   help="Stage 2 per-agent 奖励分解系数 λ;>0 开启,0=共享信用(默认)")
    p.add_argument("--ent-coef-start", type=float, default=0.01,
                   help="entropy 退火起点(=现行恒定值 0.01);传给 run_curriculum")
    p.add_argument("--ent-coef-end", type=float, default=0.001,
                   help="entropy 退火地板(非零,防探索塌缩)")
    p.add_argument("--ent-anneal-rounds", type=int, default=0,
                   help="退火全程轮数;0=自动 rounds*len(stages)")
    return p


def main() -> None:
    args = build_parser().parse_args()

    os.makedirs(args.out, exist_ok=True)
    metrics_path = os.path.join(args.out, "metrics.jsonl")

    rollout_steps = max(1, args.steps // args.rounds)
    # obs 几何(2026-08-13):density_lo = per-sign 局部密度块偏移(Stage 2 per-agent
    # 奖励用,仅 local_reward_coef>0);dynamic_len/static_len = per-agent actor 拆分。
    density_lo, dynamic_len, static_len = None, None, None
    if args.layout:
        meta = layout_meta(load_layout(args.layout))
        dynamic_len = meta["dynamic_len"]
        static_len = meta["static_len"]
        if args.local_reward_coef > 0.0:
            density_lo = meta["density_lo"]
    venv = VecEnv(n_instances=args.instances, base_port=args.base_port,
                  layout_path=args.layout or None, time_scale=args.time_scale)
    try:
        policy = build_policy(args.algo, venv, args.seed,
                              local_reward_coef=args.local_reward_coef,
                              density_lo=density_lo,
                              dynamic_len=dynamic_len, static_len=static_len)
        print(f"train: algo={args.algo} instances={args.instances} "
              f"rounds={args.rounds} rollout_steps={rollout_steps} "
              f"pedestrians={args.pedestrians} obs_size={venv.single_obs_size} "
              f"n_agents={len(venv.possible_agents)} n_actions={venv.n_actions} "
              f"local_reward_coef={args.local_reward_coef} density_lo={density_lo} "
              f"dynamic_len={dynamic_len} static_len={static_len}")
        stages = (parse_curriculum(args.curriculum) if args.curriculum
                  else [args.pedestrians])
        ent_anneal_rounds = args.ent_anneal_rounds or (args.rounds * len(stages))
        with open(metrics_path, "a", encoding="utf-8") as fh:
            out = run_curriculum(venv, policy, stages, rollout_steps,
                                 args.rounds, args.seed, args.ckpt_interval,
                                 args.out, fh, algo=args.algo,
                                 ent_start=args.ent_coef_start,
                                 ent_end=args.ent_coef_end,
                                 ent_anneal_rounds=ent_anneal_rounds,
                                 density_lo=density_lo)
        if save_checkpoint(policy, os.path.join(args.out, "ckpt_final.pt")):
            print(f"checkpoint: {os.path.join(args.out, 'ckpt_final.pt')}")
        print(f"converged: {out['converged']}")
        print(f"metrics: {metrics_path}")
    finally:
        venv.close()


if __name__ == "__main__":
    main()
