"""Headed (windowed) visual demo: watch MAPPO / rule guide the crowd.

Identical launch + RPC pattern to env.py, but WITHOUT `--headless` so the
Godot window opens and you can watch the pedestrians and the four signs.

    python -m station_rl.visual_demo --policy mappo
    python -m station_rl.visual_demo --policy rule
    python -m station_rl.visual_demo --policy mappo --speed 2 --pedestrians 600

Pacing: each RPC `step` advances DECISION_PERIOD (2.0s) of sim. We sleep
between steps so sim-time unfolds at ~real-time * (1/speed) — speed 1 = watch
in real time, speed 4 = 4x fast-forward. Set --speed 0 for no sleep (flat out).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from station_rl.client import GodotRPCClient
from station_rl.env import GODOT_BIN, PROJECT_ROOT, STATION_SCENE
from station_rl.mappo import load_mappo
from station_rl.rule_policy import RulePolicy

DEFAULT_CKPT = os.path.join(
    PROJECT_ROOT, "python", "runs", "budget_train", "ckpt_stage2_round400.pt")
EXIT_LABEL = ["E0", "E1", "E2", "E3"]


def launch_headed(port: int, fixed_fps: int) -> subprocess.Popen:
    cmd = [GODOT_BIN, "--fixed-fps", str(fixed_fps),
           "--path", PROJECT_ROOT, STATION_SCENE, "--", "--rpc-port", str(port)]
    return subprocess.Popen(cmd)  # headed: window shows sim + signs


def connect(port: int, timeout: float = 60.0) -> GodotRPCClient:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            return GodotRPCClient(port=port)
        except OSError as e:
            last = e
            time.sleep(0.5)
    raise ConnectionError(f"could not connect to headed Godot on {port}: {last}")


# RulePolicy 的队列槽位起点。由 Godot 的 describe()["obs_offsets"] 填入 ——
# 靠 obs_size 反推会读错槽位(2026-08-15 实测,见 rule_policy.py)。
_QUEUE_LO = None


def build_policy(args, dims):
    if args.policy == "mappo":
        ckpt = args.ckpt or DEFAULT_CKPT
        print(f"[policy] MAPPO  <- {os.path.relpath(ckpt, PROJECT_ROOT)}")
        return load_mappo(ckpt, seed=args.seed, **dims)
    mode = "nearest" if args.policy == "nearest" else "shortest_queue"
    print(f"[policy] rule/{mode}")
    return RulePolicy(**dims, mode=mode, queue_lo=_QUEUE_LO)


def main() -> None:
    p = argparse.ArgumentParser(description="headed visual demo of sign guidance")
    p.add_argument("--policy", choices=["mappo", "rule", "nearest"], default="mappo")
    p.add_argument("--ckpt", default=None, help="mappo checkpoint path")
    p.add_argument("--pedestrians", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--port", type=int, default=11099)
    p.add_argument("--speed", type=float, default=1.0,
                   help="0=flat out, 1=real-time, 4=4x fast-forward")
    p.add_argument("--episodes", type=int, default=1)
    args = p.parse_args()

    proc = launch_headed(args.port, fixed_fps=60)
    client = connect(args.port)
    try:
        info = client.call("describe")
        agents = list(info["agents"])
        exit_ids = list(info["exit_ids"])
        decision_period = float(info["decision_period"])
        global _QUEUE_LO
        _QUEUE_LO = (info.get("obs_offsets") or {}).get("exit_queue_lo")
        dims = dict(obs_size=int(info["obs_size"]), n_agents=len(agents),
                    n_actions=len(exit_ids))
        policy = build_policy(args, dims)
        print(f"[env] agents={agents} exits={exit_ids} "
              f"decision_period={decision_period}s pedestrians={args.pedestrians}")
        print("[env] Godot window should be open — watch the signs (sign_i -> EXIT)")

        step_dt = decision_period / args.speed if args.speed > 0 else 0.0
        for ep in range(args.episodes):
            res = client.call("reset", {"seed": args.seed + ep,
                                        "max_pedestrians": args.pedestrians})
            obs = res["obs"]
            done, steps = False, 0
            print(f"\n=== episode {ep} (seed={args.seed + ep}) ===")
            while not done:
                a, _, _ = policy.act(obs)
                actions = {ag: int(v) for ag, v in zip(agents, a)}
                t0 = time.time()
                res = client.call("step", {"actions": actions})
                obs, done = res["obs"], bool(res["done"])
                steps += 1
                point = "  ".join(f"{ag}->{EXIT_LABEL[int(v)]}"
                                  for ag, v in zip(agents, a))
                print(f"t={res.get('sim_time', 0):6.1f}s  evacuated={res.get('evacuated', 0):4d}"
                      f"/{args.pedestrians}  | {point}")
                if step_dt > 0:
                    time.sleep(max(0.0, step_dt - (time.time() - t0)))
            print(f"--- episode {ep} done in {steps} decision steps, "
                  f"evacuated={res.get('evacuated', 0)}/{args.pedestrians} ---")
    finally:
        client.close()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
