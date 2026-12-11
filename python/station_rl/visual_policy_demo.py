"""Headed visual demo (spec 2026-08-10 §4): watch sn / sq / oracle / dispatch /
mappo guide the crowd on the hotspot-wide layout. In-window HUD shows the
current policy + live metrics; its buttons switch arm (same-seed reset + swap).

    python -m station_rl.visual_policy_demo
    python -m station_rl.visual_policy_demo --policy oracle --seed 2 --speed 4
    python -m station_rl.visual_policy_demo --policy mappo --ckpt runs/mappo_signlocal_obs204/ckpt_final.pt

Pacing reuses visual_demo semantics: --speed 1 = real time, 4 = 4x, 0 = flat
out. Loop is infinite (same-seed re-episode on done) — Ctrl+C to quit.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from station_rl.env import GODOT_BIN, PROJECT_ROOT, STATION_SCENE
from station_rl.hotspot_policies import (
    OracleDetourPolicy, StaticNearestPolicy, hotspot_center)
from station_rl.layout_encoder import layout_meta, load_layout
from station_rl.mappo import load_mappo
from station_rl.rule_policy import RulePolicy
from station_rl.sign_bare_test import CentralDispatchPolicy
from station_rl.visual_demo import connect  # reuse retry-connect, don't rewrite

WIDE_LAYOUT = os.path.join(
    PROJECT_ROOT, "stages", "station", "station_layout_hotspot_wide.json")
DEFAULT_CKPT = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "runs", "mappo_signlocal_obs204",
    "ckpt_final.pt"))
ARM_NAMES = {"sn": "sn 静态最近", "sq": "sq 最短队列",
             "oracle": "oracle 全知绕行", "dispatch": "dispatch 中央调度",
             "mappo": "mappo 学习策略"}


class _Greedy:  # 采样式 MAPPO 包成确定性评估策略(argmax)
    def __init__(self, pol):
        self.pol = pol

    def act(self, obs):
        return self.pol.act(obs, deterministic=True)


def launch_headed(port, fixed_fps, layout, time_scale):
    cmd = [GODOT_BIN, "--fixed-fps", str(fixed_fps),
           "--path", PROJECT_ROOT, STATION_SCENE, "--", "--rpc-port", str(port),
           "--layout-path", layout]
    if time_scale != 1.0:
        cmd += ["--time-scale", str(time_scale)]
    return subprocess.Popen(cmd)  # headed: window shows sim + HUD


# RulePolicy 的队列槽位起点。由 Godot 的 describe()["obs_offsets"] 填入 ——
# 靠 obs_size 反推会读错槽位(2026-08-15 实测,见 rule_policy.py)。
_QUEUE_LO = None


def build_arm(name, layout, dims, ckpt="", sample=False):
    if name == "sn":
        return StaticNearestPolicy(layout, dims["n_agents"], dims["n_actions"])
    if name == "oracle":
        return OracleDetourPolicy(layout, dims["n_agents"], dims["n_actions"])
    if name == "dispatch":
        return CentralDispatchPolicy(dims["n_agents"])  # Godot 侧调度,零动作
    if name == "mappo":
        if not ckpt:
            raise SystemExit("mappo 臂需要 --ckpt <训练好的 checkpoint>")
        meta = layout_meta(load_layout(layout))
        pol = load_mappo(ckpt, dims["obs_size"], dims["n_agents"],
                         dims["n_actions"],
                         dynamic_len=meta["dynamic_len"],
                         static_len=meta["static_len"])
        return pol if sample else _Greedy(pol)  # --sample 看探索行为
    return RulePolicy(**dims, queue_lo=_QUEUE_LO)  # sq = shortest_queue


def main():
    p = argparse.ArgumentParser(description="headed multi-arm visual demo")
    p.add_argument("--policy", choices=list(ARM_NAMES), default="sq")
    p.add_argument("--layout", default=WIDE_LAYOUT)
    p.add_argument("--pedestrians", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--port", type=int, default=11099)
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--time-scale", type=float, default=2.0)
    p.add_argument("--ckpt", default=DEFAULT_CKPT,
                   help="mappo 臂的 checkpoint 路径(默认新 obs204 重训 ckpt)")
    p.add_argument("--sample", action="store_true",
                   help="mappo 臂用采样而非 argmax(看探索行为)")
    args = p.parse_args()

    region = tuple(load_layout(args.layout)["hotspot_region"])
    center = hotspot_center(args.seed, region)
    proc = launch_headed(args.port, 60, args.layout, args.time_scale)
    client = connect(args.port)
    try:
        info = client.call("describe")
        agents = list(info["agents"])
        global _QUEUE_LO
        _QUEUE_LO = (info.get("obs_offsets") or {}).get("exit_queue_lo")
        dims = dict(obs_size=int(info["obs_size"]), n_agents=len(agents),
                    n_actions=len(info["exit_ids"]))
        current = args.policy
        policy = build_arm(current, args.layout, dims, args.ckpt, args.sample)
        decision_period = float(info["decision_period"])
        step_dt = decision_period / args.speed if args.speed > 0 else 0.0
        center2 = [round(center[0], 2), round(center[1], 2)]

        def sync():
            return client.call("ui_sync", {"policy": ARM_NAMES[current],
                                           "seed": args.seed, "center": center2})

        def reset_episode():
            if current == "oracle":
                policy.set_hotspot(center)
            opts = {"seed": args.seed, "max_pedestrians": args.pedestrians}
            if current == "dispatch":
                opts["central_dispatch"] = True
            res = client.call("reset", opts)
            sync()
            return res["obs"]

        obs = reset_episode()
        done = False
        print(f"[demo] policy={current} seed={args.seed} "
              f"center=({center[0]:.1f},{center[1]:.1f}) peds={args.pedestrians}")
        while True:  # same-seed re-episode forever; Ctrl+C to quit
            if done:
                obs = reset_episode()
                done = False
                print(f"[episode] reset seed={args.seed} policy={current}")
            a, _, _ = policy.act(obs)
            actions = {ag: int(v) for ag, v in zip(agents, a)}
            t0 = time.time()
            res = client.call("step", {"actions": actions})
            obs, done = res["obs"], bool(res["done"])
            wanted = sync().get("requested", "")
            if wanted in ARM_NAMES and wanted != current:
                current = wanted
                policy = build_arm(current, args.layout, dims, args.ckpt,
                                   args.sample)
                obs = reset_episode()
                done = False
                print(f"[switch] -> {current} (same seed={args.seed})")
            if step_dt > 0:
                time.sleep(max(0.0, step_dt - (time.time() - t0)))
    finally:
        client.close()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
