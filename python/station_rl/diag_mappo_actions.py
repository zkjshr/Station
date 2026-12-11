"""Diag: mappo(贪心)在 hotspot_wide 上的牌动作模式 —— 验证用户观察:
"部分牌在东/南来回指带人兜圈,北/西一直是 0"。

记录每一决策步 8 块牌的动作(出口 idx),输出:
- 每出口被点总次数(north/west 是否真为 0)
- 每块牌的翻转次数 + 翻转时间线(是否振荡)
- 每出口最终疏散人数(疏散集中在哪)
- 与"宽度排序"对照:east(1.5)/south(2.0)=宽,north(0.8)/west(1.0)=窄

Run: cd python && python3 -m station_rl.diag_mappo_actions \
  --ckpt runs/mappo_obs204_spawnseek/ckpt_final.pt --seed 0
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from station_rl.layout_encoder import layout_meta, load_layout
from station_rl.mappo import load_mappo
from station_rl.vec_env import VecEnv

EXIT_NAMES = ["exit_east", "exit_north", "exit_south", "exit_west"]  # 字母序
MAX_PEDESTRIANS = 650
BASE_PORT = 11070


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layout", default=os.path.abspath(os.path.join(
        os.path.dirname(__file__), "..", "..", "stages", "station",
        "station_layout_hotspot_wide.json")))
    p.add_argument("--ckpt", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--time-scale", type=float, default=2.0)
    args = p.parse_args()

    meta = layout_meta(load_layout(args.layout))
    venv = VecEnv(n_instances=1, base_port=BASE_PORT,
                  layout_path=args.layout, time_scale=args.time_scale)
    try:
        n_agents = len(venv.possible_agents)
        policy = load_mappo(args.ckpt, venv.single_obs_size, n_agents,
                            venv.n_actions, dynamic_len=meta["dynamic_len"],
                            static_len=meta["static_len"])
        sign_ids = list(venv.possible_agents)  # 排序后牌名 sign_1..sign_8
        obs, _ = venv.envs[0].reset(seed=args.seed,
                                    options={"max_pedestrians": MAX_PEDESTRIANS})
        o = obs[venv.possible_agents[0]]

        action_hist = []          # 每步的 8 牌动作(出口 idx)
        flips = Counter()         # 每块牌翻转次数
        prev = None
        done = False
        last_info = {}
        steps = 0
        while not done:
            a, _, _ = policy.act(o, deterministic=True)
            a = np.asarray(a).astype(int)
            action_hist.append(a.copy())
            if prev is not None:
                for i in range(n_agents):
                    if a[i] != prev[i]:
                        flips[sign_ids[i]] += 1
            prev = a
            joint = np.zeros((venv.n, n_agents), np.int64); joint[0] = a
            nobs, rews, dones, infos = venv.step(joint)
            steps += 1
            if dones[0]:
                last_info = infos[0].get(venv.possible_agents[0], {})
            else:
                o = nobs[0]
            done = bool(dones[0])

        H = np.asarray(action_hist)  # (steps, n_agents)
        print("=== mappo 动作诊断 (seed=%d, %d 决策步) ===" % (args.seed, steps))
        tot = Counter()
        for i, sid in enumerate(sign_ids):
            c = Counter(H[:, i].tolist())
            tot.update(c)
            dist = {EXIT_NAMES[k].replace("exit_", ""): c.get(k, 0) for k in range(4)}
            print(f"  {sid}: flips={flips[sid]:3d}  dist={dist}")
        print("  --- 全部牌合计每出口被点次数 ---")
        print("  " + str({EXIT_NAMES[k].replace("exit_", ""): tot.get(k, 0)
                                 for k in range(4)}))
        # 翻转时间线:前 40 步每步有多少牌变了指向
        flip_per_step = [int((H[t] != H[t-1]).sum()) for t in range(1, len(H))]
        print("  前 40 步每步翻转牌数:", flip_per_step[:40])
        print("  总翻转次数:", int(sum(flips.values())),
              " 平均每块牌:", round(float(np.mean(list(flips.values()))), 1))
        epe = last_info.get("evacuated_per_exit", {})
        print("  --- 最终疏散 ---")
        print("  evacuated_per_exit:", epe,
              " total=", last_info.get("evacuated"),
              " sim_time=", round(last_info.get("sim_time", 0.0), 1))
    finally:
        venv.close()


if __name__ == "__main__":
    main()
