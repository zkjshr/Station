"""MAPPO 封闭布局调度训练(ch4 对照:WM 搜索 vs model-free RL,2026-09-27)。

场景与 WM 搜索同一封闭布局(如 layout_v28_closed),同一动作语义(每牌出口
选择)。训练 = MAPPO(共享奖励,env 内置 shaping)+ mappo.collect;预算式
(--rounds x --rollout),到量即停,checkpoint 存 {"actor","critic"}(与
policy_zoo.load_mappo 兼容,可直接作为 `mappo@<ckpt>` 采集臂做微观评估)。

诚实口径:训练奖励是 env 内置 shaping(与疏散人数秩相关仅 0.424,已知),
最终裁决以微观仿真的疏散人数为准(与全场同评估协议)。

用法(主仓 python/ 下):
  python3 -m station_rl.train_mappo_closed \
      --layout runs/ch4_closed/layouts/layout_v28_closed.json \
      --rollout 2048 --rounds 300 --instances 2 --base-port 13000 \
      --out runs/ch4_mappo/mappo_v28c.pt [--smoke]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from station_rl.mappo import MAPPO
from station_rl.mappo import collect as mappo_collect
from station_rl.vec_env import VecEnv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", required=True)
    ap.add_argument("--rollout", type=int, default=2048,
                    help="每轮 env 步数(每实例)")
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--instances", type=int, default=2)
    ap.add_argument("--base-port", type=int, default=13000)
    ap.add_argument("--pedestrians", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.rollout, a.rounds = 32, 3
    t0 = time.time()

    venv = VecEnv(n_instances=a.instances, base_port=a.base_port,
                  layout_path=a.layout)
    try:
        policy = MAPPO(obs_size=venv.single_obs_size,
                       n_agents=len(venv.possible_agents),
                       n_actions=venv.n_actions, seed=a.seed)
        curve = []
        for rnd in range(1, a.rounds + 1):
            tc = time.time()
            batch = mappo_collect(venv, policy, a.rollout,
                                  seed=a.seed + 1000 * rnd,
                                  max_pedestrians=a.pedestrians)
            info = policy.update(batch)
            rew = np.asarray(batch["rewards"], np.float64)
            ep_ret = float(rew.sum() / max(int(batch.get("dones", np.zeros(1)).sum()), 1))
            curve.append({"round": rnd, "wall_s": round(time.time() - tc, 1),
                          "ep_ret_mean": ep_ret})
            print(f"[rnd {rnd}/{a.rounds}] ep_ret={ep_ret:.2f} "
                  f"({time.time() - tc:.0f}s)", flush=True)
            if rnd % 20 == 0 or rnd == a.rounds or (a.smoke and rnd == 3):
                os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
                torch.save({"actor": policy.actor.state_dict(),
                            "critic": policy.critic.state_dict()}, a.out)
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out.replace(".pt", "_curve.json"), "w") as f:
            json.dump({"curve": curve, "config": vars(a)}, f, indent=1)
        print(f"[done] ckpt -> {a.out} ({time.time() - t0:.0f}s)", flush=True)
    finally:
        venv.close()


if __name__ == "__main__":
    main()
