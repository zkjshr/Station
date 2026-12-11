"""Random-policy rollout proving the full M3 pipeline (reset/step/observe/reward)
plus a numpy->torch conversion check (de-risks M5 tensor integration).
Run:  cd python && python3 -m station_rl.rollout_random
"""
import numpy as np

from station_rl.env import StationParallelEnv


def run(episodes: int = 3, seed: int = 0, max_pedestrians: int = 200) -> None:
    env = StationParallelEnv()
    try:
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep, options={"max_pedestrians": max_pedestrians})
            total_reward = 0.0
            steps = 0
            while env.agents:
                actions = {a: env.action_space(a).sample() for a in env.agents}
                obs, rewards, terms, truncs, _ = env.step(actions)
                total_reward += list(rewards.values())[0]
                steps += 1
            print(f"episode {ep}: steps={steps} total_reward={total_reward:.2f}")
        _torch_check(obs[env.possible_agents[0]])
    finally:
        env.close()


def _torch_check(vec: np.ndarray) -> None:
    try:
        import torch
        t = torch.from_numpy(np.asarray(vec, dtype=np.float32))
        print(f"numpy->torch check: shape={tuple(t.shape)} dtype={t.dtype}")
    except ImportError:
        print("numpy->torch check: torch not installed, skipped")


if __name__ == "__main__":
    run()
