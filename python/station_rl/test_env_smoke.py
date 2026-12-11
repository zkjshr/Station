"""Smoke: launch headless Godot, connect, run a few RL steps. Run manually:
    cd python && python3 -m station_rl.test_env_smoke
"""
import numpy as np

from station_rl.env import StationParallelEnv


def main() -> int:
    env = StationParallelEnv()
    try:
        obs, infos = env.reset(seed=1, options={"max_pedestrians": 50})
        assert len(env.agents) == 4, f"expected 4 agents, got {env.agents}"
        a0 = env.agents[0]
        assert obs[a0].shape == (env.observation_space(a0).shape[0],), "obs shape mismatch"
        assert obs[a0].dtype == np.float32, "obs dtype must be float32"
        for _ in range(3):
            actions = {a: env.action_space(a).sample() for a in env.agents}
            obs, rewards, terms, truncs, infos = env.step(actions)
            assert obs[a0].shape == (env.observation_space(a0).shape[0],), "step obs shape"
            assert isinstance(rewards[a0], float), "reward must be float"
        print("PASS test_env_smoke")
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
