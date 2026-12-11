"""VecEnv smoke (M5): 2 instances, reset + a few random steps; obs shapes match.
Manual run (launches 2 headless Godot):
    cd python && python3 -m station_rl.test_vec_env
"""
import numpy as np

from station_rl.vec_env import VecEnv


def main() -> int:
    v = VecEnv(n_instances=2, base_port=11200)
    try:
        obs = v.reset(seed=0, max_pedestrians=50)
        assert obs.shape[0] == 2 and obs.shape[1] == v.single_obs_size, \
            f"reset obs shape {obs.shape} vs (2, {v.single_obs_size})"
        for _ in range(3):
            a = np.random.randint(0, v.n_actions, size=(2, len(v.possible_agents)))
            obs, rews, dones, _ = v.step(a)
            assert obs.shape == (2, v.single_obs_size), f"step obs shape {obs.shape}"
            assert rews.shape == (2,) and dones.shape == (2,), \
                f"rews {rews.shape} dones {dones.shape}"
        print("VecEnv smoke OK: obs", obs.shape, "agents", len(v.possible_agents))
        return 0
    finally:
        v.close()


if __name__ == "__main__":
    raise SystemExit(main())
