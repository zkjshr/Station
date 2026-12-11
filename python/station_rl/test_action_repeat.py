# python/station_rl/test_action_repeat.py
import numpy as np
from station_rl.collect_data import _rollout_episode, pack_episode


class _FakeEnv:  # duck-typed StationParallelEnv,无 Godot
    def __init__(self, obs_size=4, max_steps=7):
        self.t = 0
        self.max_steps = max_steps
        self.obs_size = obs_size

    def reset(self, seed=0, options=None):
        self.t = 0
        return {"a0": np.arange(self.obs_size, dtype=np.float32)}, None

    def step(self, joint):
        self.t += 1
        obs = {"a0": np.full(self.obs_size, float(self.t), np.float32)}
        done = self.t >= self.max_steps
        return obs, {"a0": 1.0}, {"a0": done}, {"a0": {}}


class _FakeVec:  # duck-typed VecEnv
    def __init__(self, max_steps=7):
        self.n = 1
        self.possible_agents = ["a0"]
        self.envs = [_FakeEnv(max_steps=max_steps)]


class _CountPolicy:  # 记录被查询次数,动作=查询序号
    def __init__(self):
        self.calls = 0

    def act(self, obs):
        self.calls += 1
        return (np.array([self.calls], np.int64),
                np.zeros(1, np.float32), 0.0)


def test_action_repeat_holds_and_groups():
    venv, pol = _FakeVec(max_steps=7), _CountPolicy()
    ep = _rollout_episode(venv, 0, pol, "a0", 1, 1000, 0, action_repeat=3)
    # 7 个 env 步 → 宏边界 t=0,3,6 → 3 次查询;宏步长 3,3,1(done 截断)
    assert pol.calls == 3
    assert ep["actions"] == [1, 2, 3]
    assert ep["rewards"] == [3.0, 3.0, 1.0]      # 每 env 步 reward=1
    assert len(ep["obs"]) == 4                    # 宏 obs: t=0,3,6 + 终止
    assert ep["dones"] == [0.0, 0.0, 1.0]

def test_action_repeat_one_unchanged():
    venv, pol = _FakeVec(max_steps=4), _CountPolicy()
    ep = _rollout_episode(venv, 0, pol, "a0", 1, 1000, 0, action_repeat=1)
    assert pol.calls == 4 and ep["rewards"] == [1.0] * 4

def test_macro_episode_packs_like_before():
    venv, pol = _FakeVec(max_steps=7), _CountPolicy()
    ep = _rollout_episode(venv, 0, pol, "a0", 1, 1000, 0, action_repeat=3)
    packed = pack_episode(ep, T=10, D=4)
    assert packed["length"] == 3 and packed["obs"].shape == (11, 4)


class _CellsEnv(_FakeEnv):
    def __init__(self, max_steps):
        super().__init__(max_steps=max_steps)
        self.cells_calls = 0

    def observe_cells(self):
        self.cells_calls += 1
        return {"call": self.cells_calls}


class _CellsPolicy:
    needs_cells = True

    def __init__(self):
        self.snapshot_ids = []

    def act(self, obs, cells):
        self.snapshot_ids.append(id(cells))
        return np.array([0], np.int64), np.zeros(1, np.float32), 0.0


def test_dynamic_policy_and_recording_share_one_cells_snapshot():
    venv = _FakeVec(max_steps=4)
    env = _CellsEnv(max_steps=4)
    venv.envs[0] = env
    policy = _CellsPolicy()
    ep = _rollout_episode(venv, 0, policy, "a0", 1, 1000, 0,
                          action_repeat=1, record_cells=True)
    assert env.cells_calls == 5
    assert policy.snapshot_ids == [id(cells) for cells in ep["cells"][:-1]]
