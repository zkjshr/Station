"""VecEnv 并发 rollout 单元测试(无 Godot):monkeypatch 注入确定性 fake env,
断言并发 step/reset 不串实例、不串轨迹(每实例 obs 编码自身 port/seed/t 可判别),
崩溃实例隔离恢复。对照 spec 2026-08-10 §1 正确性闸门:同 seed 并发≡串行。"""
from __future__ import annotations

import numpy as np
import pytest

from station_rl.env import StationParallelEnv
from station_rl.vec_env import VecEnv


class _FakeEnv:
    """确定性桩:obs=[seed, t, port, 1.0] —— 实例身份(port)/步数(t)可判别。
    同 seed+动作序列下并发与串行产生逐字节相同的每实例轨迹(各实例独立确定性)。"""

    created = []  # 全部已构造实例(测试用来定位/断言 relaunch)

    def __init__(self, port=0, launch=False, fixed_fps=60, layout_path=None,
                 time_scale=1.0, scene_path=None, max_episode_time=0.0):
        self._port = port
        self.possible_agents = ["s0", "s1"]
        self._obs_size = 4
        self.agents = list(self.possible_agents)
        self._seed = 0
        self._t = 0
        self.crash_at_step = None  # 测试注入:第 crash_at_step+1 次 step 抛 ConnectionError
        _FakeEnv.created.append(self)

    def action_space(self, agent):
        return type("S", (), {"n": 3})()

    def wait_for_agents(self, timeout=1800.0):
        return None

    def reset(self, seed=0, options=None):
        self._seed, self._t = int(seed), 0
        self.agents = list(self.possible_agents)
        vec = self._obs()
        return {a: vec.copy() for a in self.agents}, {a: {} for a in self.agents}

    def _obs(self):
        return np.array([self._seed, self._t, self._port, 1.0], np.float32)

    def step(self, joint):
        if self.crash_at_step is not None and self._t == self.crash_at_step:
            raise ConnectionError("injected crash")
        self._t += 1
        vec = self._obs()
        done = self._t % 4 == 0
        obs = {a: vec.copy() for a in self.agents}
        rew = {a: float(self._t) for a in self.agents}
        term = {a: done for a in self.agents}
        trunc = {a: False for a in self.agents}
        info = {a: {} for a in self.agents}
        if done:
            self.agents = []
        return obs, rew, term, trunc, info

    def close(self):
        pass


@pytest.fixture
def make_venv(monkeypatch):
    _FakeEnv.created = []
    monkeypatch.setattr("station_rl.vec_env.StationParallelEnv", _FakeEnv)

    def _make(n=3, base_port=11500):
        return VecEnv(n_instances=n, base_port=base_port, launch=False)
    return _make


def test_parallel_step_preserves_per_instance_trajectory(make_venv):
    v = make_venv(n=3, base_port=11500)
    try:
        obs = v.reset(seed=0)
        for i in range(3):  # reset: instance i 用 seed=0+i
            assert obs[i].tolist() == [float(i), 0.0, float(11500 + i), 1.0]
        for step in range(1, 4):  # 3 步,无 done(t 到 3,3%4!=0)
            obs, rews, dones, infos = v.step(np.zeros((3, 2), np.int64))
            for i in range(3):
                # instance i 第 step 步后 obs=[seed=i, t=step, port=11500+i, 1]
                assert obs[i].tolist() == [float(i), float(step), float(11500 + i), 1.0], \
                    f"step {step} instance {i} 轨迹串线: {obs[i].tolist()}"
                assert rews[i] == float(step)
                assert bool(dones[i]) is False
    finally:
        v.close()


def test_parallel_step_isolates_crash_and_recovers(make_venv):
    v = make_venv(n=3, base_port=11500)
    try:
        v.reset(seed=0)
        _FakeEnv.created[1].crash_at_step = 1  # instance 1 第 2 次 step 崩
        v.step(np.zeros((3, 2), np.int64))  # step1 全正常
        obs, rews, dones, infos = v.step(np.zeros((3, 2), np.int64))  # step2 inst1 崩
        # 未崩实例轨迹照旧(t=2)
        assert obs[0].tolist() == [0.0, 2.0, 11500.0, 1.0]
        assert obs[2].tolist() == [2.0, 2.0, 11502.0, 1.0]
        assert bool(dones[0]) is False and bool(dones[2]) is False
        # 崩溃实例:done + crashed 信息 + 重启后 seed=0/t=0 的新鲜 obs
        assert bool(dones[1]) is True
        assert infos[1]["s0"].get("crashed") is True
        assert obs[1].tolist() == [0.0, 0.0, 11501.0, 1.0]
        assert rews[1] == 0.0
        # _relaunch 经 monkeypatch 产新 fake,下一步用新实例正常继续
        assert _FakeEnv.created[-1] is v.envs[1]
        obs, _, dones, _ = v.step(np.zeros((3, 2), np.int64))  # step3
        assert bool(dones[1]) is False
        assert obs[1].tolist() == [0.0, 1.0, 11501.0, 1.0]  # 新 fake(seed0)第 1 步
    finally:
        v.close()


def test_reset_waits_for_navigation_before_spawning(monkeypatch):
    class NavClient:
        def __init__(self):
            self.calls = []

        def call(self, method, params=None):
            self.calls.append(method)
            if method == "describe":
                return {"nav_iteration": 0 if self.calls.count("describe") == 1 else 2}
            assert method == "reset"
            return {"obs": [0.0, 1.0]}

    env = StationParallelEnv.__new__(StationParallelEnv)
    env._client = NavClient()
    env.possible_agents = ["s0"]
    monkeypatch.setattr("station_rl.env.time.sleep", lambda _: None)
    obs, _ = env.reset(seed=0, options={"max_pedestrians": 500})
    assert env._client.calls == ["describe", "describe", "reset"]
    assert obs["s0"].tolist() == [0.0, 1.0]


def test_navigation_wait_rejects_missing_iteration_field():
    class Client:
        def call(self, method, params=None):
            return {}

    env = StationParallelEnv.__new__(StationParallelEnv)
    env._client = Client()
    with pytest.raises(RuntimeError, match="nav_iteration"):
        env.wait_for_navigation(timeout=1.0)


def test_navigation_wait_times_out_when_not_ready(monkeypatch):
    class Client:
        def call(self, method, params=None):
            return {"nav_iteration": 1}

    env = StationParallelEnv.__new__(StationParallelEnv)
    env._client = Client()
    env._port = 0
    monkeypatch.setattr("station_rl.env.time.time", iter([0.0, 0.0, 2.0]).__next__)
    monkeypatch.setattr("station_rl.env.time.sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="never synchronized"):
        env.wait_for_navigation(timeout=1.0)
