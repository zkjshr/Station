"""Curriculum shell unit tests (no Godot): parse_curriculum, PlateauTracker,
and run_curriculum stage-advance over a FakeVecEnv."""
from __future__ import annotations

import io

import numpy as np

from station_rl.train import (parse_curriculum, PlateauTracker, run_curriculum,
                              MIN_ROUNDS_PER_STAGE, anneal_ent_coef)


class _FakeEnv:  # one VecEnv instance, for mappo.collect's autoreset path
    def reset(self, seed=0, options=None):
        return {"s0": np.zeros(4, np.float32)}, {}


class FakeVecEnv:  # duck type: what collect()/run_curriculum actually touch
    def __init__(self):
        self.n = 1
        self.possible_agents = ["s0"]
        self.single_obs_size = 4
        self.n_actions = 2
        self.envs = [_FakeEnv()]
        self._t = 0

    def reset(self, seed=0, max_pedestrians=None):
        return np.zeros((self.n, self.single_obs_size), np.float32)

    def step(self, actions):
        self._t += 1
        done = self._t % 5 == 0  # 5-step episodes
        return (np.zeros((self.n, self.single_obs_size), np.float32),
                np.array([1.0], np.float32),
                np.array([done]),
                [{"s0": {}}])

    def close(self):
        pass


class FakePolicy:  # minimal learner duck type
    def __init__(self):
        self.updates = 0

    def act(self, obs):
        return (np.zeros(1, np.int64), np.zeros(1, np.float32), 0.0)

    def compute_gae(self, rewards, values, dones, last_value):
        T = len(rewards)
        return np.zeros(T, np.float32), np.zeros(T, np.float32)

    def update(self, batch):
        self.updates += 1
        return {"pi_loss": 0.0}


def test_parse_curriculum():
    assert parse_curriculum("300:600:1000") == [300, 600, 1000]
    assert parse_curriculum("300") == [300]


def test_plateau_tracker_window_and_threshold():
    tr = PlateauTracker(window=5, cv_thresh=0.05)
    for r in [10.0, 10.1, 9.9, 10.05]:
        assert not tr.add(r)  # window not full yet
    assert tr.add(10.0)  # 5 stable returns -> plateau


def test_plateau_tracker_rejects_trend():
    tr = PlateauTracker(window=5, cv_thresh=0.05)
    for r in [1.0, 2.0, 3.0, 4.0]:
        assert not tr.add(r)
    assert not tr.add(5.0)  # rising: std/mean >> 5%


def test_run_curriculum_advances_and_converges(tmp_path):
    venv, policy = FakeVecEnv(), FakePolicy()
    fh = io.StringIO()
    out = run_curriculum(venv, policy, stages=[300, 600], rollout_steps=10,
                         rounds=MIN_ROUNDS_PER_STAGE + 10, seed=0, ckpt_interval=0,
                         out=str(tmp_path), fh=fh)
    assert [s["pedestrians"] for s in out["stages"]] == [300, 600]
    # 地板:常量回报第 5 轮即平台,但必须跑满 MIN_ROUNDS_PER_STAGE 才晋级/收敛
    assert all(s["rounds_run"] == MIN_ROUNDS_PER_STAGE for s in out["stages"])
    assert out["converged"] is True


def test_run_curriculum_caps_at_rounds():
    class NoisyPolicy(FakePolicy):
        def act(self, obs):  # alternating returns defeat the CV plateau
            self._flip = not getattr(self, "_flip", False)
            return (np.zeros(1, np.int64), np.zeros(1, np.float32),
                    100.0 if self._flip else -100.0)

    venv, policy = FakeVecEnv(), NoisyPolicy()
    out = run_curriculum(venv, policy, stages=[300], rollout_steps=10,
                         rounds=7, seed=0, ckpt_interval=0, out="", fh=io.StringIO())
    assert out["stages"][0]["rounds_run"] == 7  # capped, no false plateau
    assert out["converged"] is False


def test_run_curriculum_floor_blocks_early_advance(tmp_path):
    # 常量回报第 5 轮平台,但地板强制 >= MIN_ROUNDS_PER_STAGE 才晋级
    venv, policy = FakeVecEnv(), FakePolicy()
    out = run_curriculum(venv, policy, stages=[300], rollout_steps=10,
                         rounds=MIN_ROUNDS_PER_STAGE + 10, seed=0, ckpt_interval=0,
                         out=str(tmp_path), fh=io.StringIO())
    assert out["stages"][0]["rounds_run"] >= MIN_ROUNDS_PER_STAGE
    assert out["converged"] is True  # 单档=终档,平台+地板双满足


def test_run_curriculum_floor_blocks_premature_converge():
    # cap 低于地板:即使平台检出也不判收敛
    venv, policy = FakeVecEnv(), FakePolicy()
    out = run_curriculum(venv, policy, stages=[300], rollout_steps=10,
                         rounds=10, seed=0, ckpt_interval=0, out="", fh=io.StringIO())
    assert out["stages"][0]["rounds_run"] == 10
    assert out["converged"] is False


def test_anneal_ent_coef_schedule():
    assert anneal_ent_coef(0, 0.01, 0.001, 100) == 0.01          # 起点
    assert anneal_ent_coef(100, 0.01, 0.001, 100) == 0.001       # frac 钳到 1 → 地板
    assert anneal_ent_coef(250, 0.01, 0.001, 100) == 0.001       # 超程仍钳地板
    mid = anneal_ent_coef(50, 0.01, 0.001, 100)
    assert 0.001 < mid < 0.01                                     # 中点严格介于
    assert anneal_ent_coef(10, 0.01, 0.001, 0) == 0.001          # anneal_rounds=0 护卫


def test_run_curriculum_anneals_ent_coef(tmp_path):
    import json as _json

    class EntPolicy(FakePolicy):
        def __init__(self):
            super().__init__()
            self.ent_coef = 0.01
            self.seen = []

        def update(self, batch):  # update 时记录当前生效的 ent_coef
            self.seen.append(self.ent_coef)
            return {"pi_loss": 0.0}

    venv, policy = FakeVecEnv(), EntPolicy()
    fh = io.StringIO()
    total = MIN_ROUNDS_PER_STAGE * 2  # 2 档,常量回报 → 各跑满地板 50 轮
    run_curriculum(venv, policy, stages=[300, 600], rollout_steps=10,
                   rounds=MIN_ROUNDS_PER_STAGE + 10, seed=0, ckpt_interval=0,
                   out=str(tmp_path), fh=fh,
                   ent_start=0.01, ent_end=0.001, ent_anneal_rounds=total)
    assert len(policy.seen) == total                       # 100 次 update
    assert policy.seen[0] == 0.01                          # 首轮 global_round=0 → 起点
    assert all(policy.seen[k] >= policy.seen[k + 1]
               for k in range(len(policy.seen) - 1))        # 单调不增
    assert all(v >= 0.001 for v in policy.seen)            # 永不破地板
    assert policy.seen[-1] <= 0.002                        # 末轮逼近地板
    fh.seek(0)
    recs = [_json.loads(line) for line in fh if line.strip()]
    assert all("ent_coef" in r for r in recs)              # 每轮日志带 ent_coef


def test_build_parser_time_scale():
    from station_rl.train import build_parser
    assert build_parser().parse_args([]).time_scale == 1.0            # 默认
    assert build_parser().parse_args(["--time-scale", "2.0"]).time_scale == 2.0


def test_main_passes_time_scale_to_venv(tmp_path, monkeypatch):
    import sys
    import station_rl.train as tr

    captured = {}

    class CapVecEnv(FakeVecEnv):
        def __init__(self, n_instances, base_port, layout_path=None, time_scale=1.0):
            super().__init__()
            captured["time_scale"] = time_scale
            captured["layout_path"] = layout_path

    monkeypatch.setattr(tr, "VecEnv", CapVecEnv)
    monkeypatch.setattr(tr, "build_policy", lambda *a, **k: FakePolicy())
    monkeypatch.setattr(tr, "run_curriculum",
                        lambda *a, **k: {"stages": [], "converged": True})
    monkeypatch.setattr(tr, "save_checkpoint", lambda *a, **k: False)
    # main 现在无条件读 layout 推导 obs 几何(mappo 默认算法);假路径 monkeypatch 掉。
    monkeypatch.setattr(tr, "load_layout",
                        lambda p: {"spaces": [], "exits": [], "signs": []})
    monkeypatch.setattr(sys, "argv",
                        ["train", "--time-scale", "2.0", "--layout", "/abs/lay.json",
                         "--out", str(tmp_path)])
    tr.main()
    assert captured["time_scale"] == 2.0          # time_scale 透传到 VecEnv
    assert captured["layout_path"] == "/abs/lay.json"


def test_build_parser_local_reward_coef():
    from station_rl.train import build_parser
    assert build_parser().parse_args([]).local_reward_coef == 0.0      # 默认关
    assert build_parser().parse_args(
        ["--local-reward-coef", "0.5"]).local_reward_coef == 0.5


def test_build_policy_wires_per_agent_mappo():
    from station_rl.train import build_policy
    venv = FakeVecEnv()
    pol = build_policy("mappo", venv, 0, local_reward_coef=0.5, density_lo=2,
                       dynamic_len=68, static_len=17)
    assert pol.per_agent is True and pol.local_reward_coef == 0.5 and pol.density_lo == 2
    # 2026-08-13 per-agent actor 拆分
    assert pol.split_actor is True and pol.dynamic_len == 68 and pol.static_len == 17
    pol0 = build_policy("mappo", venv, 0)                            # 默认 λ=0
    assert pol0.per_agent is False


def test_density_lo_formula_matches_layout():
    # station_layout.json: ns=2 ne=4 n_signs=4 → density_lo = 2+4+16 = 22
    from station_rl.layout_encoder import layout_meta, load_layout
    meta = layout_meta(load_layout("../stages/station/station_layout.json"))
    assert meta["density_lo"] == 22
    # 2026-08-13 布局:动态 48(density_lo 22 + 局部密度 4 + evac_frac 4 + ratio/time 2
    # + 吞吐 4 + 意图 8 + 速度 2 + gate 2),静态 4×13(2+ne+ns+n_signs+1)。
    assert meta["dynamic_len"] == 48
    assert meta["static_len"] == 13
    assert meta["expected_obs"] == 48 + 4 * 13
