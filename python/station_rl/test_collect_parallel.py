"""采集并行(F3)单测:无 Godot,用假 VecEnv 验三件事。

之前 `collect()` 启了 N 个 Godot 却只跑实例 0(`_rollout_episode(venv, 0, ...)`),
其余全程空转 —— 成本估算差 N 倍。这里钉住:

1. n_instances=1 的落盘结果与并行版**逐位一致**(并行不改变数据,只改变墙钟)。
2. episode 真的分散到所有实例上(不是全压在 0 号)。
3. 落盘顺序等于 job 提交顺序,与完成先后无关(不同 episode 长度会乱序完成)。
"""
from __future__ import annotations

import json

import numpy as np

import station_rl.collect_data as cd


class _FakeEnv:
    """duck-typed StationParallelEnv。episode 长度随 seed 变 —— 这才会让并发
    乱序完成,从而真正考验"落盘顺序 = 提交顺序"。"""

    N_SIGNS, N_EXITS, OBS = 3, 4, 12

    def __init__(self, slot):
        self.slot = slot
        self.t = 0
        self.max_steps = 4
        self.obs_offsets = {"exit_queue_lo": 2, "n_spaces": 2}
        self.seen = []          # 本实例跑过的 (seed, options)

    @property
    def possible_agents(self):
        return [f"sign_{i + 1}" for i in range(self.N_SIGNS)]

    def reset(self, seed=0, options=None):
        self.t = 0
        self.max_steps = 3 + (int(seed) % 3)      # 3~5 步,长度不齐
        self.seen.append((int(seed), dict(options or {})))
        # obs 故意**不含** slot:实例身份不该泄进数据,否则"并行=串行"这条
        # 断言会被夹具自己伪造出的差异干掉(第一版就踩了)。
        return {a: np.zeros(self.OBS, np.float32)
                for a in self.possible_agents}, {}

    def step(self, joint):
        self.t += 1
        done = self.t >= self.max_steps
        obs = {a: np.full(self.OBS, float(self.t), np.float32)
               for a in self.possible_agents}
        return (obs, {a: 1.0 for a in self.possible_agents},
                {a: done for a in self.possible_agents}, {})

    def observe_cells(self):
        raise AssertionError("record_cells=False 时不该被调用")

    def close(self):
        pass


class _FakeVecEnv:
    def __init__(self, n_instances=1, base_port=0, layout_path=None, **kw):
        from concurrent.futures import ThreadPoolExecutor
        self.n = n_instances
        self.envs = [_FakeEnv(i) for i in range(n_instances)]
        self.possible_agents = list(self.envs[0].possible_agents)
        self.single_obs_size = _FakeEnv.OBS
        self.n_actions = _FakeEnv.N_EXITS
        self.obs_offsets = dict(self.envs[0].obs_offsets)
        self._pool = ThreadPoolExecutor(max_workers=n_instances)
        _FakeVecEnv.last = self

    def close(self):
        self._pool.shutdown()


def _layout(tmp_path):
    exits = [{"id": i, "pos": p, "width": 4.0} for i, p in (
        ("exit_east", [60.0, 0.0]), ("exit_north", [0.0, 25.0]),
        ("exit_south", [0.0, -25.0]), ("exit_west", [-60.0, 0.0]))]
    signs = [{"id": f"sign_{i + 1}", "pos": [-20.0 + 20.0 * i, 0.0]}
             for i in range(_FakeEnv.N_SIGNS)]
    p = tmp_path / "layout.json"
    p.write_text(json.dumps({"exits": exits, "signs": signs, "spaces": [
        {"id": "s0", "polygon": [[-60, -25], [60, -25], [60, 25], [-60, 25]]},
        {"id": "s1", "polygon": [[-10, -5], [10, -5], [10, 5], [-10, 5]]}]}))
    return str(p)


POLICIES = ("random", "probe", "static_nearest", "conc@2")


def _collect(monkeypatch, tmp_path, n_instances, out_name):
    monkeypatch.setattr(cd, "VecEnv", _FakeVecEnv)
    lp = _layout(tmp_path)
    out = str(tmp_path / out_name)
    cd.collect(out, [lp], episodes_per=3, seed=0, max_pedestrians=100,
               policies=POLICIES, T=20, n_instances=n_instances)
    return np.load(out + ".npz" if not out.endswith(".npz") else out)


def test_parallel_is_bit_identical_to_serial(monkeypatch, tmp_path):
    """并行只该改变墙钟,不该改变数据 —— 否则既有 npz 与新 npz 无法比较。"""
    a = _collect(monkeypatch, tmp_path, 1, "serial.npz")
    b = _collect(monkeypatch, tmp_path, 4, "par.npz")
    for k in ("obs", "actions", "rewards", "dones", "length",
              "layout_idx", "policy_idx"):
        assert np.array_equal(a[k], b[k]), f"{k} 并行/串行不一致"


def test_all_instances_are_actually_used(monkeypatch, tmp_path):
    """曾经的 bug:N 个 Godot 只用 0 号。12 个 episode / 4 实例 → 每个跑 3 个。"""
    _collect(monkeypatch, tmp_path, 4, "par.npz")
    venv = _FakeVecEnv.last
    counts = [len(e.seen) for e in venv.envs]
    assert counts == [3, 3, 3, 3], counts


def test_serial_path_still_uses_only_instance_zero(monkeypatch, tmp_path):
    _collect(monkeypatch, tmp_path, 1, "serial.npz")
    assert len(_FakeVecEnv.last.envs[0].seen) == 12


def test_order_follows_submission_not_completion(monkeypatch, tmp_path):
    """episode 长度不齐(3~5 步)必然乱序完成;policy_idx 仍须按提交顺序成块。"""
    d = _collect(monkeypatch, tmp_path, 4, "par.npz")
    assert list(d["policy_idx"]) == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    assert len(set(d["length"].tolist())) > 1, "长度应不齐,否则这个测试是空的"


def test_每个_job_拿到独立的策略实例(monkeypatch, tmp_path):
    """ProbePolicy 有内部块计数;并发共用一个实例会互相污染。同一 (policy, e)
    在串并两条路径下动作一致,即证明每个 job 自己造了策略。"""
    a = _collect(monkeypatch, tmp_path, 1, "serial.npz")
    b = _collect(monkeypatch, tmp_path, 4, "par.npz")
    pi = POLICIES.index("probe")
    rows = [i for i in range(len(a["policy_idx"])) if a["policy_idx"][i] == pi]
    assert np.array_equal(a["actions"][rows], b["actions"][rows])


def test_dispatch_reset_option_reaches_the_env(monkeypatch, tmp_path):
    """并行改造后 reset_options 仍须逐 episode 透传(§9.4 的机制开关)。"""
    monkeypatch.setattr(cd, "VecEnv", _FakeVecEnv)
    lp = _layout(tmp_path)
    cd.collect(str(tmp_path / "d.npz"), [lp], episodes_per=2, seed=0,
               max_pedestrians=100, policies=("dispatch",), T=20,
               n_instances=2)
    for env in _FakeVecEnv.last.envs:
        for _, opts in env.seen:
            assert opts.get("central_dispatch") is True, opts


# ---- F4: 跨布局 obs 宽度不同(出口数 3-5)----

class _FakeEnvNE(_FakeEnv):
    """出口数可变的假 env:obs 宽度随之变(与 macro_observer 的公式同形)。"""

    def __init__(self, slot, n_exits):
        super().__init__(slot)
        self.N_EXITS = n_exits
        self.OBS = 2 + 2 * n_exits + self.N_SIGNS * n_exits + 2


def _fake_vec_factory(n_exits):
    class _V(_FakeVecEnv):
        def __init__(self, n_instances=1, base_port=0, layout_path=None, **kw):
            from concurrent.futures import ThreadPoolExecutor
            self.n = n_instances
            self.envs = [_FakeEnvNE(i, n_exits[layout_path]) for i in range(n_instances)]
            self.possible_agents = list(self.envs[0].possible_agents)
            self.single_obs_size = self.envs[0].OBS
            self.n_actions = n_exits[layout_path]
            self.obs_offsets = {"exit_queue_lo": 2, "n_spaces": 2}
            self._pool = ThreadPoolExecutor(max_workers=n_instances)
            _V.last = self
    return _V


def _layout_ne(tmp_path, name, ne):
    ids = ["exit_a", "exit_b", "exit_c", "exit_d", "exit_e"][:ne]
    exits = [{"id": i, "pos": [float(10 * k - 20), 0.0], "width": 1.5}
             for k, i in enumerate(ids)]
    signs = [{"id": f"sign_{i + 1}", "pos": [-20.0 + 20.0 * i, 0.0]}
             for i in range(_FakeEnv.N_SIGNS)]
    p = tmp_path / name
    p.write_text(json.dumps({"exits": exits, "signs": signs, "spaces": [
        {"id": "s0", "polygon": [[-60, -25], [60, -25], [60, 25], [-60, 25]]},
        {"id": "s1", "polygon": [[-10, -5], [10, -5], [10, 5], [-10, 5]]}]}))
    return str(p)


def test_layouts_with_different_exit_counts_can_be_collected_together(
        monkeypatch, tmp_path):
    """F4 的直接后果:出口数不同 -> obs 宽度不同 -> 旧的 np.stack 会崩。

    G4"规模无关"要求训练/留出布局的出口数就是不一样的,所以这条必须成立。
    """
    l3 = _layout_ne(tmp_path, "l3.json", 3)
    l5 = _layout_ne(tmp_path, "l5.json", 5)
    monkeypatch.setattr(cd, "VecEnv", _fake_vec_factory({l3: 3, l5: 5}))
    out = str(tmp_path / "mix.npz")
    cd.collect(out, [l3, l5], episodes_per=2, seed=0, max_pedestrians=100,
               policies=("random", "static_nearest"), T=20, n_instances=2)
    d = np.load(out)
    w3 = 2 + 2 * 3 + _FakeEnv.N_SIGNS * 3 + 2
    w5 = 2 + 2 * 5 + _FakeEnv.N_SIGNS * 5 + 2
    assert d["obs"].shape[2] == max(w3, w5), "obs 应 padding 到最宽"
    assert int(d["obs_size"]) == max(w3, w5)
    per = d["obs_size_per_episode"]
    assert sorted(set(per.tolist())) == sorted({w3, w5}), per
    # 窄布局的那几条 episode,padding 区必须是零(而不是被拉伸/复制)
    rows = [i for i in range(len(per)) if int(per[i]) == w3]
    assert rows and not np.any(d["obs"][rows][:, :, w3:])
    # 动作列数不变(牌数没变),奖励/长度照常
    assert d["actions"].shape[2] == _FakeEnv.N_SIGNS
    assert len(d["length"]) == 8


def test_wm_choice_trace_uses_the_current_layout_seed(monkeypatch, tmp_path):
    class ChoicePolicy:
        choice_history = [{"macro_step": 0, "id": "nearest"}]

        def act(self, obs):
            return np.zeros(3, np.int64), np.zeros(3, np.float32), 0.0

    monkeypatch.setattr(cd, "VecEnv", _FakeVecEnv)
    monkeypatch.setattr(cd, "make_policy", lambda *args, **kwargs: ChoicePolicy())
    out = tmp_path / "wm.npz"
    cd.collect(str(out), [_layout(tmp_path)], episodes_per=1, seed=0,
               max_pedestrians=100, policies=("wm_dynamic@fake",), T=20)
    traces = json.loads(out.with_suffix(".wm_choices.json").read_text())
    assert traces[0]["seed"] == 0
    assert traces[0]["scheme"] == "wm_dynamic@fake"
    assert traces[0]["choices"][0]["id"] == "nearest"
