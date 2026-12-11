"""policy_zoo 单测(无 Godot):臂全覆盖 + 两个曾漏掉的钩子 + 集中度轴填充。

重点验的是"漏臂"这个 bug 本身:dispatch 臂必须报出 central_dispatch 的 reset
键(否则静默退化成全指出口 0),oracle 臂必须被逐回合注入热点圆心(否则等价于
static_nearest)。
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from station_rl import policy_zoo as pz

N_SIGNS, N_EXITS = 8, 4
OBS = 40  # 只有 rule 臂读 obs,槽位由 meta 显式给出,长度随便


@pytest.fixture
def layout_path(tmp_path):
    """4 出口(字母序须与 hotspot_policies.EXIT_ORDER 一致)+ 8 张牌。"""
    exits = [{"id": i, "pos": p, "width": w} for i, p, w in (
        ("exit_east", [60.0, 0.0], 4.0), ("exit_north", [0.0, 25.0], 6.0),
        ("exit_south", [0.0, -25.0], 4.0), ("exit_west", [-60.0, 0.0], 4.0))]
    signs = [{"id": f"sign_{i + 1}",
              "pos": [-52.5 + 15.0 * i, 5.0 * (-1) ** i]} for i in range(N_SIGNS)]
    p = tmp_path / "layout.json"
    p.write_text(json.dumps({"exits": exits, "signs": signs,
                             "hotspot_region": [-70, -25, 140, 50]}))
    return str(p)


def _mk(name, layout_path=None, seed=0):
    return pz.make_policy(name, obs_size=OBS, n_agents=N_SIGNS,
                          n_actions=N_EXITS, seed=seed,
                          meta={"n_spaces": 4, "exit_queue_lo": 4},
                          layout_path=layout_path)


def test_every_base_arm_constructs_and_acts(layout_path):
    for name in pz.BASE_ARMS:
        pol = _mk(name, layout_path)
        a, _, _ = pol.act(np.zeros(OBS, np.float32))
        a = np.asarray(a)
        assert a.shape == (N_SIGNS,), name
        assert a.dtype == np.int64, name
        assert a.min() >= 0 and a.max() < N_EXITS, name


def test_non_dispatch_arms_ask_for_no_reset_keys(layout_path):
    for name in ("random", "rule", "static_nearest", "conc@3"):
        assert pz.prepare_episode(_mk(name, layout_path), {}, 1) == {}


def test_prepare_episode_injects_hotspot_center_into_oracle(layout_path):
    layout = json.load(open(layout_path))
    pol = _mk("oracle_detour", layout_path)
    before = pol.act(np.zeros(OBS, np.float32))[0].copy()
    static = _mk("static_nearest", layout_path).act(np.zeros(OBS, np.float32))[0]
    assert np.array_equal(before, static), "未注入圆心时 oracle 就是 static"
    changed = False
    for seed in range(8):
        pz.prepare_episode(pol, layout, seed)
        if not np.array_equal(pol.act(np.zeros(OBS, np.float32))[0], static):
            changed = True
            break
    assert changed, "注入热点后 oracle 必须至少在某个 seed 上偏离 static"


def test_prepare_episode_tolerates_layout_without_hotspot(layout_path):
    pol = _mk("oracle_detour", layout_path)
    assert pz.prepare_episode(pol, {"exits": []}, 0) == {}


def test_concentration_arms_span_the_axis(layout_path):
    """conc@m 的集中度单调铺满 [static_nearest, 1.0] —— 旧四选一只有 4 个点。"""
    shares = []
    for name in ("static_nearest",) + pz.concentration_arms(N_SIGNS):
        acts = _mk(name, layout_path, seed=0).act(np.zeros(OBS, np.float32))[0]
        shares.append(pz.action_concentration(acts, N_EXITS))
    assert shares[-1] == 1.0, "m=n_signs 必须全指一个出口"
    assert shares == sorted(shares), f"集中度应单调不减:{shares}"
    assert len(set(shares)) >= 5, f"轴上应有足够多不同档位:{shares}"


def test_conc_endpoints_match_the_dedicated_arms(layout_path):
    """m=0 等价 static_nearest;m=n_signs 与 all_to_one 同形(都是常数向量)。"""
    z = np.zeros(OBS, np.float32)
    c0 = pz.ConcentrationPolicy(layout_path, N_SIGNS, N_EXITS, m=0, seed=5).act(z)[0]
    assert np.array_equal(c0, _mk("static_nearest", layout_path).act(z)[0])
    cn = _mk(f"conc@{N_SIGNS}", layout_path, seed=5).act(z)[0]
    assert len(set(cn.tolist())) == 1


def test_conc_is_constant_within_an_episode(layout_path):
    pol = _mk("conc@5", layout_path, seed=1)
    z = np.zeros(OBS, np.float32)
    first = pol.act(z)[0]
    for _ in range(5):
        assert np.array_equal(pol.act(z)[0], first)


def test_conc_same_m_different_seed_differs_in_placement(layout_path):
    z = np.zeros(OBS, np.float32)
    a = _mk("conc@4", layout_path, seed=0).act(z)[0]
    b = _mk("conc@4", layout_path, seed=7).act(z)[0]
    assert not np.array_equal(a, b), "同一档集中度应覆盖不同空间格局"


def test_geometry_arms_refuse_without_layout():
    for name in ("static_nearest", "oracle_detour", "conc@2"):
        with pytest.raises(ValueError, match="layout_path"):
            _mk(name, None)


def test_unknown_arm_raises():
    with pytest.raises(ValueError, match="unknown policy"):
        _mk("nope", None)


def test_action_concentration_scale():
    assert pz.action_concentration([0, 0, 0, 0], 4) == 1.0
    assert pz.action_concentration([0, 1, 2, 3], 4) == 0.25
    assert pz.action_concentration([0, 0, 1, 2], 4) == 0.5


# ---- hot_block 与集中度臂不变量 ----

def test_hot_block_center_matches_godot_hash():
    from station_rl.hotspot_policies import hot_block_center
    rect = [-27.68078, -52.64535, 27.68078, 52.64535]
    # seed=12345: idx = floor(8 * frac(12345 * 0.61803398875)) = 7 -> row0=3, col0=1
    cx, cz = hot_block_center(12345, rect)
    assert cx == pytest.approx(-9.226926 + 36.9077 * 0.5, abs=1e-3)
    assert cz == pytest.approx(-10.52907 + 42.11628 * 0.5, abs=1e-3)


def test_concentration_arms_span_multiple_levels(layout_path):
    from station_rl.policy_zoo import concentration_arms, make_policy, action_concentration
    import json
    n_signs = len(json.load(open(layout_path))["signs"])
    shares = set()
    for arm in concentration_arms(n_signs):
        pol = make_policy(arm, n_agents=n_signs, n_actions=4, seed=0, layout_path=layout_path)
        shares.add(round(action_concentration(pol.act(None)[0], 4), 4))
    assert len(shares) > 1
