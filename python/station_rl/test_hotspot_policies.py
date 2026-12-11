"""三臂策略单测(无 Godot):static_nearest 几何 argmin + 固定不随 obs 变;
oracle 热点覆盖牌改指富余远出口、其余最近。对照 spec §3 / 验收 #2 #3。"""
from __future__ import annotations

import numpy as np
import pytest

from station_rl import hotspot_policies as hp

# 出口槽位(字母序):east=0, north=1, south=2, west=3
EAST, NORTH, SOUTH, WEST = 0, 1, 2, 3
N_AGENTS = 4
N_ACTIONS = 4


def test_exit_order_alphabetical():
    assert hp.EXIT_ORDER == ("exit_east", "exit_north", "exit_south",
                             "exit_west")


def test_static_nearest_argmin(hotspot_layout):
    p = hp.StaticNearestPolicy(hotspot_layout, N_AGENTS, N_ACTIONS)
    assert list(p._acts) == [NORTH, NORTH, WEST, EAST]


def test_static_nearest_fixed_across_obs(hotspot_layout):
    p = hp.StaticNearestPolicy(hotspot_layout, N_AGENTS, N_ACTIONS)
    a0, _, _ = p.act(np.zeros(28, dtype=np.float32))
    a1, _, _ = p.act(np.random.default_rng(0).random(28).astype(np.float32))
    assert np.array_equal(a0, a1), "static 分配不随 obs 变"
    assert a0.dtype == np.int64


def test_oracle_reroutes_covering_signs(hotspot_layout):
    p = hp.OracleDetourPolicy(hotspot_layout, N_AGENTS, N_ACTIONS)
    # 热点贴 north(0,-29) 附近 → north 过载;最宽非过载 = south(w2.0)
    p.set_hotspot((0.0, -25.0))
    assert list(p._acts) == [SOUTH, SOUTH, WEST, EAST]


def test_oracle_keeps_nearest_when_hotspot_elsewhere(hotspot_layout):
    p = hp.OracleDetourPolicy(hotspot_layout, N_AGENTS, N_ACTIONS)
    # 热点贴 west(-39,10) → west 过载;覆盖牌 sign_3(最近=west)改指 south;
    # 其余牌最近不受 west 影响 → 保持
    p.set_hotspot((-38.0, 10.0))
    assert list(p._acts) == [NORTH, NORTH, SOUTH, EAST]


def test_oracle_set_hotspot_reusable_across_episodes(hotspot_layout):
    p = hp.OracleDetourPolicy(hotspot_layout, N_AGENTS, N_ACTIONS)
    # 连续两回合不同圆心:先 north 后 west,结果须等价于只用 west 圆心
    p.set_hotspot((0.0, -25.0))
    assert list(p._acts) == [SOUTH, SOUTH, WEST, EAST]
    p.set_hotspot((-38.0, 10.0))
    assert list(p._acts) == [NORTH, NORTH, SOUTH, EAST]


@pytest.fixture
def hotspot_layout():
    import os
    return os.path.abspath(os.path.join(
        os.path.dirname(__file__), "..", "..", "stages", "station",
        "station_layout_hotspot.json"))
