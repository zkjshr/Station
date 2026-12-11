"""capacity_metrics 与 fixed@ 臂的单元测试。"""
import json
import os
import tempfile

import numpy as np
import pytest

from station_rl.capacity_metrics import (BUSY_QUEUE, episode_metrics,
                                         exit_capacity)
from station_rl.policy_zoo import make_policy


def _rows(T, n_exit, widths, q_frac, thr_frac):
    X = np.zeros((T, n_exit, 6), np.float64)
    X[:, :, 2] = widths
    X[:, :, 3] = q_frac
    X[:, :, 5] = thr_frac
    return X


def test_padding_rows_must_not_dilute():
    """结束后的零填充行若被算进来,利用率会被稀释 —— 这是踩过两次的坑。"""
    T, n = 20, 2
    X = _rows(T, n, [1.0, 1.0], 0.0, 0.0)
    X[:5, :, 5] = 0.006          # 前 5 个宏步各门每窗口 6 人
    m5 = episode_metrics(X, 5, 6.0, 1000.0)
    m20 = episode_metrics(X, 20, 6.0, 1000.0)
    assert m5["utilization"] > 3 * m20["utilization"]


def test_utilization_one_when_running_at_capacity():
    """按额定容量吞吐 -> 利用率 1.0。"""
    dt, cap = 6.0, 1.0 * 1.3           # 人/秒
    per_window = cap * dt              # 该窗口应放出的人数
    X = _rows(4, 1, [1.0], 0.0, per_window / 1000.0)
    m = episode_metrics(X, 4, dt, 1000.0)
    assert abs(m["utilization"] - 1.0) < 1e-9
    assert abs(m["wasted_person_slots"]) < 1e-6


def test_zero_width_slots_are_ignored():
    """出口槽填充(width=0)不能算进容量,否则容量凭空变大、利用率虚低。"""
    X = _rows(3, 4, [1.0, 2.0, 0.0, 0.0], 0.0, 0.0)
    m = episode_metrics(X, 3, 6.0, 1000.0)
    assert len(m["util_per_exit"]) == 2
    assert abs(m["capacity_persons"] - (1.0 + 2.0) * 1.3 * 18.0) < 1e-9


def test_imbalance_needs_both_conditions():
    """失衡 = 同一宏步内 有门排长队 且 有门闲置。只满足一个不算。"""
    dt = 6.0
    at_cap = 1.0 * 1.3 * dt / 1000.0
    # 门 0 排长队但门 1 也在满负荷 -> 不算失衡
    X = _rows(2, 2, [1.0, 1.0], 0.0, at_cap)
    X[:, 0, 3] = (BUSY_QUEUE + 50) / 1000.0
    assert episode_metrics(X, 2, dt, 1000.0)["imbalance_frac"] == 0.0
    # 门 1 闲置 -> 算失衡
    X[:, 1, 5] = 0.0
    assert episode_metrics(X, 2, dt, 1000.0)["imbalance_frac"] == 1.0


def test_capacity_uses_specific_flow():
    assert np.allclose(exit_capacity([1.5, 2.0]), [1.95, 2.6])


# ---- fixed@ 臂 ----------------------------------------------------------

def _layout(tmpdir):
    d = {"name": "t", "exits": [{"id": "exit_a", "pos": [10, 0], "width": 1.0},
                                {"id": "exit_b", "pos": [-10, 0], "width": 1.0}],
         "signs": [{"id": "s1", "pos": [9, 0], "yaw_deg": 0, "target_exit": "exit_a"},
                   {"id": "s2", "pos": [-9, 0], "yaw_deg": 0, "target_exit": "exit_b"}]}
    p = os.path.join(tmpdir, "L.json")
    json.dump(d, open(p, "w"))
    return p


def test_fixed_arm_explicit_indices():
    with tempfile.TemporaryDirectory() as td:
        p = _layout(td)
        pol = make_policy("fixed@1,0", n_agents=2, n_actions=2, layout_path=p)
        a, _, _ = pol.act(None)
        assert list(a) == [1, 0]


def test_fixed_arm_n_means_nearest():
    """`n` 必须与几何最近一致:s1 靠 exit_a(下标 0),s2 靠 exit_b(下标 1)。"""
    with tempfile.TemporaryDirectory() as td:
        p = _layout(td)
        a, _, _ = make_policy("fixed@n,n", n_agents=2, n_actions=2,
                              layout_path=p).act(None)
        assert list(a) == [0, 1]


def test_fixed_arm_rejects_wrong_length_and_out_of_range():
    """长度或下标写错必须**立刻报错**,不能静默补齐 —— 那会让受控实验偷偷变成别的实验。"""
    with tempfile.TemporaryDirectory() as td:
        p = _layout(td)
        with pytest.raises(ValueError):
            make_policy("fixed@0", n_agents=2, n_actions=2, layout_path=p)
        with pytest.raises(ValueError):
            make_policy("fixed@0,5", n_agents=2, n_actions=2, layout_path=p)


def test_switch_arm_holds_action_for_period():
    """switch@4:前 4 次 act 返回同一动作,第 5 次换。周期错了就等于 random。"""
    from station_rl.policy_zoo import make_policy
    pol = make_policy("switch@4", n_agents=6, n_actions=4, seed=0)
    seq = [pol.act(None)[0].copy() for _ in range(9)]
    assert all((seq[i] == seq[0]).all() for i in range(4))
    assert not (seq[4] == seq[0]).all()
    assert all((seq[i] == seq[4]).all() for i in range(4, 8))


def test_switch_arm_is_open_loop_and_seed_reproducible():
    """开环 + 同 seed 逐位可复现 —— 否则副本对照组不成立。"""
    from station_rl.policy_zoo import make_policy
    import numpy as np
    a = [make_policy("switch@2", n_agents=5, n_actions=3, seed=7).act(None)[0]
         for _ in range(1)]
    p1 = make_policy("switch@2", n_agents=5, n_actions=3, seed=7)
    p2 = make_policy("switch@2", n_agents=5, n_actions=3, seed=7)
    for _ in range(6):
        assert np.array_equal(p1.act(np.zeros(9))[0], p2.act(np.ones(9))[0])
