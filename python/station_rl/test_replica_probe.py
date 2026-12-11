# python/station_rl/test_replica_probe.py
"""2a 副本探针的回归锁。

锁的是三件会**静默出错**的事:
  1. var_ceiling 的组均值上限算得对(它是全部判读的量具);
  2. 动作恒等检查真的会把"动作随人群变的臂"揪出来 —— 漏掉它就等于用反应式臂
     当对照组,测出的空间偏大,结论反过来;
  3. 拿到没有副本字段的旧 npz 时**明确报错**而不是悄悄按 episode 分组
     (那样会把 0.027 那个混淆数字重新算一遍,还以为是新结果)。
"""
from __future__ import annotations

import numpy as np
import pytest

from station_rl.wm_replica_probe import check_action_identity, var_ceiling


def test_var_ceiling_is_one_when_key_identifies_every_row():
    Y = np.array([1.0, 2.0, 3.0, 4.0])
    v, ng = var_ceiling(Y, (np.arange(4),))
    assert np.isclose(v, 1.0) and ng == 4


def test_var_ceiling_is_zero_when_key_is_constant():
    """单一组 -> 只能猜均值 -> R² 上限恰好 0。"""
    Y = np.array([1.0, 2.0, 3.0, 4.0])
    v, ng = var_ceiling(Y, (np.zeros(4, int),))
    assert np.isclose(v, 0.0) and ng == 1


def test_var_ceiling_matches_hand_computed_group_means():
    Y = np.array([1.0, 3.0, 10.0, 14.0])
    g = np.array([0, 0, 1, 1])
    # 组均值 2 / 12 -> MSE = ((1-2)²+(3-2)²+(10-12)²+(14-12)²)/4 = 2.5
    v, ng = var_ceiling(Y, (g,))
    assert ng == 2
    assert np.isclose(v, 1.0 - 2.5 / np.var(Y))


def _fake_npz(tmp_path, acts, rg, arm):
    p = tmp_path / "d.npz"
    np.savez(p, actions=np.asarray(acts), replica_group_per_episode=np.asarray(rg),
             arm_per_episode=np.asarray(arm))
    return str(p)


def test_action_identity_flags_reactive_arm(tmp_path):
    """开环臂同组动作相同 -> ok;反应式臂同组动作不同 -> 必须 ok=False。"""
    openloop = [[1, 1], [1, 1], [1, 1]]        # 同组三副本,动作一致
    reactive = [[1, 1], [2, 1], [0, 1]]        # 同组三副本,动作各异
    acts = openloop + reactive
    rg = ["0|0|0"] * 3 + ["0|1|0"] * 3
    arm = ["conc@1"] * 3 + ["rule"] * 3
    r = check_action_identity(_fake_npz(tmp_path, acts, rg, arm), k=1)
    assert r["conc@1"]["ok"] is True
    assert r["rule"]["ok"] is False
    assert r["rule"]["groups"] == 1 and r["rule"]["identical"] == 0


def test_action_identity_ignores_singleton_groups(tmp_path):
    """只有 1 个副本的组说明不了任何事,不能算作"相同"而放行。"""
    acts = [[1, 1], [2, 2]]
    rg = ["0|0|0", "0|0|1"]                     # 两个不同组,各 1 条
    arm = ["conc@1"] * 2
    r = check_action_identity(_fake_npz(tmp_path, acts, rg, arm), k=1)
    assert r["conc@1"]["groups"] == 0
    assert r["conc@1"]["ok"] is False, "0 个可比组不得判为可作对照组"


def test_rejects_npz_without_replica_field(tmp_path):
    """旧数据必须**报错**,不能悄悄退化成按 episode 分组。"""
    p = tmp_path / "old.npz"
    np.savez(p, actions=np.zeros((2, 2)), arm_per_episode=np.array(["random"] * 2))
    with pytest.raises(SystemExit, match="replica_group_per_episode"):
        check_action_identity(str(p), k=1)


def test_saturated_target_makes_median_useless():
    """份额饱和时中位数会读出「副本无差异」—— 记录这个报数缺陷的判据回归。

    构造:6 组,其中 4 组组内恒等(份额饱和为 1),2 组组内有差异。
    中位数 = 0（误判「采集失败」），聚合方差比 > 0（真实情况）。
    """
    import numpy as np
    Y = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,   # 4 组饱和
                  0.2, 0.8, 0.3, 0.7])                       # 2 组有差异
    inv = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
    cnt = np.bincount(inv)
    mu = np.bincount(inv, weights=Y) / cnt
    within = np.sqrt(np.bincount(inv, weights=(Y - mu[inv]) ** 2) / cnt)
    assert np.median(within) == 0.0                    # 中位数骗人
    agg = (Y - mu[inv]).var() / Y.var()
    assert agg > 0.05                                  # 聚合量看得见
