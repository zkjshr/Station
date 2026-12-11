"""ForkPolicy 单元测试(ch4 分支 episode 的采集构件,2026-09-25)。

锁三个行为 —— 它们是「同状态、不同未来」反事实组的构造前提:
1. 同前缀异后缀:前 t0 步动作逐位相同(A 确定性),t0 起分叉;
2. 自延续臂 fork@A+A+t0 全程动作与纯臂 A 逐位相同;
3. 规格校验:段数不对 / t0<=0 时显式报错(不静默)。
"""
import numpy as np
import pytest

from station_rl.layout_encoder import load_layout
from station_rl.policy_zoo import make_policy

LP = "../CURRENT_VERSION/layouts/layout_v22.json"


def _kw():
    lay = load_layout(LP)
    return dict(obs_size=1024, n_agents=len(lay["signs"]),
                n_actions=len(lay["exits"]), seed=7,
                meta={"exit_queue_lo": 0}, layout_path=LP)


def _roll(pol, n=21):
    z = np.zeros((1024,), np.float32)
    return np.array([pol.act(z)[0] for _ in range(n)])


def test_fork_prefix_bitwise_then_diverge():
    kw = _kw()
    a = _roll(make_policy("fork@static_nearest+rule+8", **kw))
    b = _roll(make_policy("fork@static_nearest+conc@4+8", **kw))
    assert np.array_equal(a[:8], b[:8])
    assert not np.array_equal(a[8:], b[8:])


def test_fork_self_continuation_equals_pure_arm():
    kw = _kw()
    s = _roll(make_policy("fork@static_nearest+static_nearest+4", **kw))
    p = _roll(make_policy("static_nearest", **kw))
    assert np.array_equal(s, p)


def test_fork_bad_spec_raises():
    kw = _kw()
    with pytest.raises(ValueError):
        make_policy("fork@static_nearest+rule", **kw)          # 缺 t0
    with pytest.raises(ValueError):
        make_policy("fork@static_nearest+rule+0", **kw)        # t0 必须 > 0
