# python/station_rl/test_probe_policy.py
import numpy as np
from station_rl.collect_data import ProbePolicy, _make_policy

def test_block_constant_then_single_sign_flip():
    pol = ProbePolicy(n_agents=3, n_actions=4, block=5, seed=0)
    a0, _, _ = pol.act(None)
    for _ in range(4):  # 块内恒定
        a, _, _ = pol.act(None)
        assert np.array_equal(a, a0)
    a1, _, _ = pol.act(None)  # 第 5 步(块边界)恰好翻转一个 sign
    assert (a1 != a0).sum() == 1

def test_flip_guaranteed_to_change_and_cycles():
    pol = ProbePolicy(n_agents=2, n_actions=3, block=2, seed=1)
    prev, _, _ = pol.act(None)
    flipped = []
    for _ in range(6):
        a, _, _ = pol.act(None)
        diff = np.nonzero(a != prev)[0]
        if len(diff):
            flipped.append(int(diff[0]))
        prev = a
    assert len(flipped) == 3 and flipped[0] != flipped[1]  # 轮转不同 sign

def test_make_policy_wires_probe():
    pol = _make_policy("probe", obs_size=28, n_agents=2, n_actions=4, seed=0)
    assert isinstance(pol, ProbePolicy)
    a, logp, v = pol.act(None)
    assert a.shape == (2,) and a.dtype == np.int64 and logp.shape == (2,)
