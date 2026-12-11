# python/station_rl/test_stage2_ranking.py
from station_rl.validate_wm import _spearman, _rank_spearman

def test_spearman_perfect_and_reversed():
    assert _spearman([1, 2, 3], [10, 20, 30]) == 1.0
    assert _spearman([1, 2, 3], [30, 20, 10]) == -1.0

def test_spearman_too_few_points_none():
    assert _spearman([1], [2]) is None
    assert _spearman([], []) is None

def test_spearman_ties_average_rank():
    # x 并列:rank = (1+2)/2=1.5 each;y 单调 → 强正相关但有并列折损
    # (与 scipy 一致: 1.5/sqrt(3) ≈ 0.866,非 1.0 — 修正 brief 中 >0.9 的阈值)
    assert _spearman([1, 1, 3], [5, 6, 7]) > 0.8

def test_rank_spearman_three_policies():
    per = {"random": {"real": 100.0, "imag": 90.0},
           "probe": {"real": 200.0, "imag": 180.0},
           "mappo_z": {"real": 300.0, "imag": 400.0}}
    out = _rank_spearman(per)
    assert out["spearman"] == 1.0
    assert out["per_policy"]["mappo_z"]["real"] == 300.0

def test_rank_spearman_single_policy_none():
    out = _rank_spearman({"random": {"real": 1.0, "imag": 2.0}})
    assert out["spearman"] is None


def test_gae_adapter_wraps_non_mappo_policy():
    # imagine_collect needs gamma/lam + compute_gae; random/probe lack them.
    import numpy as np
    from station_rl.validate_wm import _GaeAdapter
    from station_rl.collect_data import RandomPolicy
    from station_rl.mappo import MAPPO
    pol = _GaeAdapter(RandomPolicy(2, 3, seed=0))
    a, lp, v = pol.act(np.zeros(8))
    assert a.shape == (2,)
    pol.gamma, pol.lam = 0.99, 0.95  # imagine_collect sets these on the wrapper
    m = MAPPO(obs_size=4, n_agents=2, n_actions=3, seed=0)
    r, v_, d = [1.0, 0.5, 0.0], [0.1, 0.2, 0.3], [0.0, 0.0, 1.0]
    adv_a, ret_a = pol.compute_gae(r, v_, d, 0.0)
    adv_m, ret_m = m.compute_gae(r, v_, d, 0.0)
    assert np.allclose(adv_a, adv_m) and np.allclose(ret_a, ret_m)
