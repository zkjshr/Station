"""有效秩与打乱动作消融的测试。"""
import numpy as np

from station_rl.wm_repr_diag import participation_ratio, rankme


def test_rank_one_gives_effective_rank_one():
    """全部方差集中在一个方向 -> 有效秩 ≈ 1(维度坍缩的极端)。"""
    rng = np.random.RandomState(0)
    d = rng.randn(200, 1) @ rng.randn(1, 16)
    assert abs(rankme(d) - 1.0) < 0.05
    assert abs(participation_ratio(d) - 1.0) < 0.05


def test_isotropic_gives_near_full_rank():
    rng = np.random.RandomState(0)
    d = rng.randn(2000, 16)
    assert rankme(d) > 14.0, rankme(d)
    assert participation_ratio(d) > 14.0


def test_rank_decreases_with_anisotropy():
    """逐步把方差压到少数方向,有效秩必须单调下降 —— 否则这个量测不出坍缩。"""
    rng = np.random.RandomState(0)
    base = rng.randn(2000, 16)
    prev = 1e9
    for decay in (1.0, 0.6, 0.3, 0.1):
        scale = decay ** np.arange(16)
        r = rankme(base * scale)
        assert r < prev, "decay=%.1f 时有效秩没下降" % decay
        prev = r


def test_scale_invariance():
    """整体缩放不改变有效秩(它只看方差的**分布**形状)。"""
    rng = np.random.RandomState(1)
    d = rng.randn(500, 8) * np.array([3, 1, 1, 1, 1, 1, 1, 1])
    assert abs(rankme(d) - rankme(d * 100.0)) < 1e-6


def test_degenerate_inputs_are_safe():
    assert np.isnan(rankme(np.zeros((1, 4))))
    assert rankme(np.zeros((10, 4))) == 1.0
