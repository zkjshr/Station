"""wm_crowd_retention 的单元测试 —— 不依赖 npz。"""
import numpy as np

from station_rl.wm_crowd_retention import within_group_ratio


def test_identical_within_group_gives_zero():
    """组内完全相同 -> 组内方差 0。基本正确性。"""
    M = np.array([[1.0, 2.0], [1.0, 2.0], [5.0, 9.0], [5.0, 9.0]])
    g = np.array(["a", "a", "b", "b"])
    w, tot = within_group_ratio(M, g)
    assert w == 0.0
    assert tot > 0.0


def test_singleton_groups_give_zero_within_but_are_not_evidence():
    """每组只有 1 个样本 -> 组内方差恒为 0。

    这不是「信息被丢掉」而是「没有对照」。调用方必须自己保证组内 >= 2，
    否则会把无对照读成完美保留（反过来读成完全丢失）。
    """
    M = np.random.RandomState(0).randn(4, 3)
    w, _ = within_group_ratio(M, np.arange(4))
    assert w == 0.0


def test_all_variance_within_group_when_group_means_equal():
    """组均值全相同 -> 组内方差 == 总方差，比例 1.0(信息全部保留)。"""
    base = np.array([[-1.0], [1.0]])
    M = np.vstack([base, base, base])
    g = np.array([0, 0, 1, 1, 2, 2])
    w, tot = within_group_ratio(M, g)
    assert abs(w / tot - 1.0) < 1e-12


def test_hand_computed_ratio():
    """手算：一维，组内 ±1，组均值 0 和 10。
    组内方差 = 1；总方差 = 1 + 25 = 26。
    """
    M = np.array([[-1.0], [1.0], [9.0], [11.0]])
    g = np.array([0, 0, 1, 1])
    w, tot = within_group_ratio(M, g)
    assert abs(w - 1.0) < 1e-12
    assert abs(tot - 26.0) < 1e-12


def test_unbalanced_groups_use_group_size_weighting():
    """组大小不等时按样本(而非按组)平均 —— 大组不能被小组等权拉走。"""
    M = np.array([[0.0], [0.0], [0.0], [-1.0], [1.0]])
    g = np.array([0, 0, 0, 1, 1])
    w, _ = within_group_ratio(M, g)
    assert abs(w - (0 + 0 + 0 + 1 + 1) / 5.0) < 1e-12
