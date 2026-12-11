"""wm_counterfactual 的纯函数测试。"""
import numpy as np

from station_rl.wm_counterfactual import spearman


def test_perfect_and_reversed():
    assert abs(spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1.0) < 1e-12
    assert abs(spearman([1, 2, 3, 4], [40, 30, 20, 10]) + 1.0) < 1e-12


def test_monotone_but_nonlinear_is_still_one():
    """秩相关不看幅度 —— 这正是排序判据要的性质。"""
    assert abs(spearman([1, 2, 3, 4], [1, 10, 1000, 1e6]) - 1.0) < 1e-12


def test_ties_use_average_rank():
    """并列必须取平均秩,否则同分会被稳定排序偷偷排成一个假顺序。"""
    r = spearman([1, 1, 2, 2], [5, 5, 9, 9])
    assert abs(r - 1.0) < 1e-12
    r2 = spearman([1, 1, 1, 1], [1, 2, 3, 4])
    assert np.isnan(r2)          # 一侧全并列 -> 无定义,不能返回 0 假装无关


def test_matches_hand_computed():
    """手算:x=[1,2,3] 秩 [0,1,2];y=[2,3,1] 秩 [1,2,0] -> d=[-1,-1,2],Σd²=6。
    rho = 1 - 6·6/(3·8) = -0.5。(第一版我把 Σd² 写成 4,函数才是对的。)"""
    assert abs(spearman([1, 2, 3], [2, 3, 1]) - (-0.5)) < 1e-12


def test_too_few_points_is_nan():
    assert np.isnan(spearman([1], [2]))


def test_mmrv_zero_when_ranking_perfect():
    from station_rl.wm_counterfactual import mmrv
    assert mmrv([1, 2, 3, 4], [10, 20, 30, 40]) == 0.0


def test_mmrv_penalises_large_gap_inversions_more():
    """把差距大的一对排反,MMRV 必须更高 —— 这正是它与 Spearman 的区别。"""
    from station_rl.wm_counterfactual import mmrv
    # 真值 [0, 1, 100];模型把最好的 100 排到最差
    big = mmrv([3, 2, 1], [0, 1, 100])
    # 只把相邻的 0 和 1 排反
    small = mmrv([2, 1, 3], [0, 1, 100])
    assert big > small, (big, small)


def test_mmrv_is_scale_free():
    from station_rl.wm_counterfactual import mmrv
    a = mmrv([3, 1, 2], [0, 1, 100])
    b = mmrv([3, 1, 2], [0, 10, 1000])
    assert abs(a - b) < 1e-9


def test_mmrv_handles_degenerate_truth():
    from station_rl.wm_counterfactual import mmrv
    import numpy as np
    assert mmrv([1, 2, 3], [5, 5, 5]) == 0.0
    assert np.isnan(mmrv([1], [1]))
