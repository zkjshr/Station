"""wm_dyn_probe.masked_r2 的单元测试。"""
import numpy as np

from station_rl.wm_dyn_probe import masked_r2


def test_perfect_prediction_is_one():
    t = np.array([[1.0, 2.0, 3.0]]); m = np.ones_like(t)
    assert abs(masked_r2(t.copy(), t, m) - 1.0) < 1e-12


def test_mean_prediction_is_zero():
    t = np.array([[1.0, 2.0, 3.0]]); m = np.ones_like(t)
    p = np.full_like(t, t.mean())
    assert abs(masked_r2(p, t, m)) < 1e-12


def test_masked_out_entries_cannot_affect_result():
    """掩码外的值(出口/牌节点、填充位)随便改,结果必须一模一样。

    这才是这个函数要保证的不变量。此前我写成「含填充会让 R² 虚高」——方向取决于
    预测值,构造的例子里其实是被拉低,断言本身就是错的。
    """
    t = np.array([[1.0, 2.0, 0.0, 0.0]])
    m = np.array([[1.0, 1.0, 0.0, 0.0]])
    p = np.array([[1.2, 1.9, 7.0, -3.0]])
    r1 = masked_r2(p, t, m)
    p2 = p.copy(); p2[0, 2:] = 999.0
    t2 = t.copy(); t2[0, 2:] = -42.0
    assert abs(masked_r2(p2, t2, m) - r1) < 1e-12


def test_all_masked_out_returns_nan():
    t = np.zeros((1, 3)); m = np.zeros((1, 3))
    assert np.isnan(masked_r2(t, t, m))
