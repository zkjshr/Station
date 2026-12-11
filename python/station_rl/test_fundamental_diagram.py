"""基本图工具的测试 —— 判据本身必须先被验证。"""
import numpy as np

from station_rl.fundamental_diagram import (Q_MAX_BAND, RHO_TRANSITION,
                                            curve_peak, fundamental_diagram,
                                            sfpe_speed, verdict, weidmann_speed)


def test_reference_curves_are_monotone_decreasing():
    r = np.linspace(0.2, 5.0, 50)
    for fn in (weidmann_speed, sfpe_speed):
        v = np.asarray(fn(r))
        assert np.all(np.diff(v) <= 1e-9), "参考曲线必须单调不增"


def test_reference_peaks_land_in_empirical_band():
    """两条参考关系隐含的 q_max 必须落在经验带内,且 ρ_c 接近 Zhang 2011 的相变点。

    这一条同时充当"我记的系数没写错"的自检:若系数抄错,峰值会跑出带外。
    """
    for fn in (weidmann_speed, sfpe_speed):
        q, rc = curve_peak(fn)
        assert Q_MAX_BAND[0] <= q <= Q_MAX_BAND[1], "q_max=%.2f 不在 %s" % (q, Q_MAX_BAND)
        assert abs(rc - RHO_TRANSITION) < 0.5, "ρ_c=%.2f 偏离相变点 %.1f" % (rc, RHO_TRANSITION)


def test_weidmann_free_speed_at_low_density():
    assert abs(float(weidmann_speed(0.1)) - 1.34) < 0.02


def test_verdict_rejects_increasing_speed():
    """速度随密度上升(我们修复前的病态)必须被判不通过。"""
    rows = [{"lo": 0, "hi": 1, "n": 100, "rho": r, "v": 1.3 + 0.1 * i, "v_std": 0,
             "q": r * (1.3 + 0.1 * i), "v_weid": float(weidmann_speed(r)),
             "v_sfpe": float(sfpe_speed(r))}
            for i, r in enumerate([0.3, 0.7, 1.1, 1.5])]
    vd = verdict(rows)
    assert vd["ok"] is False
    assert vd["monotone_rank_corr"] > 0.5, "速度上升时秩相关应为正"


def test_verdict_accepts_weidmann_like_curve():
    """若仿真恰好复现 Weidmann,判据必须通过 —— 否则判据本身太严。"""
    rows = []
    for r in (0.3, 0.7, 1.1, 1.5, 2.0, 3.0):
        v = float(weidmann_speed(r))
        rows.append({"lo": r, "hi": r + .1, "n": 100, "rho": r, "v": v, "v_std": 0,
                     "q": r * v, "v_weid": v, "v_sfpe": float(sfpe_speed(r))})
    vd = verdict(rows)
    assert vd["ok"] is True, vd


def test_fundamental_diagram_bins_and_reports_reference():
    rng = np.random.RandomState(0)
    rho = rng.uniform(0.2, 3.0, 4000)
    v = np.asarray(weidmann_speed(rho)) + rng.normal(0, 0.02, 4000)
    s = np.stack([rho, v, rho * 25], 1)
    rows = fundamental_diagram(s)
    assert len(rows) >= 5
    for r in rows:
        assert abs(r["v"] - r["v_weid"]) < 0.08, r


def test_qmax_criterion_only_applies_when_peak_sampled():
    """峰值区未采到时,不能因 q_max 偏低而判不通过(截断效应)。"""
    rows = []
    for r in (0.3, 0.6, 0.9, 1.3):          # 上界 1.3 < ρ_c≈1.75
        v = float(weidmann_speed(r))
        rows.append({"lo": r, "hi": r + .1, "n": 100, "rho": r, "v": v, "v_std": 0,
                     "q": r * v, "v_weid": v, "v_sfpe": float(sfpe_speed(r))})
    vd = verdict(rows, rho_hi_sampled=1.4)
    assert vd["peak_region_sampled"] is False
    assert vd["q_max"] < Q_MAX_BAND[0]      # 确实偏低
    assert vd["ok"] is True, "峰值未采到时不应因 q_max 判不通过"


def test_qmax_criterion_applies_when_peak_sampled():
    """采到峰值区却 q_max 明显偏低 -> 必须判不通过。"""
    rows = []
    for r in (0.3, 0.9, 1.8, 2.6):
        v = float(weidmann_speed(r)) * 0.5   # 整体慢一半 -> q_max 也减半
        rows.append({"lo": r, "hi": r + .1, "n": 100, "rho": r, "v": v, "v_std": 0,
                     "q": r * v, "v_weid": float(weidmann_speed(r)),
                     "v_sfpe": float(sfpe_speed(r))})
    vd = verdict(rows, rho_hi_sampled=2.7)
    assert vd["peak_region_sampled"] is True
    assert vd["ok"] is False


def test_coverage_uses_bin_mean_density_not_upper_edge():
    """分箱上界跨过 ρ_c 但均值没到时,不算采到峰值(否则 q_max 判据会误伤)。"""
    rows = [{"lo": 1.3, "hi": 1.8, "n": 100, "rho": 1.42, "v": 0.77, "v_std": 0,
             "q": 1.09, "v_weid": float(weidmann_speed(1.42)),
             "v_sfpe": float(sfpe_speed(1.42))},
            {"lo": 0.2, "hi": 0.5, "n": 100, "rho": 0.3, "v": 1.25, "v_std": 0,
             "q": 0.375, "v_weid": float(weidmann_speed(0.3)),
             "v_sfpe": float(sfpe_speed(0.3))},
            {"lo": 0.5, "hi": 1.3, "n": 100, "rho": 0.9, "v": 1.0, "v_std": 0,
             "q": 0.9, "v_weid": float(weidmann_speed(0.9)),
             "v_sfpe": float(sfpe_speed(0.9))}]
    vd = verdict(rows)
    assert vd["peak_region_sampled"] is False, "按均值 1.42 < 1.60 不该算采到峰值"


def test_verdict_returns_all_keys_even_when_bins_insufficient():
    """分箱不足时也必须返回完整键集 —— 缺键会在画图/汇总处以 KeyError 炸掉,
    且报错位置离真正原因很远。"""
    vd = verdict([])
    for k in ("monotone_rank_corr", "q_max", "rho_c",
              "mean_abs_dev_vs_weidmann", "peak_region_sampled"):
        assert k in vd, k
    assert vd["ok"] is False
