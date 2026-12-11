"""wm_field_evolution 纯函数的单元测试(不碰 ckpt / npz)。"""
import numpy as np

from station_rl.wm_field_evolution import (_pooled_r2, _scatter_to_grid,
                                           field_mass)


def test_scatter_places_values_at_grid_coords():
    vals = np.array([1.0, 2.0, 3.0])
    giz = np.array([0, 1, 2]); gix = np.array([1, 0, 2])
    cmask = np.array([1.0, 1.0, 1.0])
    g = _scatter_to_grid(vals, giz, gix, cmask, nz=3, nx=3)
    assert g[0, 1] == 1.0 and g[1, 0] == 2.0 and g[2, 2] == 3.0


def test_scatter_non_cell_positions_are_nan():
    """非单元节点(出口/牌/填充)不得写进网格 —— 它们的位置列是「最近单元」,
    写进去会覆盖真单元值。"""
    vals = np.array([5.0, 9.0])
    giz = np.array([0, 0]); gix = np.array([0, 0])
    cmask = np.array([1.0, 0.0])          # 第二个是出口节点,坐标与单元重合
    g = _scatter_to_grid(vals, giz, gix, cmask, nz=2, nx=2)
    assert g[0, 0] == 5.0
    assert np.isnan(g[0, 1]) and np.isnan(g[1, 0]) and np.isnan(g[1, 1])


def test_scatter_ignores_out_of_range_coords():
    vals = np.array([1.0, 2.0])
    giz = np.array([0, 99]); gix = np.array([0, 0])
    g = _scatter_to_grid(vals, giz, gix, np.ones(2), nz=1, nx=1)
    assert g[0, 0] == 1.0


def test_pooled_r2_matches_masked_r2_semantics():
    from station_rl.wm_dyn_probe import masked_r2
    rng = np.random.default_rng(0)
    t = rng.random((4, 5)); p = t + 0.1 * rng.standard_normal(t.shape)
    m = (rng.random(t.shape) > 0.3).astype(float)
    assert abs(_pooled_r2(p, t, m) - masked_r2(p, t, m)) < 1e-12


def test_pooled_r2_zero_variance_is_nan_not_zero():
    t = np.ones(4); m = np.ones(4)
    assert np.isnan(_pooled_r2(t, t, m))


def test_field_mass_ignores_nan_and_scales_with_walkable():
    dens = np.full((1, 2, 2, 2), 2.0)     # (R=1, T=2, nz=2, nx=2), 2 ped/m²
    dens[0, :, 1, 1] = np.nan             # 非单元位
    walk = np.ones((1, 2, 2)); walk[0, 0, 0] = 0.5
    m = field_mass(dens, walk, cell=5.0)
    # 每步:(2×0.5 + 2 + 2) × 25 = 125;NaN 位不计
    assert np.allclose(m[0], [125.0, 125.0])
