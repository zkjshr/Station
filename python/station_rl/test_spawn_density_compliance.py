"""出生密度合规校验的单元测试。"""
import numpy as np
import pytest

from station_rl.spawn_density_compliance import (DENSITY_NORM, check_compliance,
                                                 peak_density)


def _fake_raster(dens_peak: float, pop_fraction: float = 0.6,
                 shape=(22, 15, 39)) -> np.ndarray:
    """造一个峰值密度为 dens_peak 的 t0 栅格(份额口径 /5)。"""
    r = np.zeros(shape, np.float32)
    nz, nx = shape[1], shape[2]
    n_cells = int(nz * nx * pop_fraction)
    flat_idx = np.linspace(0, nz * nx - 1, max(n_cells, 1)).astype(int)
    per_cell = dens_peak / DENSITY_NORM
    r[0].put(flat_idx, per_cell)
    r[4] = 1.0   # 全部可走
    return r


def test_peak_density_reads_normalized_field():
    r = _fake_raster(4.0)
    assert peak_density(r, 160.0, 60.0) == pytest.approx(4.0, abs=0.1)


def test_compliance_passes_physical_density():
    d = np.zeros((3, 22, 15, 39), np.float32)
    for i in range(3):
        d[i] = _fake_raster(3.0)
    np.savez("/tmp/_compliance_ok.npz", cells_raster=d,
             cells_static_grid=np.array([[32, 12, 5, -80, -30, 160.0, 60.0]]))
    out = check_compliance("/tmp/_compliance_ok.npz", 1000)
    assert out["ok"] is True and out["peak"] <= 4.0


def test_compliance_rejects_stack_overflow():
    d = np.zeros((3, 22, 15, 39), np.float32)
    for i in range(3):
        d[i] = _fake_raster(37.8)   # kimicode 5000 人的实测违规值
    np.savez("/tmp/_compliance_bad.npz", cells_raster=d,
             cells_static_grid=np.array([[32, 12, 5, -80, -30, 160.0, 60.0]]))
    out = check_compliance("/tmp/_compliance_bad.npz", 5000)
    assert out["ok"] is False and out["peak"] > 5.0
