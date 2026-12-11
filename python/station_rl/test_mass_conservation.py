"""质量守恒探针(wm_mass_conservation)的纯函数单测 + CLI 冒烟。

量具本身必须先被校准(教训 1 的精神:先验证测量,再测量模型):
- field_mass 的单位换算(归一化密度 × 5 × 格面积)
- conservation_err 的对称性与零点
- _episode_n 在 burst 假设下恢复常数
"""
import numpy as np

from station_rl.wm_mass_conservation import (conservation_err, field_mass,
                                             _episode_n)


def test_field_mass_unit_roundtrip():
    # 1000 人均匀铺在 40 格(每格 25 m²) -> ρ=1 人/m² -> 归一化 0.2
    dens = np.full(40, 0.2, np.float32)
    assert abs(field_mass(dens, 25.0) - 1000.0) < 1e-3   # float32 的 0.2


def test_field_mass_empty_is_zero():
    assert field_mass(np.zeros(7), 25.0) == 0.0


def test_conservation_err_zero_when_balanced():
    assert conservation_err(700.0, 300.0, 1000.0) == 0.0


def test_conservation_err_relative_and_symmetric():
    e1 = conservation_err(800.0, 300.0, 1000.0)     # +100 -> 0.1
    e2 = conservation_err(600.0, 300.0, 1000.0)     # -100 -> 0.1
    assert abs(e1 - 0.1) < 1e-9 and abs(e2 - 0.1) < 1e-9


def test_episode_n_recovers_constant_under_burst():
    mass = [1000.0, 700.0, 400.0, 100.0]
    cum = [0.0, 300.0, 600.0, 900.0]
    assert abs(_episode_n(mass, cum) - 1000.0) < 1e-9


def test_episode_n_median_robust_to_one_bad_step():
    mass = [1000.0, 700.0, 400.0, 7777.0]
    cum = [0.0, 300.0, 600.0, 900.0]               # 最后一帧读坏了
    assert abs(_episode_n(mass, cum) - 1000.0) < 1e-9


def test_cli_help_smoke():
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "-m",
                        "station_rl.wm_mass_conservation", "--help"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "--max-rows" in r.stdout
