"""wm_fd_reproduction 的量具单测(在线分箱 + 判读复用)。"""
import numpy as np

from station_rl.wm_fd_reproduction import ARMS, BandErr, BinAcc, RHO_MIN


def test_binacc_counts_and_means():
    acc = BinAcc([0.2, 0.4, 0.6, 0.9])
    acc.add(np.full(25, 0.3), np.full(25, 1.0))
    acc.add(np.full(25, 0.3), np.full(25, 1.2))
    acc.add(np.full(20, 0.5), np.full(20, 0.8))
    rws = {x["lo"]: x for x in acc.rows()}
    assert rws[0.2]["n"] == 50 and abs(rws[0.2]["v"] - 1.1) < 1e-9
    assert rws[0.4]["n"] == 20


def test_binacc_drops_empty_cells():
    acc = BinAcc([0.2, 5.0])
    acc.add(np.array([0.0] * 30 + [0.01] * 30 + [2.0] * 30),
            np.array([0.0] * 30 + [9.9] * 30 + [0.5] * 30))
    rws = acc.rows()
    assert len(rws) == 1 and rws[0]["n"] == 30    # 只有占用格进入


def test_binacc_matches_offline_binning():
    rng = np.random.RandomState(0)
    rho = rng.uniform(0.0, 5.0, 5000)
    v = np.clip(1.5 - 0.25 * rho, 0.05, None)
    acc = BinAcc([0.2, 0.4, 0.6, 0.9, 1.3, 1.8, 2.5, 3.5, 5.0])
    acc.add(rho, v)
    # 分两半喂,与一次喂同分布(在线累加正确性)
    acc2 = BinAcc([0.2, 0.4, 0.6, 0.9, 1.3, 1.8, 2.5, 3.5, 5.0])
    acc2.add(rho[:2500], v[:2500])
    acc2.add(rho[2500:], v[2500:])
    for r1, r2 in zip(acc.rows(), acc2.rows()):
        assert r1["n"] == r2["n"] and abs(r1["v"] - r2["v"]) < 1e-9


def test_arms_complete_and_disjoint_from_helpers():
    assert set(ARMS) == {"truth", "roll", "frozen", "Ok", "persist"}
    assert 0.0 < RHO_MIN < 0.2


def test_banderr_binning_by_truth_makes_arms_comparable():
    """分箱按真值 ρ:预测再烂,同一批真值样本落在同一个箱。"""
    be = BandErr([0.2, 2.0, 5.0])
    rho_t = np.concatenate([np.full(30, 1.0), np.full(30, 3.0)])
    d_t = np.full(60, 0.5)
    d_p = np.zeros(60)                      # 全零预测(最差之一)
    be.add(rho_t, d_t, d_p, d_t, d_p)
    rws = be.rows()
    assert len(rws) == 2
    assert rws[0]["n"] == 30 and rws[1]["n"] == 30
    assert all(np.isfinite(x["dens_nmse"]) for x in rws)


def test_banderr_perfect_prediction_gives_zero_nmse_when_variance_exists():
    be = BandErr([0.2, 5.0])
    rng = np.random.RandomState(1)
    d = rng.uniform(0.2, 1.0, 200)
    be.add(np.full(200, 2.0), d, d.copy(), d, d.copy())
    assert be.rows()[0]["dens_nmse"] < 1e-12


def test_banderr_worse_prediction_higher_nmse():
    be = BandErr([0.2, 5.0])
    rng = np.random.RandomState(2)
    d = rng.uniform(0.2, 1.0, 200)
    be.add(np.full(200, 2.0), d, d + 0.5, d, d + 0.5)
    assert be.rows()[0]["dens_nmse"] > 1.0        # 比猜均值还差


def test_cli_help_smoke():
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "-m", "station_rl.wm_fd_reproduction",
                        "--help"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "--kin-recon" not in r.stdout  # 训练flag不在此
