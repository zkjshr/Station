"""累积回报口径的 H* 单测(无 Godot、无真实数据:用合成 cells 造一份 npz 视图)。

验的是设计文档 §9.2/§9.3 那次修订本身:H* 必须按累积回报定义、必须是从 h=1
起的**连续**前缀、单步 reward 头的权重已降为辅助。
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from station_rl import train_cell_wm as tw
from station_rl.cell_world_model import CellWorldModel
from station_rl.sfpe_baseline import truth_evac as sfpe_truth_evac
from station_rl.test_cell_state import make_cells
from station_rl.wm_field_evolution import layout_metrics


def _fake_data(n_ep=6, T=12, ne=4, n_signs=3, seed=0, with_exits=False):
    """绕开 npz:直接构造 load_cells_data 的返回结构 + 一个假 _CellsView。"""
    rng = np.random.default_rng(seed)
    cells = [[make_cells(nx=3, nz=3, ne=ne, n_signs=n_signs)
              for _ in range(T)] for _ in range(n_ep)]
    npz = {}
    if with_exits:
        # cells_exits [N,T,E,6]:[x, z, width, queue_frac, evac_frac, throughput]
        npz["cells_exits"] = rng.random((n_ep, T, ne, 6)).astype(np.float32)
    data = {
        "sel": list(range(n_ep)), "layout_idx": np.zeros(n_ep, np.int64),
        "T_use": T,
        "actions": rng.integers(0, ne, size=(n_ep, T, n_signs)).astype(np.int64),
        "rewards": torch.as_tensor(
            rng.normal(size=(n_ep, T)).astype(np.float32)),
        "dones": torch.zeros(n_ep, T),
        "reward_scale": 1.0, "npz": npz, "meta": {},
    }

    class _View:
        def __call__(self, row, t):
            return cells[row][min(t, T - 1)]

        def graph(self, row, t, geo=False):
            return self(row, t)

    return data, _View()


def _patched(monkeypatch, view):
    monkeypatch.setattr(tw, "_CellsView",
                        lambda data, graph_cache=False, geo=False: view)


def test_lambdas_demote_single_step_reward():
    """§9.2:累积量(value)是主信号,单步 reward 降为辅助。"""
    assert tw.LAMBDAS["v"] > tw.LAMBDAS["r"]
    assert tw.LAMBDAS["r"] <= 0.1


def test_macro_time_unit_matches_design():
    """§9.1:宏步 = 3 × 2 sim-s = 6 s;k=10 = 60 sim-s = 半个 episode(120 s)。"""
    assert tw.MACRO_ACTION_REPEAT == 3
    assert tw.DEFAULT_K == 10
    assert tw.DEFAULT_K * tw.MACRO_ACTION_REPEAT * 2 == 60


def test_cumulative_metrics_shape_and_horizon(monkeypatch):
    data, view = _fake_data()
    _patched(monkeypatch, view)
    wm = CellWorldModel(z_dim=16, c_dim=16)
    out = tw.cumulative_metrics(wm, data, k=5, n_rows=4, n_windows=2)
    assert [r["h"] for r in out["per_h"]] == [1, 2, 3, 4, 5]
    assert 0 <= out["h_star"] <= 5
    assert out["value_var"] >= 0.0


def test_cumulative_metrics_graph_cache_preserves_results(monkeypatch):
    data, view = _fake_data()
    _patched(monkeypatch, view)
    wm = CellWorldModel(z_dim=16, c_dim=16)
    expected = tw.cumulative_metrics(wm, data, k=5, n_rows=4, n_windows=2, seed=7)
    try:
        actual = tw.cumulative_metrics(wm, data, k=5, n_rows=4, n_windows=2,
                                       seed=7, graph_cache=True)
    except TypeError as exc:
        raise AssertionError("cumulative_metrics 尚无 graph_cache 开关") from exc
    assert actual == expected


def test_stage0_metrics_graph_cache_preserves_results(monkeypatch):
    data, view = _fake_data()
    _patched(monkeypatch, view)
    wm = CellWorldModel(z_dim=16, c_dim=16)
    expected = tw.stage0_metrics(wm, data, k=5, n_rows=4, n_windows=2, seed=7)
    try:
        actual = tw.stage0_metrics(wm, data, k=5, n_rows=4, n_windows=2,
                                   seed=7, graph_cache=True)
    except TypeError as exc:
        raise AssertionError("stage0_metrics 尚无 graph_cache 开关") from exc
    assert actual == expected


def test_h_star_is_a_contiguous_prefix(monkeypatch):
    """中间掉出去之后即便后面又通过,也不能计入 —— horizon 是契约上界。"""
    data, view = _fake_data()
    _patched(monkeypatch, view)
    wm = CellWorldModel(z_dim=16, c_dim=16)
    out = tw.cumulative_metrics(wm, data, k=5, n_rows=4, n_windows=2)
    oks = [r["ok"] for r in out["per_h"]]
    assert out["h_star"] == len(list(__import__("itertools").takewhile(bool, oks)))


def test_cumulative_error_is_measured_on_sums_not_single_steps(monkeypatch):
    """h=1 的 cum_mse 就是单步误差;h 增大时比较对象必须是累积量的方差。

    合成奖励是 iid 标准正态,所以真实累积回报的方差应随 h 近似线性增长 ——
    若实现里错拿单步方差当分母,这个关系就不成立。
    """
    data, view = _fake_data(n_ep=8, T=14, seed=3)
    _patched(monkeypatch, view)
    wm = CellWorldModel(z_dim=16, c_dim=16)
    out = tw.cumulative_metrics(wm, data, k=6, n_rows=8, n_windows=3, alpha=0.1)
    var1 = out["per_h"][0]["cum_var"]
    var6 = out["per_h"][5]["cum_var"]
    assert var6 > 2.0 * var1, f"累积方差未随 h 增长:{var1} -> {var6}"


def test_alpha_is_relative_not_absolute(monkeypatch):
    """alpha 放宽必然使 h_star 单调不减(相对阈值的定义性质)。"""
    data, view = _fake_data(seed=1)
    _patched(monkeypatch, view)
    wm = CellWorldModel(z_dim=16, c_dim=16)
    torch.manual_seed(0)
    lo = tw.cumulative_metrics(wm, data, k=5, n_rows=4, n_windows=2, alpha=1e-6)
    hi = tw.cumulative_metrics(wm, data, k=5, n_rows=4, n_windows=2, alpha=1e6)
    assert lo["h_star"] == 0 and hi["h_star"] == 5


def test_exit_scalar_alpha_overrides_noise_floor(monkeypatch):
    data, view = _fake_data(n_ep=6, T=12, with_exits=True)
    data["groups"] = np.array(["same"] * 6)
    _patched(monkeypatch, view)
    wm = CellWorldModel(z_dim=16, c_dim=16, exit_head=True)

    out = tw.cumulative_metrics(wm, data, k=5, n_rows=0, n_windows=1,
                                alpha=0.125)

    assert [row["alpha"] for row in out["exit"]["per_h"]] == [0.125] * 5
    assert any(row["noise_floor"] and row["noise_floor"] > 0
               for row in out["exit"]["per_h"])


def test_exit_channel_absent_without_head_or_npz(monkeypatch):
    """没开 exit_head(或 npz 没有 cells_exits)时不能出现 exit 段 ——
    旧配置的报告行为逐位不变。"""
    data, view = _fake_data(with_exits=True)
    _patched(monkeypatch, view)
    wm = CellWorldModel(z_dim=16, c_dim=16)          # exit_head=False
    out = tw.cumulative_metrics(wm, data, k=5, n_rows=4, n_windows=2)
    assert "exit" not in out


def test_exit_channel_present_and_contiguous(monkeypatch):
    """exit_head + cells_exits 齐备时:exit 段出现,h_star_exit 仍是连续前缀,
    per_h 带 MSE/R²/秩相关三件套。"""
    data, view = _fake_data(n_ep=10, T=12, with_exits=True, seed=2)
    _patched(monkeypatch, view)
    wm = CellWorldModel(z_dim=16, c_dim=16, exit_head=True)
    torch.manual_seed(0)
    out = tw.cumulative_metrics(wm, data, k=5, n_rows=8, n_windows=2)
    assert "exit" in out
    ex = out["exit"]
    assert [r["h"] for r in ex["per_h"]] == [1, 2, 3, 4, 5]
    oks = [r["ok"] for r in ex["per_h"]]
    assert ex["h_star"] == len(list(__import__("itertools").takewhile(bool, oks)))
    for r in ex["per_h"]:
        assert -1.0 <= r["rho_all"] <= 1.0
        assert r["cum_var"] >= 0.0


# ---- B8 exit_var P99 截断(2026-09-06) ---------------------------------------

def test_exit_var_clip_monotone():
    """截断方差随 P 递减不增,且 P=100 等价不截断;无 npz 环境时跳过。"""
    import numpy as np
    import os
    p = "runs/rooms_v2cal/data_all.npz"
    if not os.path.exists(p):
        import pytest
        pytest.skip("无本地数据")
    from station_rl.train_cell_wm import load_cells_data, exit_target_var
    d = load_cells_data(p, k=15)
    raw = exit_target_var(d, k=15, clip_p=None)[1]
    c90 = exit_target_var(d, k=15, clip_p=90.0)[1]
    c99 = exit_target_var(d, k=15, clip_p=99.0)[1]
    c100 = exit_target_var(d, k=15, clip_p=100.0)[1]
    assert c90 <= c99 <= c100 + 1e-15
    assert abs(c100 - raw) < 1e-15 * max(1.0, raw)
    assert 0 < c90


def test_observation_action_groups_require_same_visible_start_and_action():
    d = {
        "cells_raster": np.zeros((4, 3, 2, 2), dtype=np.float32),
        "cells_exits": np.zeros((4, 3, 1, 6), dtype=np.float32),
        "cells_signs": np.zeros((4, 3, 1, 4), dtype=np.float32),
        "actions": np.zeros((4, 3, 1), dtype=np.int64),
        "replica_group_per_episode": np.array(["a", "b", "c", "d"]),
    }
    d["cells_raster"][1, 1, 0, 0] = 9.0
    d["actions"][2, 0, 0] = 1
    d["cells_raster"][3, 0, 0, 0] = 1.0
    cells = {key: value for key, value in d.items() if key.startswith("cells_")}

    groups = tw.observation_action_groups(
        cells, d["actions"], [0, 1, 2, 3], t0=0, k=3)
    later = tw.observation_action_groups(
        cells, d["actions"], [0, 1, 2, 3], t0=1, k=2)

    assert groups[0] == groups[1]
    assert groups[0] != groups[2]
    assert groups[0] != groups[3]
    assert later[0] != later[1]


def _strict_window_data(data, unique_states=False):
    n_ep, T = data["actions"].shape[:2]
    data["actions"][:] = 0
    raster = np.zeros((n_ep, T, 1, 1), dtype=np.float32)
    if unique_states:
        raster[:, :, 0, 0] = np.arange(n_ep)[:, None]
    else:
        raster[2:, :, 0, 0] = 1.0
    data["npz"]["cells_raster"] = raster
    data["noise_actions"] = data["actions"]
    data["noise_contexts"] = np.array(["train|layout"] * n_ep)
    data["noise_protocol"] = "aligned_observation_action"
    return data


def test_aligned_noise_uses_actual_evaluation_windows(monkeypatch):
    data, view = _fake_data(n_ep=4, T=12, seed=3)
    data = _strict_window_data(data)
    _patched(monkeypatch, view)
    wm = CellWorldModel(z_dim=16, c_dim=16)
    seed, k, n_windows = 19, 4, 2
    rng = np.random.default_rng(seed)
    starts = [int(rng.integers(0, data["T_use"] - k)) for _ in range(n_windows)]
    rewards = data["rewards"].numpy()
    cumulative = np.concatenate([
        np.cumsum(rewards[:, t0:t0 + k], axis=1) for t0 in starts
    ])
    groups = np.array(["a", "a", "b", "b"])
    expected, _ = tw.noise_floor(cumulative, np.tile(groups, n_windows))

    out = tw.cumulative_metrics(wm, data, k=k, n_windows=n_windows, seed=seed)

    assert out["noise_protocol"] == "aligned_observation_action"
    assert out["noise_window_starts"] == starts
    assert out["noise_window_rows"] == [4, 4]
    assert [r["noise_floor"] for r in out["per_h"]] == pytest.approx(expected)
    assert [r["alpha"] for r in out["per_h"]] == pytest.approx(
        np.maximum(0.25, 2.0 * expected))


def test_aligned_noise_rejects_singleton_groups(monkeypatch):
    data, view = _fake_data(n_ep=4, T=12, seed=3)
    data = _strict_window_data(data, unique_states=True)
    _patched(monkeypatch, view)
    wm = CellWorldModel(z_dim=16, c_dim=16)

    with pytest.raises(ValueError, match="重复副本"):
        tw.cumulative_metrics(wm, data, k=4, n_windows=2, seed=19)


def test_strict_loader_keeps_same_named_layouts_distinct(tmp_path):
    T = 4
    np.savez(tmp_path / "data.npz",
             cells_raster=np.zeros((2, T, 1, 1), dtype=np.float32),
             length=np.array([T, T]), layout_idx=np.array([0, 1]),
             rewards=np.zeros((2, T), dtype=np.float32),
             actions=np.zeros((2, T, 1), dtype=np.int64),
             dones=np.zeros((2, T), dtype=np.float32),
             arm_per_episode=np.array(["static_nearest"] * 2),
             layout_file_per_episode=np.array(["layout.json"] * 2),
             cell_per_episode=np.array(["train"] * 2))
    (tmp_path / "data.meta.json").write_text(
        '{"layouts": ["/a/layout.json", "/b/layout.json"]}')

    data = tw.load_cells_data(str(tmp_path / "data.npz"), k=1,
                              noise_protocol=tw.NOISE_PROTOCOL_V1)

    assert data["noise_contexts"][0] != data["noise_contexts"][1]


def test_loader_preserves_npz_scale_per_episode_after_selection(tmp_path):
    T = 4
    np.savez(tmp_path / "data.npz",
             cells_raster=np.zeros((3, T, 1, 1), dtype=np.float32),
             length=np.array([T, T, T]), layout_idx=np.array([0, 1, 0]),
             rewards=np.zeros((3, T), dtype=np.float32),
             actions=np.zeros((3, T, 1), dtype=np.int64),
             dones=np.zeros((3, T), dtype=np.float32),
             scale_per_ep=np.array([-0.6931472, 0.0, 1.3862944], dtype=np.float32))
    (tmp_path / "data.meta.json").write_text(
        '{"layouts": ["/a/layout.json", "/b/layout.json"],'
        ' "config": {"max_pedestrians": 1}, "cell": "train"}')

    data = tw.load_cells_data(str(tmp_path / "data.npz"), k=2,
                              layout_filter={0})

    assert data["sel"] == [0, 2]
    assert data["scale_per_ep"] == pytest.approx([-0.6931472, 1.3862944])


def test_exit_truth_uses_next_macro_step(monkeypatch):
    data, view = _fake_data(n_ep=4, T=12, with_exits=True)
    T = data["T_use"]
    data["npz"]["cells_exits"][..., 5] = np.arange(T)[None, :, None]
    _patched(monkeypatch, view)
    wm = CellWorldModel(z_dim=16, c_dim=16, exit_head=True)
    monkeypatch.setattr(wm, "decode_exits", lambda z, h, cb: torch.zeros(
        (*cb["exit_mask"].shape, 2)))
    seed, k = 5, 3
    t0 = int(np.random.default_rng(seed).integers(0, data["T_use"] - k))
    truth = tw.episode_exit_throughput(data)
    expected = np.cumsum(truth[:, t0 + 1:t0 + k + 1], axis=1)

    out = tw.cumulative_metrics(wm, data, k=k, n_windows=1, seed=seed)

    assert out["exit"]["per_h"][0]["cum_mse"] == pytest.approx(
        float((expected[:, 0] ** 2).mean()))
    assert out["exit"]["per_h"][-1]["cum_mse"] == pytest.approx(
        float((expected[:, -1] ** 2).mean()))
    assert out["exit"]["per_h"][0]["cum_bias"] == pytest.approx(
        float(-expected[:, 0].mean()))
    assert out["exit"]["per_h"][-1]["cum_bias"] == pytest.approx(
        float(-expected[:, -1].mean()))


def test_cf_batch_exit_truth_uses_next_macro_step():
    data, view = _fake_data(n_ep=2, T=12)
    throughput = np.array([np.arange(12), 2 * np.arange(12)], dtype=float)

    _, _, diffs = tw.make_cf_batch(view, data, [[0, 1]], throughput,
                                   np.random.default_rng(0), t0=0, k=3, n_pairs=1)

    assert abs(diffs[0]) == pytest.approx(6.0)


def test_sfpe_truth_uses_next_macro_step():
    class View:
        def __call__(self, row, t):
            return {"exits": np.array([[0, 0, 0, 0, 0, t]], dtype=float)}

    assert sfpe_truth_evac(View(), 0, 3, 1000.0) == pytest.approx(6000.0)


def test_layout_metrics_excludes_unstepped_exit_readout():
    pred = {
        "dens": np.full((3, 2, 1, 1), 10.0),
        "speed": np.full((3, 2, 1, 1), np.nan),
        "exits": np.zeros((3, 2, 1, 2)),
    }
    truth = {
        "dens": pred["dens"].copy(),
        "speed": np.zeros((3, 2, 1, 1)),
        "walk": np.ones((3, 1, 1)),
        "exits": np.zeros((3, 2, 1, 6)),
        "gp": {"cell": 1.0},
    }
    pred["exits"][:, 0, 0, 1] = [100.0, 200.0, 300.0]
    pred["exits"][:, 1, 0, 1] = [10.0, 20.0, 30.0]
    truth["exits"][:, 1, 0, 4] = [0.01, 0.02, 0.03]
    pred["dens"][:, 0, 0, 0] = [20.0, 30.0, 40.0]
    truth["dens"][:, 0, 0, 0] = [20.0, 30.0, 40.0]

    out = layout_metrics(pred, truth, horizon=1, max_ped=1000.0, hs=(1,))

    assert out["evac_rel_dev_med"] == pytest.approx(0.0)
    assert out["mass_resid_med"] == pytest.approx(0.0)
    assert out["evac_corr"] == pytest.approx(1.0)
