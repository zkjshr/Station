import importlib

import numpy as np
import pytest


def _module():
    try:
        return importlib.import_module("station_rl.mainline_counterfactual")
    except ImportError as exc:
        pytest.fail(f"缺少主线反事实模块: {exc}")


def test_direction_metrics_handles_match_and_indeterminate():
    mc = _module()
    assert mc.direction_metrics(10, 20, 30, 50)["direction_match"] is True
    assert mc.direction_metrics(10, 5, 30, 40)["direction_match"] is False
    assert mc.direction_metrics(10, 20, 49.000002443790436, 48.99999871850014)["status"] == "indeterminate"
    assert mc.direction_metrics(10, 20, 30, 30)["status"] == "indeterminate"
    with pytest.raises(ValueError, match="有限"):
        mc.direction_metrics(float("nan"), 20, 30, 50)


def _fixture(tmp_path, mismatched=False):
    path = tmp_path / "episodes.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    raster = np.zeros((2, 1, 1, 1, 1), np.float16)
    if mismatched:
        raster[1, 0, 0, 0, 0] = 1
    exits = np.zeros((2, 10, 16, 6), np.float32)
    exits[0, 1:9, 0, 5] = 0.06
    exits[0, 9, 0, 5] = 0.20
    exits[1, 1:9, 0, 5] = 0.10
    exits[1, 9, 0, 5] = 0.30
    np.savez(path,
             length=np.array([9, 9]), layout_idx=np.zeros(2, np.int64),
             layout_file_per_episode=np.array(["layout_v2.json", "layout_v2.json"]),
             arm_per_episode=np.array(["conc@2", "conc@6"]),
             replica_group_per_episode=np.array(["0|0|0", "0|0|0"]),
             replica_idx_per_episode=np.zeros(2, np.int64),
             cells_raster=raster, cells_exits=exits,
             cells_signs=np.zeros((2, 10, 12, 4), np.float32),
             cells_static_grid=np.zeros((1, 7)), cells_static_connect=np.zeros((1, 4)),
             cells_static_exit_mask=np.ones((1, 16)), cells_static_sign_mask=np.ones((1, 40)),
             actions=np.stack([np.full((9, 3), 2), np.full((9, 3), 6)]))
    return path


def _patch(mc, path):
    with np.load(path, allow_pickle=True) as raw:
        cached = {k: raw[k] for k in ("cells_raster", "cells_exits")}
    data = {"sel": [0, 1], "layout_idx": np.zeros(2, np.int64),
            "actions": np.stack([np.full((9, 3), 2), np.full((9, 3), 6)]),
            "T_use": 9, "npz_path": str(path), "meta": {}, "npz": cached}
    mc.load_cells_data = lambda path, k: data
    mc.build_cf_groups = lambda data: [[0, 1]]
    mc._cells = lambda raw, i, t, li=0: {"stub": True}
    mc.imagine = lambda wm, c0, actions, horizon, geo=False, readout="throughput": (
        float(actions[0, 0]) / 100.0, None, None)


def test_evaluate_accepts_only_same_initial_state_and_reports_direction(monkeypatch, tmp_path):
    mc = _module()
    path = _fixture(tmp_path)
    _patch(mc, path)
    monkeypatch.setattr(mc, "load_cells_data", mc.load_cells_data)
    monkeypatch.setattr(mc, "build_cf_groups", mc.build_cf_groups)
    monkeypatch.setattr(mc, "_cells", mc._cells)
    monkeypatch.setattr(mc, "imagine", mc.imagine)

    result = mc.evaluate_npz(object(), str(path), horizon=9)

    row = result["pairs"][0]
    assert row["pair"] == "conc@2::conc@6"
    assert row["pred_a"] == pytest.approx(20)
    assert row["pred_b"] == pytest.approx(60)
    assert row["truth_a"] == pytest.approx(680)
    assert row["truth_b"] == pytest.approx(1100)
    assert row["direction_match"] is True
    assert row["horizon"] == 9
    assert row["initial_state_equal"] is True
    assert row["replica_key"].endswith("layout_v2.json|0|0")


def test_evaluate_rejects_mismatched_initial_state(monkeypatch, tmp_path):
    mc = _module()
    path = _fixture(tmp_path, mismatched=True)
    _patch(mc, path)
    monkeypatch.setattr(mc, "load_cells_data", mc.load_cells_data)
    monkeypatch.setattr(mc, "build_cf_groups", mc.build_cf_groups)
    monkeypatch.setattr(mc, "_cells", mc._cells)
    monkeypatch.setattr(mc, "imagine", mc.imagine)

    with pytest.raises(ValueError, match="初始状态"):
        mc.evaluate_npz(object(), str(path), horizon=9)


def test_evaluate_uses_cached_raster_instead_of_reloading_each_episode(monkeypatch, tmp_path):
    mc = _module()
    path = _fixture(tmp_path)
    _patch(mc, path)
    raw = np.load(path, allow_pickle=True)

    class ForbiddenRaster:
        files = raw.files

        def __getitem__(self, key):
            if key == "cells_raster":
                raise AssertionError("不应逐 episode 解压 cells_raster")
            return raw[key]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            raw.close()

    monkeypatch.setattr(mc.np, "load", lambda path, allow_pickle=True: ForbiddenRaster())
    monkeypatch.setattr(mc, "load_cells_data", mc.load_cells_data)
    monkeypatch.setattr(mc, "build_cf_groups", mc.build_cf_groups)
    monkeypatch.setattr(mc, "_cells", mc._cells)
    monkeypatch.setattr(mc, "imagine", mc.imagine)

    result = mc.evaluate_npz(object(), str(path), horizon=9)
    assert result["pairs"][0]["direction_match"] is True


def test_evaluate_npzs_pairs_arms_from_different_files(monkeypatch, tmp_path):
    mc = _module()
    path_a = _fixture(tmp_path / "a")
    path_b = _fixture(tmp_path / "b")
    _patch(mc, path_a)
    _patch(mc, path_b)
    monkeypatch.setattr(mc, "load_cells_data", mc.load_cells_data)
    monkeypatch.setattr(mc, "_cells", mc._cells)
    monkeypatch.setattr(mc, "imagine", mc.imagine)

    result = mc.evaluate_npzs(object(), [str(path_a), str(path_b)], horizon=9)

    assert len(result["pairs"]) == 1
    row = result["pairs"][0]
    assert row["pair"] == "conc@2::conc@6"
    assert row["truth_a"] == pytest.approx(680)
    assert row["truth_b"] == pytest.approx(1100)


def test_evaluate_npzs_prefers_distinct_layouts(monkeypatch, tmp_path):
    mc = _module()
    path_a = _fixture(tmp_path / "a")
    path_b = _fixture(tmp_path / "b")
    path_c = _fixture(tmp_path / "c")
    with np.load(path_b, allow_pickle=True) as raw:
        arrays = dict(raw)
    arrays["replica_group_per_episode"] = np.array(["0|0|1", "0|0|1"])
    np.savez(path_b, **arrays)
    with np.load(path_c, allow_pickle=True) as raw:
        arrays = dict(raw)
    arrays["layout_file_per_episode"] = np.array(["layout_v3.json", "layout_v3.json"])
    np.savez(path_c, **arrays)
    _patch(mc, path_a)
    _patch(mc, path_b)
    _patch(mc, path_c)
    monkeypatch.setattr(mc, "load_cells_data", mc.load_cells_data)
    monkeypatch.setattr(mc, "_cells", mc._cells)
    monkeypatch.setattr(mc, "imagine", mc.imagine)

    result = mc.evaluate_npzs(object(), [str(path_a), str(path_b), str(path_c)],
                              horizon=9, max_groups_per_pair=3)

    assert len(result["pairs"]) == 2
    assert {row["layout"] for row in result["pairs"]} == {"layout_v2.json", "layout_v3.json"}


def _aggregate_fixture(match):
    return {"source_npz": ["train.npz", "P.npz"],
            "pairs": [{"pair": "conc@2::conc@6", "layout": "layout_v2.json",
                       "e": 0, "replica": 0, "direction_match": match,
                       "horizon": 9, "initial_state_equal": True,
                       "replica_key": "train.npz|P.npz|layout_v2.json|0|0",
                       "delta_pred": 10.0, "delta_true": 20.0,
                       "status": "indeterminate" if match is None else "match"}]}


def test_aggregate_seed_results_uses_only_determinate_pairs():
    mc = _module()
    results = {s: _aggregate_fixture(match)
               for s, match in zip((0, 5, 17, 42, 888),
                                   (True, True, True, True, None))}

    result = mc.aggregate_seed_results(results)

    row = result["pairs"][0]
    assert row["n_valid"] == 4
    assert row["direction_match_stats"]["mean"] == pytest.approx(1.0)
    assert row["indeterminate"] == 1
    assert row["delta_true_stats"]["mean"] == pytest.approx(20.0)
    assert row["horizon"] == 9
    assert row["initial_state_equal"] is True
    assert row["replica_key"] == "train.npz|P.npz|layout_v2.json|0|0"
    assert result["sources"] == ["P.npz", "train.npz"]


def test_aggregate_seed_results_rejects_pair_identity_mismatch():
    mc = _module()
    results = {s: _aggregate_fixture(True) for s in (0, 5, 17, 42, 888)}
    results[42]["pairs"][0]["replica"] = 99

    with pytest.raises(ValueError, match="配对"):
        mc.aggregate_seed_results(results)


def test_aggregate_seed_results_rejects_inconsistent_replica_identity():
    mc = _module()
    results = {s: _aggregate_fixture(True) for s in (0, 5, 17, 42, 888)}
    results[17]["pairs"][0]["replica_key"] = "other.npz|P.npz|layout_v2.json|0|0"

    with pytest.raises(ValueError, match="replica 身份"):
        mc.aggregate_seed_results(results)
    results[17]["pairs"][0]["replica_key"] = "train.npz|P.npz|layout_v2.json|0|0"
    results[888]["pairs"][0]["horizon"] = 6
    with pytest.raises(ValueError, match="视界"):
        mc.aggregate_seed_results(results)


def test_aggregate_seed_results_requires_replica_identity():
    mc = _module()
    results = {s: _aggregate_fixture(True) for s in (0, 5, 17, 42, 888)}
    del results[5]["pairs"][0]["replica_key"]

    with pytest.raises(ValueError, match="replica 身份|视界"):
        mc.aggregate_seed_results(results)
