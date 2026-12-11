import importlib
import json

import pytest


def _module():
    try:
        return importlib.import_module("station_rl.mainline_metrics")
    except ImportError as exc:
        pytest.fail(f"缺少主线统计模块: {exc}")


def test_seed_stats_uses_five_seed_t_interval():
    mm = _module()

    result = mm.seed_stats([0, 1, 2, 3, 4])

    assert result["n"] == 5
    assert result["mean"] == pytest.approx(2.0)
    assert result["median"] == pytest.approx(2.0)
    assert result["sd"] == pytest.approx(2.5 ** 0.5)
    half = 2.7764451051977987 * (2.5 ** 0.5) / (5 ** 0.5)
    assert result["ci95"] == [pytest.approx(2 - half), pytest.approx(2 + half)]


def test_seed_stats_rejects_missing_seed_and_nonfinite_values():
    mm = _module()
    with pytest.raises(ValueError, match="种子"):
        mm.seed_stats([0, 1, 2, 3])
    with pytest.raises(ValueError, match="有限"):
        mm.seed_stats([0, 1, 2, 3, float("nan")])


def _write_metrics(root, seed, cell="train", h_star=0, flags=None, cells=None):
    path = root / f"wm_m4_s{seed}"
    path.mkdir(parents=True)
    metrics = {
        "h_star": h_star, "inv_acc": 0.5, "action_sensitivity": 0.01,
        "value_mse": 0.2, "value_var": 0.4,
    }
    payload = {
        "flags": flags or {"dens_recon": False, "exit_head": False},
        "per_cell": {name: metrics for name in (cells or (cell,))},
    }
    (path / "metrics.json").write_text(json.dumps(payload))


def test_aggregate_models_preserves_seed_values_and_failures(tmp_path):
    mm = _module()
    for i, seed in enumerate((0, 5, 17, 42, 888)):
        _write_metrics(tmp_path, seed, h_star=i)

    result = mm.aggregate_models(tmp_path, "wm_m4_s")

    assert result["seeds"] == [0, 5, 17, 42, 888]
    assert result["per_cell"]["train"]["h_star"] == [0, 1, 2, 3, 4]
    assert result["per_cell"]["train"]["h_star_stats"]["median"] == 2
    assert result["per_cell"]["train"]["inv_acc_stats"]["mean"] == pytest.approx(0.5)
    assert len(result["failures"]) == 5


def test_aggregate_rejects_independent_mesh_case(tmp_path):
    mm = _module()
    for seed in (0, 5, 17, 42, 888):
        _write_metrics(tmp_path, seed, cell="hongqiao")

    with pytest.raises(ValueError, match="独立案例"):
        mm.aggregate_models(tmp_path, "wm_m4_s")


def test_aggregate_rejects_mixed_model_configuration(tmp_path):
    mm = _module()
    for seed in (0, 5, 17, 42, 888):
        _write_metrics(tmp_path, seed,
                       flags={"dens_recon": seed == 42, "exit_head": False})

    with pytest.raises(ValueError, match="配置"):
        mm.aggregate_models(tmp_path, "wm_m4_s")


def _add_rollout(root, seed, scale, with_exit, cell="train"):
    path = root / f"wm_m4_s{seed}" / "metrics.json"
    payload = json.loads(path.read_text())
    metrics = payload["per_cell"][cell]
    metrics["per_h"] = [
        {"h": h, "cum_mse": 0.1 * scale * h, "cum_var": 0.4,
         "ok": True, "alpha": 0.5, "noise_floor": 0.1}
        for h in (1, 2)
    ]
    if with_exit:
        payload["flags"] = {"dens_recon": 1.0, "exit_head": 1.0}
        metrics["h_star_exit"] = scale
        metrics["exit_rho_final"] = 0.1 * scale
        metrics["exit_per_h"] = [
            {"h": h, "cum_mse": 0.1 * scale * h, "cum_var": 0.4,
             "ok": True, "alpha": 0.5, "noise_floor": 0.1,
             "cum_r2": 1.0 - 0.25 * scale * h,
             "rho_all": 0.1 * scale, "rho_layout": 0.2 * scale}
            for h in (1, 2)
        ]
    path.write_text(json.dumps(payload))


def test_aggregate_models_includes_multistep_error_intervals(tmp_path):
    mm = _module()
    for i, seed in enumerate((0, 5, 17, 42, 888)):
        _write_metrics(tmp_path, seed)
        _add_rollout(tmp_path, seed, scale=i + 1, with_exit=False)

    result = mm.aggregate_models(tmp_path, "wm_m4_s")

    rows = result["per_cell"]["train"]["reward_per_h"]
    assert [row["h"] for row in rows] == [1, 2]
    assert rows[0]["relative_mse"] == pytest.approx([0.25, 0.5, 0.75, 1.0, 1.25])
    assert rows[0]["relative_mse_stats"]["mean"] == pytest.approx(0.75)
    assert rows[0]["cum_mse_stats"]["median"] == pytest.approx(0.3)
    assert rows[0]["cum_var"] == pytest.approx([0.4] * 5)


def test_aggregate_models_includes_exit_readout_intervals(tmp_path):
    mm = _module()
    for i, seed in enumerate((0, 5, 17, 42, 888)):
        _write_metrics(tmp_path, seed)
        _add_rollout(tmp_path, seed, scale=i + 1, with_exit=True)

    result = mm.aggregate_models(tmp_path, "wm_m4_s")["per_cell"]["train"]

    assert result["h_star_exit"] == [1, 2, 3, 4, 5]
    assert result["h_star_exit_stats"]["median"] == 3
    assert result["exit_rho_final_stats"]["mean"] == pytest.approx(0.3)
    assert result["exit_per_h"][0]["rho_all_stats"]["mean"] == pytest.approx(0.3)
    assert result["exit_per_h"][0]["relative_mse_stats"]["mean"] == pytest.approx(0.75)


def test_aggregate_rejects_partial_multistep_evidence(tmp_path):
    mm = _module()
    for i, seed in enumerate((0, 5, 17, 42, 888)):
        _write_metrics(tmp_path, seed)
        if seed != 42:
            _add_rollout(tmp_path, seed, scale=i + 1, with_exit=False)

    with pytest.raises(ValueError, match="多步"):
        mm.aggregate_models(tmp_path, "wm_m4_s")


def test_conservative_cell_metrics_recomputes_gate_preserving_errors(tmp_path):
    mm = _module()
    _write_metrics(tmp_path, 0)
    _add_rollout(tmp_path, 0, scale=1, with_exit=True)
    payload = json.loads((tmp_path / "wm_m4_s0" / "metrics.json").read_text())
    cell = payload["per_cell"]["train"]
    cell["per_h"][0]["cum_mse"] = 0.05
    cell["exit_per_h"][0]["cum_mse"] = 0.05

    result = mm.conservative_cell_metrics(cell)

    assert result["h_star"] == 1
    assert result["h_star_exit"] == 1
    assert result["per_h"][0]["ok"] is True
    assert result["per_h"][1]["ok"] is False
    assert result["per_h"][0]["noise_floor"] is None
    assert result["per_h"][1]["cum_mse"] == pytest.approx(0.2)
    assert cell["h_star"] == 0


def test_conservative_cell_metrics_rejects_relaxed_alpha(tmp_path):
    mm = _module()
    _write_metrics(tmp_path, 0)
    _add_rollout(tmp_path, 0, scale=1, with_exit=True)
    payload = json.loads((tmp_path / "wm_m4_s0" / "metrics.json").read_text())

    with pytest.raises(ValueError, match="0.25|保守"):
        mm.conservative_cell_metrics(payload["per_cell"]["train"], alpha=0.5)
