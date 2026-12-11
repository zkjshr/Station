import pytest
import torch

from station_rl import train_cell_wm as tw
from station_rl import wm_ensemble as we
from station_rl.cell_world_model import CellWorldModel
from station_rl.test_cumulative_gate import _fake_data, _patched
from station_rl.wm_ensemble import cumulative_exit_ensemble_metrics


def _patched_ensemble(monkeypatch, view):
    _patched(monkeypatch, view)
    monkeypatch.setattr(we, "_CellsView",
                        lambda data, graph_cache=False, geo=False: view)


def test_exit_ensemble_averages_rollouts_before_gate(monkeypatch):
    data, view = _fake_data(n_ep=4, T=8, with_exits=True)
    data["npz"]["cells_exits"][..., 5] = 2.0
    _patched_ensemble(monkeypatch, view)
    models = [CellWorldModel(z_dim=16, c_dim=16, exit_head=True) for _ in range(2)]
    for model, throughput in zip(models, (1.0, 3.0)):
        def constant_decode(z, h_nodes, ctx_batch, value=throughput):
            pred = torch.zeros((*ctx_batch["exit_mask"].shape, 2))
            pred[..., 1] = value
            return pred
        monkeypatch.setattr(model, "decode_exits", constant_decode)

    out = cumulative_exit_ensemble_metrics(
        models, data, k=3, n_windows=2, seed=0, alpha=0.25,
        return_predictions=True)

    assert out["h_star"] == 3
    assert [row["cum_mse"] for row in out["per_h"]] == pytest.approx([0.0, 0.0, 0.0])
    for h, (pred, true) in enumerate(zip(out["pred_cum"], out["true_cum"]), start=1):
        assert pred.shape == (8,) and true.shape == (8,)
        assert pred == pytest.approx([8.0 * h] * 8)
        assert true == pytest.approx([8.0 * h] * 8)


def test_singleton_ensemble_matches_standard_exit_metrics(monkeypatch):
    data, view = _fake_data(n_ep=6, T=10, with_exits=True, seed=4)
    _patched_ensemble(monkeypatch, view)
    torch.manual_seed(7)
    model = CellWorldModel(z_dim=16, c_dim=16, exit_head=True)
    kwargs = dict(k=4, n_rows=0, n_windows=2, seed=11, alpha=0.25,
                  graph_cache=True)

    expected = tw.cumulative_metrics(model, data, **kwargs)["exit"]
    actual = cumulative_exit_ensemble_metrics([model], data, **kwargs)

    assert actual["h_star"] == expected["h_star"]
    assert actual["alpha"] == expected["alpha"]
    for actual_row, expected_row in zip(actual["per_h"], expected["per_h"]):
        for key in ("h", "cum_mse", "cum_var", "cum_bias", "ok", "alpha",
                    "noise_floor", "cum_r2", "rho_all", "rho_layout"):
            assert actual_row[key] == pytest.approx(expected_row[key], nan_ok=True)
