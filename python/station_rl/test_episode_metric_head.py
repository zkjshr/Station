import numpy as np
import pytest
import torch

from station_rl.episode_metric_head import (EpisodeMetricHead, episode_targets,
                                            metric_loss)


def _data(reached=True, fractions=False):
    exits = np.zeros((1, 201, 16, 6), dtype=np.float32)
    scale = 500.0 if fractions else 1.0
    exits[0, 5:, :2, 4] = 0.45 if reached else 0.4
    exits[0, 10:, :2, 4] = 0.499 if reached else 0.4
    exits[0, 5:, :2, 3] = 40.0 / scale
    exits[0, 15:, :2, 3] = 0.0
    exits[0, 12:, :2, 5] = 9999.0
    return {"cells_exits": exits, "length": np.array([10]),
            "layout_idx": np.array([0]),
            "cells_static_exit_mask": np.array([[1, 1] + [0] * 14])}


def test_episode_targets_respects_length_scale_and_censoring():
    targets = episode_targets(_data(reached=False), 0, max_ped=500, horizon_macros=150)
    assert targets["t90_macro"] == 151
    assert targets["t90_censored"] is True
    assert targets["max_queue_frac"] == 0.08
    assert targets["final_frac"] == pytest.approx(0.8)

    reached = episode_targets(_data(reached=True), 0, max_ped=500,
                                horizon_macros=150)
    assert reached["t90_censored"] is False
    assert reached["max_queue_frac"] == 0.08
    assert reached["final_frac"] == pytest.approx(0.998)

    fractional = episode_targets(_data(reached=False, fractions=True), 0, max_ped=500,
                                 horizon_macros=150, values_are_fractions=True)
    assert fractional["final_frac"] == pytest.approx(0.8)


def test_episode_targets_computes_reached_metrics_before_padding():
    data = _data(reached=True)
    data["length"] = np.array([6])
    targets = episode_targets(data, 0, max_ped=500)
    assert targets["t90_macro"] == 5
    assert targets["t90_censored"] is False
    assert targets["max_queue_frac"] == 0.08
    assert targets["final_frac"] == pytest.approx(0.9)


def test_metric_head_ranges_and_censored_t90_is_excluded_from_mse():
    torch.manual_seed(0)
    head = EpisodeMetricHead(input_dim=129)
    outputs = head(torch.randn(2, 129))
    assert outputs["t90"].shape == (2,)
    assert (outputs["t90"] >= 0).all()
    assert ((outputs["max_queue"] >= 0) & (outputs["max_queue"] <= 1)).all()
    assert ((outputs["final"] >= 0) & (outputs["final"] <= 1)).all()
    target = {"t90": torch.tensor([150.0, 150.0]),
              "max_queue": torch.tensor([0.2, 0.3]),
              "final": torch.tensor([0.8, 0.9]),
              "censored": torch.tensor([1.0, 1.0])}
    first = metric_loss(outputs, target)
    target["t90"] = torch.tensor([999.0, 999.0])
    second = metric_loss(outputs, target)
    assert torch.allclose(first["loss"], second["loss"])
    assert torch.allclose(first["t90_mse"], torch.zeros(()))


def test_metric_artifact_roundtrip_and_source_allowlist(tmp_path):
    from station_rl.episode_metric_head import (load_metric_artifact,
                                                save_metric_artifact)
    head = EpisodeMetricHead(input_dim=129)
    path = tmp_path / "head.pt"
    save_metric_artifact(head, path, source_wm_sha256="a" * 64,
                         train_data_sha256="b" * 64,
                         train_sources=["merged_zs4_aug"],
                         protocol={"version": 1})
    loaded, metadata = load_metric_artifact(path)
    assert torch.equal(loaded.trunk[0].weight, head.trunk[0].weight)
    assert metadata["source_wm_sha256"] == "a" * 64
    with pytest.raises(ValueError, match="测试数据"):
        save_metric_artifact(head, tmp_path / "bad.pt",
                             source_wm_sha256="a" * 64,
                             train_data_sha256="b" * 64,
                             train_sources=["sign_content_comparison"],
                             protocol={"version": 1})


def test_episode_head_prediction_preserves_physical_units():
    from station_rl.episode_metric_head import episode_head_prediction
    head = EpisodeMetricHead(input_dim=129)
    with torch.no_grad():
        head.trunk[0].weight.zero_()
        head.trunk[0].bias.zero_()
        head.trunk[2].weight.zero_()
        head.trunk[2].bias.zero_()
        head.readout.weight.zero_()
        head.readout.bias.copy_(torch.tensor([1.0, 0.0, 0.0, -10.0]))
    prediction = episode_head_prediction(head, torch.zeros(129), max_ped=500,
                                         horizon_macros=150)
    assert prediction["time_to_90"] == 8
    assert prediction["reached_90"] is True
    assert prediction["max_queue_people"] == 250.0
    assert prediction["final_people"] == 250.0


def test_companion_summary_does_not_mutate_raw_records():
    from station_rl.wm_abm_fidelity import companion_summaries
    truth = {"time_to_90": 60, "reached_90": True,
             "max_queue_people": 10.0, "final_people": 450.0}
    raw_pred = {"time_to_90": ">900s", "reached_90": False,
                "max_queue_people": 0.0, "final_people": 0.0}
    head_pred = {"time_to_90": 60, "reached_90": True,
                 "max_queue_people": 10.0, "final_people": 450.0}
    other_pred = {"time_to_90": 120, "reached_90": True,
                  "max_queue_people": 20.0, "final_people": 400.0}
    records = []
    for index in range(5):
        records.append({
            "scenario": "uniform", "seed": 0, "arm": f"arm_{index}",
            "pred": raw_pred, "truth": truth,
            "episode_head_pred": head_pred if index == 0 else other_pred,
            "diagnostics": {},
        })
    original = records[0]["pred"].copy()
    result = companion_summaries(records, ["uniform"])
    assert records[0]["pred"] == original
    assert "episode_head_assessment" in result
    assert result["episode_head_overall"] is not None


def test_feature_cache_materializes_each_npz_array_once(tmp_path, monkeypatch):
    from tools.train_episode_metric_head import build_cache
    source = tmp_path / "source.npz"
    source.write_bytes(b"test")
    arrays = {"length": np.array([2]), "layout_idx": np.array([0]),
              "scale_per_ep": np.array([0.0])}
    reads = {key: 0 for key in arrays}

    class FakeNpz:
        files = list(arrays)

        def __getitem__(self, key):
            reads[key] += 1
            return arrays[key]

    class Context:
        def __enter__(self):
            return FakeNpz()

        def __exit__(self, *args):
            return False

    monkeypatch.setattr("tools.train_episode_metric_head.np.load",
                        lambda *args, **kwargs: Context())
    monkeypatch.setattr("tools.train_episode_metric_head.episode_feature",
                        lambda *args: (np.zeros(129, dtype=np.float32),
                                       {"t90_macro": 1, "t90_censored": False,
                                        "max_queue_frac": 0.1, "final_frac": 0.9}))
    build_cache(None, source, tmp_path / "cache.pt", horizon=1,
                values_are_fractions=False, require_long=False, label="test")
    assert reads == {key: 1 for key in arrays}


def test_raw_p500_diagnostic_includes_t90_and_censor_baseline():
    from tools.train_episode_metric_head import summarize_raw_predictions
    rows = [
        ({"time_to_90": 60, "reached_90": True,
          "max_queue_people": 10.0, "final_people": 450.0},
         {"t90_macro": 10, "t90_censored": False,
          "max_queue_frac": 0.02, "final_frac": 0.9}),
        ({"time_to_90": ">900s", "reached_90": False,
          "max_queue_people": 20.0, "final_people": 400.0},
         {"t90_macro": 151, "t90_censored": True,
          "max_queue_frac": 0.04, "final_frac": 0.8}),
    ]
    result = summarize_raw_predictions(rows)
    assert result["t90_macro_rmse"] == 0.0
    assert result["censor_accuracy"] == 1.0
    assert result["observed_t90_n"] == 1


def test_epoch_permutation_uses_cpu_generator_before_device_transfer(monkeypatch):
    from tools.train_episode_metric_head import epoch_permutation
    seen = {}

    def fake_randperm(n, generator=None, device=None):
        seen["device"] = device
        return torch.arange(n)

    monkeypatch.setattr("tools.train_episode_metric_head.torch.randperm", fake_randperm)
    result = epoch_permutation(4, torch.Generator(), "cpu")
    assert seen["device"] == "cpu"
    assert result.tolist() == [0, 1, 2, 3]


def test_affine_calibration_recovers_monotone_mapping():
    from station_rl.episode_metric_head import fit_affine_calibration
    calibration = fit_affine_calibration(
        np.array([0.0, 1.0, 2.0]), np.array([1.0, 3.0, 5.0]))
    assert calibration["scale"] == pytest.approx(2.0)
    assert calibration["bias"] == pytest.approx(1.0)


def test_metric_artifact_preserves_optional_calibration(tmp_path):
    from station_rl.episode_metric_head import (load_metric_artifact,
                                                save_metric_artifact)
    head = EpisodeMetricHead(input_dim=129)
    calibration = {"t90": {"scale": 2.0, "bias": 1.0}}
    path = tmp_path / "calibrated.pt"
    save_metric_artifact(head, path, source_wm_sha256="a" * 64,
                         train_data_sha256="b" * 64,
                         train_sources=["merged"], protocol={"version": 1},
                         calibration=calibration)
    _, metadata = load_metric_artifact(path)
    assert metadata["calibration"] == calibration


def test_calibration_selection_keeps_only_p_improved_outputs():
    from tools.calibrate_episode_metric_head import select_calibration_on_p
    full = {"t90": {"scale": 1.1, "bias": -2.0},
            "max_queue": {"scale": 0.9, "bias": 0.1},
            "protocol": "test"}
    selected = select_calibration_on_p(
        {"t90_macro_rmse": 10.0, "queue_relative_mae": 0.4},
        {"t90_macro_rmse": 8.0, "queue_relative_mae": 0.5}, full)
    assert "t90" in selected
    assert "max_queue" not in selected


def test_metric_loss_queue_weight_only_scales_queue_component():
    outputs = {"t90": torch.tensor([10.0]),
               "max_queue": torch.tensor([0.4]),
               "final": torch.tensor([0.8]),
               "censor_logit": torch.tensor([0.0])}
    targets = {"t90": torch.tensor([10.0]),
               "max_queue": torch.tensor([0.2]),
               "final": torch.tensor([0.8]),
               "censored": torch.tensor([0.0])}
    base = metric_loss(outputs, targets)
    weighted = metric_loss(outputs, targets, queue_weight=4.0)
    assert torch.allclose(weighted["loss"] - base["loss"],
                          3.0 * base["queue_mse"])
    assert torch.allclose(weighted["t90_mse"], base["t90_mse"])


def test_episode_head_prediction_uses_scenario_queue_calibration():
    from station_rl.episode_metric_head import episode_head_prediction
    head = EpisodeMetricHead(input_dim=129)
    with torch.no_grad():
        for layer in (head.trunk[0], head.trunk[2], head.readout):
            layer.weight.zero_()
            layer.bias.zero_()
        head.readout.bias[3] = -10.0
    head.calibration = {"by_scenario": {
        "dual_peak": {"max_queue": {"scale": 0.5, "bias": 0.0}}}}
    prediction = episode_head_prediction(head, torch.zeros(129), max_ped=500,
                                         scenario="dual_peak")
    assert prediction["max_queue_people"] == 125.0


def test_metric_artifact_roundtrip_preserves_hidden_dim(tmp_path):
    from station_rl.episode_metric_head import (load_metric_artifact,
                                                save_metric_artifact)
    head = EpisodeMetricHead(input_dim=129, hidden_dim=128)
    path = tmp_path / "wide.pt"
    save_metric_artifact(head, path, source_wm_sha256="a" * 64,
                         train_data_sha256="b" * 64, train_sources=["merged"],
                         protocol={"version": 1})
    loaded, _ = load_metric_artifact(path)
    assert loaded.trunk[0].out_features == 128


def test_queue_head_artifact_roundtrip_and_prediction_override(tmp_path):
    from station_rl.episode_metric_head import (EpisodeQueueHead,
        episode_head_prediction, load_metric_artifact, save_metric_artifact)
    head = EpisodeMetricHead(input_dim=129)
    queue_head = EpisodeQueueHead(input_dim=129, hidden_dim=128)
    path = tmp_path / "queue.pt"
    save_metric_artifact(head, path, source_wm_sha256="a" * 64,
                         train_data_sha256="b" * 64, train_sources=["merged"],
                         protocol={"version": 1}, queue_head=queue_head)
    loaded, _ = load_metric_artifact(path)
    assert loaded.queue_head.trunk[0].out_features == 128
    with torch.no_grad():
        loaded.trunk[0].weight.zero_(); loaded.trunk[0].bias.zero_()
        loaded.trunk[2].weight.zero_(); loaded.trunk[2].bias.zero_()
        loaded.readout.weight.zero_(); loaded.readout.bias.zero_()
        loaded.readout.bias[1] = 10.0
        loaded.readout.bias[3] = -10.0
        for layer in (loaded.queue_head.trunk[0], loaded.queue_head.trunk[2],
                      loaded.queue_head.readout):
            layer.weight.zero_(); layer.bias.zero_()
    prediction = episode_head_prediction(loaded, torch.zeros(129), max_ped=500)
    assert prediction["max_queue_people"] == 250.0


def test_group_pairwise_rank_loss_prefers_correct_order():
    from tools.train_queue_head_seed6 import group_pairwise_rank_loss
    truth = np.array([0.0, 1.0])
    good = group_pairwise_rank_loss(torch.tensor([0.1, 0.2]), truth,
                                   [np.array([0, 1])])
    bad = group_pairwise_rank_loss(torch.tensor([0.2, 0.1]), truth,
                                  [np.array([0, 1])])
    assert float(good) < float(bad)


def test_episode_aux_features_are_finite_and_normalized():
    from station_rl.cell_state import CELL_BASE_CHANNELS
    from station_rl.episode_metric_head import episode_aux_features
    raster = np.zeros((CELL_BASE_CHANNELS + 2, 1, 2), dtype=np.float32)
    raster[0, 0, 0] = 1.0
    raster[0, 0, 1] = 0.2
    raster[4] = 1.0
    raster[CELL_BASE_CHANNELS, 0, 0] = 1.0
    raster[CELL_BASE_CHANNELS + 1, 0, 1] = 1.0
    data = {"cells_raster": raster[None, None], "length": np.array([4]),
            "layout_idx": np.array([0]),
            "cells_static_exit_mask": np.array([[1, 1] + [0] * 14]),
            "cells_exits": np.array([[[[4.0, 0.0, 4.0, 0, 0, 0],
                                      [8.0, 0.0, 8.0, 0, 0, 0]]]]),
            "actions": np.array([[[0, 1], [0, 1], [1, 1], [1, 0]]])}
    aux = episode_aux_features(data, 0, horizon_macros=4)
    assert aux.shape == (31,)
    assert np.isfinite(aux).all()
    assert np.allclose(aux[17:21], [0.1, 0.2, 0.0, 0.0])
    assert aux[21:25].sum() == pytest.approx(1.0)
    assert aux[25:29].sum() == pytest.approx(1.0)


def test_scenario_queue_head_artifact_roundtrip(tmp_path):
    from station_rl.episode_metric_head import (EpisodeQueueHead,
        episode_head_prediction, load_metric_artifact, save_metric_artifact)
    head = EpisodeMetricHead(input_dim=129)
    queue_head = EpisodeQueueHead(input_dim=129, hidden_dim=32)
    path = tmp_path / "scenario_queue.pt"
    save_metric_artifact(head, path, source_wm_sha256="a" * 64,
                         train_data_sha256="b" * 64, train_sources=["merged"],
                         protocol={"version": 1},
                         queue_heads_by_scenario={"single_peak": queue_head})
    loaded, _ = load_metric_artifact(path)
    with torch.no_grad():
        for layer in (loaded.trunk[0], loaded.trunk[2], loaded.readout):
            layer.weight.zero_(); layer.bias.zero_()
        loaded.readout.bias[3] = -10.0
        q = loaded.queue_heads_by_scenario["single_peak"]
        for layer in (q.trunk[0], q.trunk[2], q.readout):
            layer.weight.zero_(); layer.bias.zero_()
    prediction = episode_head_prediction(loaded, torch.zeros(129), max_ped=500,
                                         scenario="single_peak")
    assert prediction["max_queue_people"] == 250.0


def test_metric_artifact_can_be_resaved_with_attached_queue_head(tmp_path):
    from station_rl.episode_metric_head import (EpisodeQueueHead,
        load_metric_artifact, save_metric_artifact)
    head = EpisodeMetricHead(input_dim=129)
    queue_head = EpisodeQueueHead(input_dim=129)
    first = tmp_path / "first.pt"; second = tmp_path / "second.pt"
    save_metric_artifact(head, first, source_wm_sha256="a" * 64,
                         train_data_sha256="b" * 64, train_sources=["merged"],
                         protocol={"version": 1}, queue_head=queue_head)
    loaded, _ = load_metric_artifact(first)
    save_metric_artifact(loaded, second, source_wm_sha256="a" * 64,
                         train_data_sha256="b" * 64, train_sources=["merged"],
                         protocol={"version": 1}, queue_head=loaded.queue_head)
    reloaded, _ = load_metric_artifact(second)
    assert hasattr(reloaded, "queue_head")


def test_sqrt_queue_head_prediction_restores_fraction(tmp_path):
    from station_rl.episode_metric_head import (EpisodeQueueHead,
        episode_head_prediction, load_metric_artifact, save_metric_artifact)
    head = EpisodeMetricHead(input_dim=129)
    queue_head = EpisodeQueueHead(input_dim=129)
    path = tmp_path / "sqrt_queue.pt"
    save_metric_artifact(head, path, source_wm_sha256="a" * 64,
                         train_data_sha256="b" * 64, train_sources=["merged"],
                         protocol={"version": 1}, queue_head=queue_head,
                         queue_head_transform="sqrt")
    loaded, _ = load_metric_artifact(path)
    with torch.no_grad():
        for layer in (loaded.trunk[0], loaded.trunk[2], loaded.readout):
            layer.weight.zero_(); layer.bias.zero_()
        loaded.readout.bias[3] = -10.0
        for layer in (loaded.queue_head.trunk[0], loaded.queue_head.trunk[2],
                      loaded.queue_head.readout):
            layer.weight.zero_(); layer.bias.zero_()
    prediction = episode_head_prediction(loaded, torch.zeros(129), max_ped=500)
    assert prediction["max_queue_people"] == 125.0


def test_quantile_calibration_fits_monotone_nonlinear_mapping():
    from station_rl.episode_metric_head import (apply_quantile_calibration,
                                                fit_quantile_calibration)
    predicted = np.linspace(0.0, 1.0, 101)
    truth = predicted ** 2
    calibration = fit_quantile_calibration(predicted, truth, n_quantiles=21)
    restored = apply_quantile_calibration(np.array([0.5]), calibration)
    assert restored[0] == pytest.approx(0.25, abs=0.02)
