import numpy as np
import pytest
import torch

from station_rl.field_response_data import normalise_cells
from station_rl.spatial_temporal_data import history_state, neighbor_state
from station_rl.spatial_temporal_model import SpatialTemporalFieldMLP, rollout_batch_loss, rollout_consistency_loss, train_spatial_temporal_model
from station_rl.rollout_feature_data import build_rollout_steps, build_exit_offsets, build_grid_topology


def _cells():
    return {
        "grid": {"nx": 2, "nz": 1, "cell": 5.0, "ox": 0.0, "oz": 0.0,
                 "size_x": 10.0, "size_z": 5.0},
        "exit_ids": ["e1", "n3", "s0", "w2"],
        "density": [0.04, 0.08], "speed": [0.2, 0.4],
        "vx": [0.1, 0.2], "vz": [0.0, 0.3],
        "intent": [1, 0, 0, 0, 0, 0, 1, 0],
        "walkable": [1.0, 1.0], "connect": [0.8, 0.0, 0.0, 0.0],
    }


def test_neighbor_uses_east_weight_and_reverse_west_weight():
    features = neighbor_state(_cells())
    np.testing.assert_allclose(features[0, :4], [0, 0, 1, 0])
    np.testing.assert_allclose(features[0, 4:], [0.4, 0.2, 0.3, 0.08])
    np.testing.assert_allclose(features[1, :4], [1, 0, 0, 0])
    np.testing.assert_allclose(features[1, 4:], [0.2, 0.1, 0.0, 0.04])


def test_history_is_real_previous_frames_with_valid_mask():
    rows = [{"t": 0.0, "cells": _cells()}, {"t": 0.5, "cells": _cells()},
            {"t": 1.2, "cells": _cells()}]
    first = history_state(rows, 0)
    assert first.shape == (2, 10)
    np.testing.assert_array_equal(first[:, -1], [0, 0])
    np.testing.assert_array_equal(first[:, -2], [0, 0])
    history = history_state(rows, 2)
    np.testing.assert_allclose(history[:, -2], [1.2, 0.7])
    np.testing.assert_array_equal(history[:, -1], [1, 1])
    np.testing.assert_allclose(history[0, 7], 0.04)
    np.testing.assert_allclose(history[1, 7], 0.04)


def _small_data():
    current = np.tile(np.asarray([1, 0, 0, 0, .2, .1, .1, .04], dtype=np.float32), (4, 1))
    return {
        "X": np.random.default_rng(4).normal(size=(4, 51)).astype(np.float32),
        "current": current, "future": current.copy(),
        "neighbor_features": np.zeros((4, 8), dtype=np.float32),
        "history_features": np.zeros((4, 2, 10), dtype=np.float32),
        "exit_features": np.zeros((4, 16), dtype=np.float32),
        "evac_target": np.zeros((4, 4), dtype=np.float32),
        "future_alive": np.full(4, 2.0, dtype=np.float32),
        "walkable_area": np.full(4, 25.0, dtype=np.float32),
        "group": np.asarray([10, 10, 20, 20]), "responded": np.zeros(4, dtype=np.float32),
    }


def test_spatial_gru_and_training_restore_best_state():
    data = _small_data()
    result = train_spatial_temporal_model(data, data, {
        "epochs": 3, "hidden": 8, "batch_groups": 1, "learning_rate": .001, "seed": 0,
    })
    assert result["epoch"] == int(np.argmin([row["val_loss"] for row in result["history"]]))
    for key, value in result["model"].state_dict().items():
        assert torch.equal(value, result["state_dict"][key])
    model = result["model"]
    args = [torch.from_numpy(data[key]).float() if key != "group" else torch.from_numpy(data[key]).long()
            for key in ("X", "current", "neighbor_features", "history_features",
                        "exit_features", "walkable_area", "group")]
    with torch.no_grad():
        model.evac_head.weight.zero_()
        model.evac_head.bias.fill_(-20.0)
        torch.nn.init.normal_(model.output_head.weight, std=0.1)
        torch.nn.init.normal_(model.output_head.bias, std=0.1)
        first = model(*args)
        args[2][:, 0] = 1.0
        second = model(*args)
    assert not torch.allclose(first["density"], second["density"])
    assert torch.all(second["density"] >= 0.0)


def test_rollout_consistency_loss_is_zero_for_persistence():
    data = _small_data()
    data["group"] = np.asarray([0, 0, 1, 1], dtype=np.int64)
    cells = _cells()
    cells.update({
        "sign_ids": ["sign_1"], "sign_targets": [2],
        "signs": np.asarray([[2.5, 2.5, 0.0, 1.0, 0.0]], dtype=np.float32),
        "exits": np.asarray([[10, 0, 40, 0, 0, 0], [0, 10, 40, 0, 0, 0],
                             [0, -10, 40, 0, 0, 0], [-10, 0, 40, 0, 0, 0]], dtype=np.float32),
        "evacuated_ratio": 0.0, "time_norm": 0.0,
    })
    current = torch.from_numpy(normalise_cells(cells)).float()
    future = current.clone()
    batch = {
        "current": current, "future": future,
        "walkable_area": torch.from_numpy(data["walkable_area"]).float(),
        "area": torch.from_numpy(data["walkable_area"]).float(),
        "group": torch.from_numpy(data["group"]).long(),
        "responded": torch.from_numpy(data["responded"]).float(),
        "evac_target": torch.from_numpy(data["evac_target"]).float(),
    }
    batch = {key: value[:2] for key, value in batch.items()}
    steps_data = {0: {
        "cells": cells, "current_t": 0.0,
        "history_features": torch.from_numpy(data["history_features"][:2]).float(),
        "last_action_times": {}, "steps": 2,
        "mid": current[:2], "mid_evac_target": torch.from_numpy(data["evac_target"][:2]).float(),
        "events": [],
    }}
    model = SpatialTemporalFieldMLP(51, hidden=8)
    with torch.no_grad():
        model.evac_head.bias.fill_(-20.0)
        loss = rollout_consistency_loss(
            model, batch, np.arange(2), np.zeros(51), np.ones(51), steps_data, "cpu")
    assert abs(loss["loss"].item()) < 1e-6
    steps_data[1] = steps_data[0]
    multi_batch = dict(batch)
    multi_batch["current"] = torch.cat([batch["current"], batch["current"]])
    multi_batch["future"] = torch.cat([batch["future"], batch["future"]])
    multi_batch["area"] = torch.cat([batch["area"], batch["area"]])
    multi_batch["responded"] = torch.cat([batch["responded"], batch["responded"]])
    multi_batch["evac_target"] = torch.cat([batch["evac_target"], batch["evac_target"]])
    multi_batch["group"] = torch.tensor([0, 0, 1, 1])
    multi_loss = rollout_batch_loss(
        model, multi_batch, np.arange(4), np.zeros(51), np.ones(51), steps_data, "cpu")
    assert torch.isfinite(multi_loss)


def _rollout_training_fixture():
    data = _small_data()
    data["group"] = np.asarray([0, 0, 1, 1], dtype=np.int64)
    cells = _cells()
    cells.update({
        "sign_ids": ["sign_1"], "sign_targets": [2],
        "signs": np.asarray([[2.5, 2.5, 0.0, 1.0, 0.0]], dtype=np.float32),
        "exits": np.asarray([[10, 0, 40, 0, 0, 0], [0, 10, 40, 0, 0, 0],
                             [0, -10, 40, 0, 0, 0], [-10, 0, 40, 0, 0, 0]], dtype=np.float32),
        "evacuated_ratio": 0.0, "time_norm": 0.0,
    })
    current = normalise_cells(cells).astype(np.float32)
    data["current"] = np.tile(current, (2, 1))
    data["future"] = data["current"].copy()
    steps_data = {}
    for group in (0, 1):
        rows = slice(group * 2, group * 2 + 2)
        steps_data[group] = {
            "cells": cells, "current_t": 0.0,
            "history_features": torch.from_numpy(data["history_features"][rows]).float(),
            "last_action_times": {}, "steps": 2,
            "mid": torch.from_numpy(data["current"][rows]).float(),
            "mid_evac_target": torch.from_numpy(data["evac_target"][rows]).float(),
            "events": [],
        }
    return data, steps_data


def _train_with_rollout(data, steps_data):
    return train_spatial_temporal_model(data, data, {
        "epochs": 1, "hidden": 8, "batch_groups": 2, "learning_rate": .001,
        "seed": 0, "rollout_weight": .2,
    }, rollout_steps=steps_data)


def test_training_consumes_scalar_rollout_batch_loss():
    data, steps_data = _rollout_training_fixture()
    result = _train_with_rollout(data, steps_data)
    assert len(result["history"]) == 1
    assert np.isfinite(result["best_val_loss"])


def test_training_skips_rollout_for_groups_without_real_midframe():
    data, steps_data = _rollout_training_fixture()
    del steps_data[1]
    result = _train_with_rollout(data, steps_data)
    assert np.isfinite(result["best_val_loss"])
    steps_data.clear()
    result = _train_with_rollout(data, steps_data)
    assert np.isfinite(result["best_val_loss"])


def test_two_step_rollout_zero_response_weight_ignores_responded_mask():
    data, steps_data = _rollout_training_fixture()
    batch = {
        key: torch.from_numpy(data[source][:2]).float()
        for key, source in (("current", "current"), ("future", "future"),
                            ("area", "walkable_area"), ("responded", "responded"),
                            ("evac_target", "evac_target"))
    }
    batch["group"] = torch.from_numpy(data["group"][:2]).long()
    model = SpatialTemporalFieldMLP(51, hidden=8)
    with torch.no_grad():
        torch.nn.init.normal_(model.output_head.weight, std=.1)
        first = rollout_consistency_loss(
            model, batch, np.arange(2), np.zeros(51), np.ones(51),
            {0: steps_data[0]}, "cpu", response_weight=0.0)
        batch["responded"].fill_(1.0)
        second = rollout_consistency_loss(
            model, batch, np.arange(2), np.zeros(51), np.ones(51),
            {0: steps_data[0]}, "cpu", response_weight=0.0)
    assert first["loss"].item() == pytest.approx(second["loss"].item())


def test_four_step_targets_use_only_complete_real_intermediate_frames(monkeypatch):
    cells = _cells()
    cells["exits"] = np.asarray([[10, 0, 40, 0, 0, 0], [0, 10, 40, 0, 0, 0],
                                 [0, -10, 40, 0, 0, 0], [-10, 0, 40, 0, 0, 0]], dtype=np.float32)
    rows = []
    for step in range(5):
        frame = dict(cells)
        frame["density"] = [0.04 * step, 0.08]
        exits = cells["exits"].copy()
        exits[:, 4] = [float(step), 0.0, 0.0, 0.0]
        frame["exits"] = exits
        rows.append({"t": step * 0.5, "cells": frame, "action_events": []})
    base = {
        "group": np.asarray([0, 0]), "source": np.asarray([0, 0]),
        "source_files": np.asarray(["unused.jsonl"]),
        "current_t": np.asarray([0.0, 0.0]),
        "requested_horizon": np.asarray([2.0, 2.0]), "horizon": np.asarray([2.0, 2.0]),
        "history_features": np.zeros((2, 2, 10), dtype=np.float32),
    }
    monkeypatch.setattr("station_rl.rollout_feature_data.load_rows", lambda _: rows)
    result = build_rollout_steps(base, [], max_steps=4)
    assert result[0]["steps"] == 4
    assert len(result[0]["intermediates"]) == 3
    np.testing.assert_allclose(result[0]["intermediates"][1]["state"][:, -1], [0.08, 0.08])
    for index, intermediate in enumerate(result[0]["intermediates"], start=1):
        np.testing.assert_allclose(intermediate["evac_target"], [index, 0, 0, 0])
    monkeypatch.setattr("station_rl.rollout_feature_data.load_rows",
                        lambda _: [row for row in rows if row["t"] != 1.0])
    assert build_rollout_steps(base, [], max_steps=4) == {}
    base["requested_horizon"][:] = 4.0
    base["horizon"][:] = 4.0
    monkeypatch.setattr("station_rl.rollout_feature_data.load_rows", lambda _: rows)
    assert build_rollout_steps(base, [], max_steps=4) == {}


def _use_four_steps(steps_data):
    for entry in steps_data.values():
        entry["steps"] = 4
        entry["intermediates"] = [
            {"state": entry["mid"], "evac_target": entry["mid_evac_target"], "t": (index + 1) * 0.5}
            for index in range(3)
        ]
    return steps_data


def test_four_step_loss_unrolls_four_real_steps_and_backpropagates(monkeypatch):
    data, steps_data = _rollout_training_fixture()
    _use_four_steps(steps_data)
    batch = {
        key: torch.from_numpy(data[source][:2]).float()
        for key, source in (("current", "current"), ("future", "future"),
                            ("area", "walkable_area"), ("responded", "responded"),
                            ("evac_target", "evac_target"))
    }
    batch["group"] = torch.from_numpy(data["group"][:2]).long()
    model = SpatialTemporalFieldMLP(51, hidden=8)
    from station_rl import spatial_temporal_model as module
    original = module.rollout_step
    calls = []

    def traced(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(result[0]["current_t"])
        return result

    monkeypatch.setattr(module, "rollout_step", traced)
    loss = rollout_consistency_loss(
        model, batch, np.arange(2), np.zeros(51), np.ones(51),
        {0: steps_data[0]}, "cpu")
    loss["loss"].backward()
    assert calls == [0.5, 1.0, 1.5, 2.0]
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_training_selects_checkpoint_by_four_step_online_score():
    data, steps_data = _rollout_training_fixture()
    _use_four_steps(steps_data)
    result = _train_with_rollout(data, steps_data)
    scores = [row["selection_metrics"]["score"] for row in result["history"]]
    assert result["epoch"] == int(np.argmin(scores))
    assert result["best_selection_score"] == min(scores)
    assert result["selection_metrics"]["count"] == 2


def test_training_saves_epoch_states_and_reports_gate_status():
    data, steps_data = _rollout_training_fixture()
    _use_four_steps(steps_data)
    result = train_spatial_temporal_model(data, data, {
        "epochs": 1, "hidden": 8, "batch_groups": 2, "learning_rate": .001,
        "seed": 0, "rollout_weight": .2, "hard_gate_selection": True,
        "save_epoch_states": True,
    }, rollout_steps=steps_data)
    assert len(result["epoch_states"]) == 1
    assert isinstance(result["hard_gate_pass"], bool)
    assert "pass" in result["history"][0]["hard_gate"]


def test_selection_scores_all_four_steps_and_reports_signed_bias():
    from station_rl.spatial_temporal_model import rollout_selection_metrics
    data, steps_data = _rollout_training_fixture()
    _use_four_steps(steps_data)
    entry = steps_data[0]
    entry["intermediates"][0]["state"] = entry["intermediates"][0]["state"].clone()
    entry["intermediates"][0]["state"][:, 4] += 0.5
    subset = {key: value[:2] for key, value in data.items()
              if isinstance(value, np.ndarray) and value.ndim > 0 and len(value) == 4}
    model = SpatialTemporalFieldMLP(51, hidden=8)
    with torch.no_grad():
        model.evac_head.bias.fill_(-30.0)
        metrics = rollout_selection_metrics(
            model, subset, {0: entry}, np.zeros(51), np.ones(51), "cpu")
    assert metrics["by_step"][0]["speed_mae"] == pytest.approx(0.5)
    assert metrics["by_step"][-1]["speed_mae"] == pytest.approx(0.0)
    assert metrics["speed_mae"] == pytest.approx(0.125)
    assert metrics["score"] == pytest.approx(0.125, abs=1e-5)
    assert metrics["alive_bias"] == pytest.approx(0.0, abs=1e-5)
    assert "exit_evac_mae" in metrics and "zero_exit_evac_mae" in metrics
    with torch.no_grad():
        model.evac_head.bias.fill_(0.0)
        weighted = rollout_selection_metrics(
            model, subset, {0: entry}, np.zeros(51), np.ones(51), "cpu", exit_weight=1.0)
    assert weighted["selection_score"] > weighted["score"]
    assert weighted["score"] == weighted["destination_tv"] + weighted["speed_mae"] + weighted["density_mae"] + weighted["alive_mae"] / 100.0


def test_rollout_velocity_uses_motion_mask_not_destination_or_empty_cells():
    from station_rl.spatial_temporal_model import rollout_selection_metrics
    data, steps_data = _rollout_training_fixture()
    _use_four_steps(steps_data)
    entry = steps_data[0]
    entry["cells"]["density"][1] = 0.0
    first = entry["intermediates"][0]["state"].clone()
    first[:, :4] = 0.0
    first[0, 4] += 0.5
    first[1, -1] = 0.0
    first[1, 4] = 10.0
    entry["intermediates"][0]["state"] = first
    subset = {key: value[:2] for key, value in data.items()
              if isinstance(value, np.ndarray) and value.ndim > 0 and len(value) == 4}
    model = SpatialTemporalFieldMLP(51, hidden=8)
    with torch.no_grad():
        model.evac_head.bias.fill_(-30.0)
        metrics = rollout_selection_metrics(
            model, subset, {0: entry}, np.zeros(51), np.ones(51), "cpu")
    assert metrics["by_step"][0]["speed_mae"] == pytest.approx(0.5)


def test_hard_gate_rejects_single_metric_regression():
    from station_rl.spatial_temporal_model import selection_hard_gate
    baseline = {"speed_mae": 0.1, "density_mae": 0.01, "destination_tv": 0.1,
                "alive_mae": 5.0, "exit_evac_mae": 1.0}
    metrics = dict(baseline, speed_mae=0.106, zero_exit_evac_mae=0.1)
    result = selection_hard_gate(metrics, baseline)
    assert not result["pass"] and not result["speed_ok"]
    metrics["speed_mae"] = 0.1
    metrics["zero_exit_evac_mae"] = 0.6
    result = selection_hard_gate(metrics, baseline)
    assert not result["pass"] and not result["zero_exit_ok"]
    metrics["zero_exit_evac_mae"] = 0.2
    assert selection_hard_gate(metrics, baseline)["pass"]


def test_local_absorption_removes_people_only_at_exit_cells():
    from station_rl.conservative_field_model import exit_absorption_projection
    raw = torch.tensor([1.0, 1.0])
    offsets = torch.zeros(2, 4, 2)
    offsets[1, 0, 0] = 1.0
    density, alive = exit_absorption_projection(
        raw, torch.tensor([[0.04, 0.0, 0.0, 0.0]]),
        torch.full((2,), 25.0), torch.tensor([5, 5]), offsets)
    assert torch.allclose(density, torch.tensor([0.2, 1.0]), atol=1e-5)
    assert alive.item() == pytest.approx(30.0)
    empty, empty_alive = exit_absorption_projection(
        torch.zeros(2), torch.tensor([[0.04, 0.0, 0.0, 0.0]]),
        torch.full((2,), 25.0), torch.tensor([5, 5]), offsets)
    assert torch.equal(empty, torch.zeros(2)) and empty_alive.item() == 0.0




def test_exit_offsets_are_real_relative_geometry(monkeypatch):
    cells = _cells()
    cells["exits"] = np.asarray([[10, 0, 40, 0, 0, 0], [0, 10, 40, 0, 0, 0],
                                 [0, -10, 40, 0, 0, 0], [-10, 0, 40, 0, 0, 0]], dtype=np.float32)
    base = {
        "group": np.asarray([0, 0]), "source": np.asarray([0, 0]),
        "source_files": np.asarray(["unused.jsonl"]), "current_t": np.asarray([0.0, 0.0]),
    }
    monkeypatch.setattr("station_rl.rollout_feature_data.load_rows", lambda _: [{"t": 0.0, "cells": cells}])
    offsets = build_exit_offsets(base, [])
    assert offsets.shape == (2, 4, 2)
    np.testing.assert_allclose(offsets[0, 0], [0.075, -0.025])
    np.testing.assert_allclose(offsets[1, 0], [0.025, -0.025])


def test_exit_conditioned_model_uses_local_people_and_preserves_old_factory():
    from station_rl.spatial_temporal_model import build_spatial_temporal_model
    old = build_spatial_temporal_model(51, hidden=8)
    current = torch.from_numpy(normalise_cells(_cells())).float()
    current[:, -1] = torch.tensor([0.2, 0.02])
    offsets = torch.zeros(2, 4, 2)
    offsets[1, 0, 0] = 1.0
    offsets[0, 1, 0] = 1.0
    offsets[:, 2:, 0] = 2.0
    args = (torch.zeros(2, 51), current, torch.zeros(2, 8),
            torch.zeros(2, 2, 10), torch.zeros(2, 16),
            torch.full((2,), 25.0), torch.tensor([5, 5]))
    with torch.no_grad():
        old.evac_head.bias.fill_(-20.0)
        first = old(*args)
        second = old(*args, exit_offsets=offsets)
        assert torch.equal(first["predicted_evac"], second["predicted_evac"])
        model = build_spatial_temporal_model(51, hidden=8, architecture="exit_conditioned")
        model.exit_evac_head.weight.zero_()
        model.exit_evac_head.bias.zero_()
        model.exit_evac_head.weight[0, 8 + 7] = 1.0
        output = model(*args, exit_offsets=offsets)
        assert output["predicted_evac"].shape == (1, 4)
        assert output["predicted_evac"][0, 0] > output["predicted_evac"][0, 1]
        assert (output["predicted_evac"] >= 0).all()
        empty = current.clone()
        empty[:, -1] = 0.0
        empty_args = list(args)
        empty_args[1] = empty
        empty_output = model(*empty_args, exit_offsets=offsets)
        assert torch.equal(empty_output["predicted_evac"], torch.zeros(1, 4))
        assert empty_output["alive"].item() == 0.0


def test_grid_topology_cache_uses_real_connectivity(monkeypatch):
    cells = _cells()
    base = {
        "group": np.asarray([0, 0]), "source": np.asarray([0, 0]),
        "source_files": np.asarray(["unused.jsonl"]), "current_t": np.asarray([0.0, 0.0]),
    }
    monkeypatch.setattr("station_rl.rollout_feature_data.load_rows", lambda _: [{"t": 0.0, "cells": cells}])
    topology = build_grid_topology(base, [])
    assert topology["grid_neighbors"].shape == (2, 4)
    assert topology["grid_connect"].shape == (2, 4)
    assert topology["grid_cell"].tolist() == [5.0, 5.0]
    np.testing.assert_allclose(topology["grid_connect"][:, 0], [0.8, 0.0])
    np.testing.assert_allclose(topology["grid_connect"][:, 1], [0.0, 0.8])


def test_evac_scale_only_changes_selected_exit():
    from station_rl.spatial_temporal_model import build_spatial_temporal_model
    model = build_spatial_temporal_model(51, hidden=8, architecture="exit_conditioned")
    current = torch.from_numpy(normalise_cells(_cells())).float()
    offsets = torch.zeros(2, 4, 2)
    args = (torch.zeros(2, 8), current, torch.zeros(2, 16),
            torch.full((2,), 25.0), torch.zeros(2, dtype=torch.long), 1, offsets)
    with torch.no_grad():
        first = model.predict_evacuation(*args)
        model.set_evac_scale([2.0, 0.5, 1.0, 1.0])
        scaled = model.predict_evacuation(*args)
    assert torch.allclose(scaled[0, 0], 2.0 * first[0, 0])
    assert torch.allclose(scaled[0, 1], 0.5 * first[0, 1])
    assert torch.equal(scaled[0, 2:], first[0, 2:])


def test_flux_model_transports_upwind_people_and_preserves_mass():
    from station_rl.spatial_temporal_model import build_spatial_temporal_model
    model = build_spatial_temporal_model(51, hidden=8, architecture="flux_conditioned")
    cells = _cells()
    cells["connect"] = [1.0, 0.0, 0.0, 0.0]
    current = torch.from_numpy(normalise_cells(cells)).float()
    current[:, -1] = torch.tensor([1.0, 0.0])
    current[:, 5] = 0.0
    from station_rl.spatial_temporal_data import grid_topology
    neighbors, connect, cell = grid_topology(cells)
    args = (torch.zeros(2, 51), current, torch.zeros(2, 8),
            torch.zeros(2, 2, 10), torch.zeros(2, 16),
            torch.full((2,), 25.0), torch.tensor([0, 0]))
    with torch.no_grad():
        model.output_head.bias[5] = 1.0
        model.exit_evac_head.bias.fill_(-30.0)
        output = model(
            *args, exit_offsets=torch.zeros(2, 4, 2),
            grid_neighbors=torch.from_numpy(neighbors).long(),
            grid_connect=torch.from_numpy(connect).float(),
            grid_cell=torch.from_numpy(cell).float())
    assert torch.allclose(output["density"], torch.tensor([0.9, 0.1]), atol=1e-4)
    assert torch.sum(output["density"] * args[5]).item() == pytest.approx(25.0, abs=1e-4)
    with torch.no_grad():
        doubled = model(
            *args, exit_offsets=torch.zeros(2, 4, 2),
            grid_neighbors=torch.from_numpy(neighbors).long(),
            grid_connect=torch.from_numpy(connect).float(),
            grid_cell=torch.from_numpy(cell).float(), dt=torch.ones(2))
    assert torch.allclose(doubled["density"], torch.tensor([0.8, 0.2]), atol=1e-4)
    zero_connect = torch.zeros_like(torch.from_numpy(connect).float())
    with torch.no_grad():
        blocked = model(
            *args, exit_offsets=torch.zeros(2, 4, 2),
            grid_neighbors=torch.from_numpy(neighbors).long(), grid_connect=zero_connect,
            grid_cell=torch.from_numpy(cell).float())
    assert torch.allclose(blocked["density"], current[:, -1], atol=1e-4)
