import numpy as np
import torch

from station_rl.field_response_data import (
    build_features,
    build_field_samples,
    crosses_event,
    direct_responders,
    direct_responders_between,
    normalise_cells,
    _perception_row,
    measured_horizon,
    select_field_frames,
    source_fingerprint,
    transition_masks,
)
from station_rl.field_response_model import FieldResponseMLP, field_loss, train_model
from station_rl.field_response_eval import (
    evaluate_predictions,
    mechanism_verdict,
    persistence_predictions,
)


def _state(intent, speed=0.0, vx=0.0, vz=0.0, density=0.0):
    return np.asarray([*intent, speed, vx, vz, density], dtype=np.float32)


def test_destination_is_normalised_per_occupied_cell():
    cells = {
        "density": [0.04, 0.04, 0.0],
        "speed": [0.2, 0.3, 0.0], "vx": [0.1, 0.0, 0.0], "vz": [0.0, 0.3, 0.0],
        "intent": [2, 0, 0, 0, 1, 3, 0, 0, 0, 0, 0, 0],
    }
    state = normalise_cells(cells, n_exits=4)
    np.testing.assert_allclose(state[0, :4], [1, 0, 0, 0])
    np.testing.assert_allclose(state[1, :4], [0.25, 0.75, 0, 0])
    np.testing.assert_allclose(state[:, :4].sum(axis=1), [1, 1, 0])
    np.testing.assert_allclose(state[0, 4:], [0.2, 0.1, 0.0, 0.04])


def test_empty_and_evacuated_cells_are_excluded_from_destination_loss_only():
    current = np.stack([_state([1, 0, 0, 0], density=0.04), _state([0, 1, 0, 0], density=0.04)])
    future = np.stack([_state([0, 0, 0, 0], density=0.0), _state([0, 1, 0, 0], density=0.04)])
    masks = transition_masks(current, future, walkable_area=np.array([25.0, 25.0]))
    np.testing.assert_array_equal(masks["destination"], [False, True])
    np.testing.assert_array_equal(masks["density"], [True, True])


def test_window_crossing_event_includes_exact_event_frame():
    events = [{"effective_t": 20.0}]
    assert crosses_event(19.5, 20.0, events)
    assert crosses_event(20.0, 20.2, events)
    assert not crosses_event(20.2, 21.0, events)


def test_frame_selection_covers_every_event_and_features_include_horizon():
    times = np.arange(0.0, 120.0, 0.5)
    selected = select_field_frames(times, [20.0, 36.0, 50.0], cap=12)
    selected_times = times[selected]
    for event_t in (20.0, 36.0, 50.0):
        assert np.min(np.abs(selected_times - event_t)) == 0.0
    cells = {
        "grid": {"nx": 1, "nz": 1, "cell": 5.0, "ox": 0.0, "oz": 0.0,
                 "size_x": 5.0, "size_z": 5.0},
        "exit_ids": ["exit_e1", "exit_n3", "exit_s0", "exit_w2"],
        "sign_ids": ["sign_1", "sign_19"], "sign_targets": [0, 2],
        "signs": [[2.5, 2.5, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0]],
        "density": [0.0], "speed": [0.0], "vx": [0.0], "vz": [0.0],
        "intent": [0, 0, 0, 0], "walkable": [1.0], "connect": [1.0, 1.0],
        "evacuated_ratio": 0.0, "time_norm": 0.2,
    }
    row = {"t": 24.0, "cells": cells, "persons": []}
    features, names = build_features(row, normalise_cells(cells), 1.0, {})
    assert features.shape[0] == 1
    assert features.shape[1] == len(names) == len(set(names))
    assert features[0, names.index("horizon_s")] == 1.0 / 30.0


def test_perception_eta_feature_saturates_at_one_minute():
    assert _perception_row({"eta_median_s": 52053596.0}, ["e1"])[14] == 1.0
    assert _perception_row({"eta_median_s": 30.0}, ["e1"])[14] == 0.5
    assert _perception_row({"eta_median_s": None}, ["e1"])[14] == 1.0


def test_direct_response_requires_real_destination_change_and_read_evidence():
    current = [
        {"id": 0, "target_exit": "exit_s0"},
        {"id": 1, "target_exit": "exit_s0"},
        {"id": 2, "target_exit": "exit_e1"},
    ]
    future = [
        {"id": 0, "target_exit": "exit_e1", "last_read_sign_id": "sign_19",
         "last_sign_read_sim_time": 20.1, "last_destination_change_sim_time": 20.2,
         "target_is_fallback": False},
        {"id": 1, "target_exit": "exit_e1", "last_read_sign_id": "sign_16",
         "last_sign_read_sim_time": 20.1, "last_destination_change_sim_time": 20.2,
         "target_is_fallback": False},
        {"id": 2, "target_exit": "exit_e1", "last_read_sign_id": "sign_19",
         "last_sign_read_sim_time": 20.1, "last_destination_change_sim_time": 20.2,
         "target_is_fallback": False},
    ]
    events = [{"effective_t": 20.0, "sign_id": "sign_19",
               "old_target": "exit_s0", "new_target": "exit_e1"}]
    assert direct_responders(current, future, events, current_t=20.2) == {0}


def test_trajectory_response_survives_evacuation_before_prediction_horizon():
    current = [{"id": 0, "target_exit": "exit_s0"}]
    intermediate = [{"id": 0, "target_exit": "exit_e1", "last_read_sign_id": "sign_19",
                     "last_sign_read_sim_time": 20.1, "last_destination_change_sim_time": 22.0,
                     "target_is_fallback": False}]
    rows = [
        {"t": 20.2, "persons": current},
        {"t": 22.0, "persons": intermediate},
        {"t": 50.2, "persons": []},
    ]
    events = [{"effective_t": 20.0, "sign_id": "sign_19",
               "old_target": "exit_s0", "new_target": "exit_e1"}]
    assert direct_responders_between(rows, 0, 2, events) == {0}


def test_stale_read_and_fallback_are_not_direct_responses():
    current = [{"id": 0, "target_exit": "exit_s0"}, {"id": 1, "target_exit": "exit_s0"}]
    future = [
        {"id": 0, "target_exit": "exit_e1", "last_read_sign_id": "sign_19",
         "last_sign_read_sim_time": 19.0, "last_destination_change_sim_time": 20.2,
         "target_is_fallback": False},
        {"id": 1, "target_exit": "exit_e1", "last_read_sign_id": "sign_19",
         "last_sign_read_sim_time": 20.1, "last_destination_change_sim_time": 20.2,
         "target_is_fallback": True},
    ]
    events = [{"effective_t": 20.0, "sign_id": "sign_19",
               "old_target": "exit_s0", "new_target": "exit_e1"}]
    assert direct_responders(current, future, events, current_t=20.2) == set()


def test_measured_horizon_uses_actual_observation_timestamps():
    np.testing.assert_allclose(measured_horizon([36.9, 37.3], 0, 1), 0.4)


def test_horizon_is_an_explicit_model_input_and_density_is_nonnegative():
    torch.manual_seed(3)
    model = FieldResponseMLP(input_dim=6, hidden=8)
    for parameter in model.output_head.parameters():
        torch.nn.init.normal_(parameter, mean=0.0, std=0.2)
    x = torch.zeros(1, 6)
    current = torch.from_numpy(_state([0.25] * 4, density=0.1))[None]
    with torch.no_grad():
        first = model(x, current)
        x[0, 2] = 1.0
        second = model(x, current)
        assert not torch.allclose(first["destination_logits"], second["destination_logits"])
        model.output_head.bias.data.zero_()
        model.output_head.bias.data[-1] = -100.0
        assert model(x, current)["density"].item() == 0.0


def test_zero_residual_initialisation_is_persistence():
    model = FieldResponseMLP(input_dim=4, hidden=8)
    x = torch.randn(2, 4)
    current = torch.from_numpy(np.stack([
        _state([1, 0, 0, 0], speed=0.4, vx=0.3, vz=0.2, density=0.2),
        _state([0.2, 0.3, 0.4, 0.1], speed=0.5, vx=-0.2, vz=0.4, density=0.3),
    ]))
    with torch.no_grad():
        output = model(x, current)
        np.testing.assert_allclose(output["speed"], current[:, 4])
        np.testing.assert_allclose(output["vx"], current[:, 5])
        np.testing.assert_allclose(output["vz"], current[:, 6])
        np.testing.assert_allclose(output["density"], current[:, 7])
        np.testing.assert_allclose(torch.softmax(output["destination_logits"], dim=1), current[:, :4], atol=1e-5)


def test_conservation_loss_compares_predicted_and_actual_people_per_group():
    model = FieldResponseMLP(input_dim=2, hidden=4)
    current = torch.from_numpy(np.stack([
        _state([1, 0, 0, 0], density=1.0), _state([1, 0, 0, 0], density=1.0),
    ]))
    future = current.clone()
    future[1, 7] = 2.0
    with torch.no_grad():
        output = model(torch.zeros(2, 2), current)
        losses = field_loss(
            output, current, future, walkable_area=torch.ones(2),
            group=torch.tensor([10, 20]), responded=torch.zeros(2),
            conservation_weight=0.0,
        )
    assert torch.isclose(losses["conservation"], torch.tensor(1.0 / 18.0), atol=1e-6)
    assert torch.isclose(losses["density"], torch.tensor(0.5), atol=1e-6)


def test_training_restores_best_validation_state():
    rng = np.random.default_rng(4)
    n_cells, n_groups = 3, 6
    group = np.repeat(np.arange(n_groups), n_cells)
    current = np.tile(_state([1, 0, 0, 0], density=0.04), (n_groups * n_cells, 1))
    data = {
        "X": rng.normal(size=(len(group), 5)).astype(np.float32),
        "current": current, "future": current.copy(),
        "walkable_area": np.full(len(group), 25.0, dtype=np.float32),
        "group": group, "responded": np.zeros(len(group), dtype=np.float32),
    }
    result = train_model(data, data, {
        "epochs": 4, "hidden": 8, "batch_groups": 2,
        "learning_rate": 0.001, "seed": 5,
    })
    expected_epoch = int(np.argmin([row["val_loss"] for row in result["history"]]))
    assert result["epoch"] == expected_epoch
    restored = FieldResponseMLP(input_dim=5, hidden=8)
    restored.load_state_dict(result["state_dict"])
    for key, value in result["model"].state_dict().items():
        assert torch.equal(value, restored.state_dict()[key]), key


def _evaluation_data():
    current = np.stack([
        _state([1, 0, 0, 0], density=0.04),
        _state([0, 0, 1, 0], density=0.04),
    ])
    future = np.stack([
        _state([0, 0, 1, 0], speed=0.2, vx=0.1, vz=0.1, density=0.08),
        _state([0, 0, 1, 0], speed=0.2, vx=0.1, vz=0.1, density=0.08),
    ])
    return {
        "current": current, "future": future,
        "walkable_area": np.array([25.0, 25.0], dtype=np.float32),
        "group": np.array([0, 0]), "horizon": np.array([0.9, 0.9]),
        "requested_horizon": np.array([1.0, 1.0]),
        "responded": np.array([1.0, 0.0]), "no_contact": np.array([False, True]),
        "responded_person_count": np.array([1, 1]), "no_contact_person_count": np.array([0, 1]),
        "is_intervention": np.array([True, True]), "event_index": np.array([0, 0]),
        "family": np.array([0, 0]), "arm": np.array([0, 0]),
        "family_names": ["time10_single19"], "arm_names": ["intervention"],
    }


def test_evaluation_compares_model_with_persistence_and_mechanism_strata():
    data = _evaluation_data()
    prediction = {
        "destination": data["future"][:, :4],
        "speed": data["future"][:, 4], "vx": data["future"][:, 5],
        "vz": data["future"][:, 6], "density": data["future"][:, 7],
    }
    metrics = evaluate_predictions(data, prediction)
    baseline = evaluate_predictions(data, persistence_predictions(data))
    assert metrics["overall"]["macro_f1"] == 1.0
    assert metrics["overall"]["switch_f1"] == 1.0
    assert metrics["responder_present_cell"]["switch_f1"] == 1.0
    assert metrics["responder_present_cell"]["person_count"] == 1
    assert metrics["no_contact_present_cell"]["macro_f1"] == 1.0
    assert metrics["no_contact_present_cell"]["person_count"] == 1
    assert metrics["intervention"]["macro_f1"] == 1.0
    assert metrics["event=0"]["macro_f1"] == 1.0
    assert metrics["h=1"]["speed_mae"] == 0.0
    assert metrics["family=time10_single19"]["density_mae"] == 0.0
    np.testing.assert_allclose(baseline["overall"]["macro_f1"], 1.0 / 3.0)
    assert baseline["overall"]["switch_f1"] == 0.0
    assert baseline["overall"]["conservation_mae"] == 2.0
    assert mechanism_verdict(metrics, baseline)["pass"]


def test_evaluation_density_and_conservation_include_evacuated_cells():
    data = _evaluation_data()
    data["current"][0, -1] = 0.08
    data["future"][0] = _state([0, 0, 0, 0], density=0.0)
    baseline = evaluate_predictions(data, persistence_predictions(data))
    np.testing.assert_allclose(baseline["overall"]["density_mae"], 0.06)
    np.testing.assert_allclose(baseline["overall"]["conservation_mae"], 1.0)


def test_velocity_metrics_include_occupied_cells_without_destination():
    data = _evaluation_data()
    data["future"][0] = _state([0, 0, 0, 0], speed=1.0, vx=1.0, vz=1.0, density=0.04)
    data["future"][1, :7] = 0.0
    prediction = {
        "destination": data["future"][:, :4],
        "speed": np.zeros(2), "vx": np.zeros(2), "vz": np.zeros(2),
        "density": data["future"][:, -1],
    }
    metrics = evaluate_predictions(data, prediction)
    assert metrics["overall"]["count"] == 1
    assert metrics["overall"]["density_count"] == 2
    assert metrics["overall"]["speed_mae"] == 0.5
    assert metrics["overall"]["vx_mae"] == 0.5
    assert metrics["overall"]["vz_mae"] == 0.5


def test_no_contact_evaluation_excludes_cells_with_actual_direct_response():
    data = _evaluation_data()
    data["no_contact"][:] = True
    data["responded"][:] = 1.0
    metrics = evaluate_predictions(data, persistence_predictions(data))
    assert "no_contact" not in metrics


def test_mechanism_gate_rejects_degraded_nonresponse_or_missing_direct_response():
    data = _evaluation_data()
    perfect = evaluate_predictions(data, {
        "destination": data["future"][:, :4], "speed": data["future"][:, 4],
        "vx": data["future"][:, 5], "vz": data["future"][:, 6],
        "density": data["future"][:, 7],
    })
    baseline = evaluate_predictions(data, persistence_predictions(data))
    degraded = {key: dict(value) for key, value in perfect.items()}
    degraded["not_responded"]["macro_f1"] = 0.1
    assert not mechanism_verdict(degraded, baseline)["pass"]
    no_direct = {key: dict(value) for key, value in perfect.items()}
    no_direct["responder_present_cell"]["switch_f1"] = 0.0
    assert not mechanism_verdict(no_direct, baseline)["pass"]
    missing = {key: value for key, value in perfect.items() if key != "no_contact_present_cell"}
    verdict = mechanism_verdict(missing, baseline)
    assert not verdict["pass"]
    assert "no_contact_present_cell" in verdict["not_evaluable"]


def test_source_fingerprint_detects_same_path_data_change(tmp_path):
    import json
    (tmp_path / "config.json").write_text(json.dumps({"seeds": [0]}))
    source = tmp_path / "single_c0"
    source.mkdir()
    (source / "seed0_rep0_t120.jsonl").write_text("first\n")
    (source / "seed0_rep0_t120.npz").write_bytes(b"npz")
    (source / "seed0_rep0_t120.event.json").write_text("{}")
    first = source_fingerprint([tmp_path])
    (source / "seed0_rep0_t120.jsonl").write_text("changed\n")
    second = source_fingerprint([tmp_path])
    assert first["sha256"] != second["sha256"]
    assert len(first["files"]) == 4
