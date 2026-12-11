import numpy as np
import pytest

from station_rl.regional_field_data import (
    due_action_plan, regional_state, validate_regional_cache,
    real_history, past_action_plan, exit_states)
from station_rl.regional_field_eval import (
    evaluate_regional_predictions, static_future_predictions, static_pair_audit)


def test_regional_state_uses_walkable_area_and_destination_counts():
    state = np.asarray([
        [0.75, 0.25, 1.0, 0.2, 0.3, 0.10],
        [0.50, 0.50, 0.0, 0.0, 0.0, 0.20],
    ], dtype=np.float32)
    result = regional_state(state, np.asarray([10.0, 20.0], dtype=np.float32))
    assert result["count"] == pytest.approx([1.0, 4.0])
    np.testing.assert_allclose(result["destination_count"], [[0.75, 0.25], [2.0, 2.0]])
    assert result["density"] == pytest.approx([0.10, 0.20])
    assert result["speed"] == pytest.approx([1.0, 0.0])


def test_regional_state_excludes_unassigned_from_destination_counts():
    state = np.asarray([[0.75, 0.25, 1.0, 0.2, 0.3, 0.10]], dtype=np.float32)
    result = regional_state(state, np.asarray([10.0], dtype=np.float32),
                            unassigned=np.asarray([0.5], dtype=np.float32))
    np.testing.assert_allclose(result["destination_count"], [[0.375, 0.125]])


def test_action_plan_preserves_multiple_signs_and_exact_times():
    events = [
        {"effective_t": 2.0, "sign_id": "s1", "old_target": "e0", "new_target": "e1"},
        {"effective_t": 1.0, "sign_id": "s0", "old_target": "e0", "new_target": "e1"},
        {"effective_t": -0.1, "sign_id": "s0", "old_target": "e1", "new_target": "e0"},
        {"effective_t": 3.0, "sign_id": "s1", "old_target": "e1", "new_target": "e0"},
    ]
    plan = due_action_plan(events, 0.0, 2.0, ["e0", "e1"], ["s0", "s1"])
    assert [(row["sign_index"], row["effective_t"]) for row in plan] == [(0, 1.0), (1, 2.0)]
    assert plan[0]["relative_t"] == 1.0
    assert plan[1]["new_target_index"] == 1


def _validation_group():
    state = np.asarray([[1.0, 0.0, 1.0, 0.0, 0.0, 0.25]], dtype=np.float32)
    return {
        "input_keys": np.asarray(["group_current_*", "group_action_*"]),
        "label_keys": np.asarray(["group_future_*"]),
        "group_current_0": state, "group_future_0": state.copy(),
        "group_area_0": np.asarray([4.0], dtype=np.float32),
        "group_exits_0": np.asarray([[0.0, 0.0], [2.0, 0.0]], dtype=np.float32),
        "group_signs_0": np.zeros((1, 4), dtype=np.float32),
        "group_connect_0": np.zeros((1, 2), dtype=np.float32),
        "group_observed_sign_targets_0": np.asarray([0]),
        "group_current_t": np.zeros(1), "group_horizon": np.ones(1),
        "group_future_t": np.ones(1),
        "group_requested_horizon": np.ones(1), "group_split": np.zeros(1, dtype=int),
        "group_source": np.zeros(1, dtype=int), "group_seed": np.zeros(1, dtype=int),
        "group_layout_id": np.zeros(1, dtype=int), "group_field_index": np.asarray([-1]),
        "group_grid_nx": np.ones(1, dtype=int), "group_grid_nz": np.ones(1, dtype=int),
        "group_grid_cell": np.full(1, 2.0), "group_grid_ox": np.zeros(1), "group_grid_oz": np.zeros(1),
        "group_exit_count": np.full(1, 2), "group_sign_count": np.ones(1),
        "group_event_count": np.ones(1), "group_event_index": np.zeros(1),
        "group_action_mask": np.zeros((1, 0), dtype=bool),
        "group_action_sign_index": np.zeros((1, 0), dtype=int),
        "group_action_old_target": np.zeros((1, 0), dtype=int),
        "group_action_new_target": np.zeros((1, 0), dtype=int),
        "group_action_effective_t": np.zeros((1, 0)),
        "group_action_relative_t": np.zeros((1, 0)),
    }


def test_cache_contract_rejects_future_truth_as_input():
    data = _validation_group()
    assert validate_regional_cache(data)
    invalid = dict(data, input_keys=np.asarray(["group_current_*", "group_future_*"]))
    with pytest.raises(ValueError, match="future"):
        validate_regional_cache(invalid)


def test_persistence_metrics_include_occupancy_union_and_support():
    data = _validation_group()
    data["group_future_0"] = np.asarray([[0.0, 1.0, 2.0, 1.0, 0.0, 0.5]], dtype=np.float32)
    result = evaluate_regional_predictions(data, lambda group: data[f"group_current_{group}"])
    row = result["overall"]
    assert row["count_mae"] == pytest.approx(1.0)
    assert row["density_mae"] == pytest.approx(0.25)
    assert row["alive_mae"] == pytest.approx(1.0)
    assert not row["support_ok"]
    assert result["h=1"]["count_mae"] == pytest.approx(1.0)
    assert result["post|h=1"]["density_mae"] == pytest.approx(0.25)
    data["group_current_0"][:] = 0.0
    result = evaluate_regional_predictions(data, lambda group: data[f"group_current_{group}"])
    assert result["overall"]["predicted_only_cells"] == 0


def test_static_future_predictions_require_matching_episode_metadata():
    data = _validation_group()
    data["group_arm"] = np.asarray([1])
    data["arm_names"] = np.asarray(["static", "intervention"])
    data["group_replica"] = np.zeros(1, dtype=int)
    data["group_family"] = np.zeros(1, dtype=int)
    assert static_future_predictions(data) == {}


def test_static_pairing_separates_spawn_conditions_on_same_layout():
    data = _validation_group()
    data["arm_names"] = np.asarray(["static", "intervention"])
    data["group_current_t"] = np.zeros(3)
    for key in ["group_seed", "group_family", "group_requested_horizon", "group_layout_id", "group_replica"]:
        data[key] = np.zeros(3, dtype=int)
    data["group_spawn_id"] = np.asarray([0, 1, 1])
    data["group_arm"] = np.asarray([0, 0, 1])
    for group in range(3):
        data[f"group_future_{group}"] = np.full((1, 6), float(group + 1), dtype=np.float32)
    result = static_future_predictions(data)
    assert list(result) == [2]
    np.testing.assert_array_equal(result[2], data["group_future_1"])


def test_velocity_support_does_not_depend_on_prediction_occupancy():
    data = _validation_group()
    data["group_grid_nx"] = np.asarray([2])
    data["group_area_0"] = np.full(2, 4.0, dtype=np.float32)
    data["group_current_0"] = np.asarray([
        [1.0, 0.0, 1.0, 0.0, 0.0, 0.25], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    data["group_future_0"] = np.asarray([
        [1.0, 0.0, 2.0, 1.0, 0.0, 0.5], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    data["group_connect_0"] = np.zeros((2, 2), dtype=np.float32)
    data["group_exits_0"] = np.asarray([[0.0, 0.0], [2.0, 0.0]], dtype=np.float32)
    data["group_signs_0"] = np.zeros((1, 4), dtype=np.float32)
    persistence = evaluate_regional_predictions(
        data, lambda group: data[f"group_current_{group}"])["overall"]
    expanded = data["group_current_0"].copy()
    expanded[1, -1] = 0.25
    prediction = evaluate_regional_predictions(data, lambda group: expanded)["overall"]
    assert persistence["velocity_values"] == prediction["velocity_values"] == 3
    assert persistence["velocity_mae"] == pytest.approx(prediction["velocity_mae"])
    assert prediction["predicted_only_cells"] == 1


def test_empty_velocity_support_is_not_reported_as_zero_error():
    data = _validation_group()
    data["group_current_0"][:] = 0.0
    data["group_future_0"][:] = 0.0
    result = evaluate_regional_predictions(data, lambda group: data[f"group_current_{group}"])
    assert result["overall"]["velocity_values"] == 0
    assert result["overall"]["velocity_mae"] is None


def test_regional_cache_requires_connect_shape():
    data = _validation_group()
    data["group_connect_0"] = np.zeros((1, 1), dtype=np.float32)
    with pytest.raises(ValueError, match="connect"):
        validate_regional_cache(data)


def test_static_pair_audit_distinguishes_post_divergence_from_same_state():
    data = _validation_group()
    data["arm_names"] = np.asarray(["static", "intervention"])
    data["group_current_t"] = np.zeros(2)
    data["group_event_count"] = np.ones(2)
    data["group_event_index"] = np.zeros(2, dtype=int)
    for key in ["group_seed", "group_family", "group_requested_horizon", "group_layout_id",
                "group_replica", "group_spawn_id"]:
        data[key] = np.zeros(2, dtype=int)
    data["group_arm"] = np.asarray([0, 1])
    data["group_action_mask"] = np.zeros((2, 0), dtype=bool)
    data["group_current_1"] = np.ones((1, 6), dtype=np.float32)
    audit = static_pair_audit(data)
    assert audit["pairs"] == 1
    assert audit["current_different"] == 1
    assert audit["post_diverged"] == 1
    assert not audit["same_state_counterfactual_gate"]


def _history_row(t, density):
    return {
        "t": t, "cells": {
            "density": np.asarray([density], dtype=np.float32), "speed": np.zeros(1),
            "vx": np.zeros(1), "vz": np.zeros(1), "intent": np.asarray([1.0, 0.0]),
            "exits": np.asarray([[t, 0.0, 2.0, 0.0, 0.0, 0.0], [0.0, t, 2.0, 0.0, 0.0, 0.0]]),
        },
    }


def test_real_history_uses_previous_frames_and_exit_labels():
    rows = [_history_row(0.0, 0.1), _history_row(0.5, 0.2), _history_row(1.0, 0.3)]
    history = real_history(rows, 2, 2, depth=2)
    assert history["valid"].tolist() == [True, True]
    assert history["time"].tolist() == [0.0, 0.5]
    assert history["dt"].tolist() == [1.0, 0.5]
    assert history["state"][:, 0, -1].tolist() == pytest.approx([0.1, 0.2])
    current_exit, future_exit = exit_states(rows, 2, 2)
    assert current_exit.shape == future_exit.shape == (2, 6)
    assert current_exit[0, 0] == 1.0
    empty = real_history(rows, 0, 2, depth=2)
    assert not empty["valid"].any()


def test_exit_states_can_convert_fraction_labels_to_person_counts():
    rows = [_history_row(0.0, 0.1), _history_row(0.5, 0.2)]
    for index, row in enumerate(rows):
        row["persons"] = [object()] * (10 - index * 2)
        row["cells"]["evacuated_ratio"] = index * 0.2
        row["cells"]["exits"][0, 3:] = [0.1, index * 0.2, 0.02]
    current, future = exit_states(rows, 0, 1, population=10)
    assert current[0, :3].tolist() == [0.0, 0.0, 2.0]
    assert current[0, 3:].tolist() == pytest.approx([1.0, 0.0, 0.2])
    assert future[0, 3:].tolist() == pytest.approx([1.0, 2.0, 0.2])


def test_past_action_plan_excludes_current_and_future_events():
    events = [
        {"effective_t": 0.5, "sign_id": "s0", "old_target": "e0", "new_target": "e1"},
        {"effective_t": 1.0, "sign_id": "s1", "old_target": "e1", "new_target": "e0"},
        {"effective_t": 1.5, "sign_id": "s0", "old_target": "e0", "new_target": "e1"},
    ]
    plan = past_action_plan(events, 1.0, ["e0", "e1"], ["s0", "s1"])
    assert len(plan) == 1
    assert plan[0]["relative_t"] == -0.5
    assert plan[0]["sign_index"] == 0
