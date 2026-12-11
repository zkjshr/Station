import numpy as np
import pytest
import torch

from station_rl.online_rollout import field_sign_perception, prepare_action_state, rollout_step
from station_rl.field_response_data import build_features, normalise_cells
from station_rl.spatial_temporal_model import SpatialTemporalFieldMLP
from tools.eval_online_rollout import _metrics, evaluate
from station_rl.test_spatial_temporal import _cells


def _rollout_cells():
    cells = _cells()
    cells.update({
        "sign_ids": ["sign_1"], "sign_targets": [2],
        "signs": np.asarray([[2.5, 2.5, 0.0, 1.0, 0.0]], dtype=np.float32),
        "exits": np.asarray([
            [10, 0, 40, 0.0, 0.1, 0.0], [0, 10, 40, 0.0, 0.0, 0.0],
            [0, -10, 40, 0.0, 0.0, 0.0], [-10, 0, 40, 0.0, 0.0, 0.0],
        ], dtype=np.float32),
        "evacuated_ratio": 0.1, "time_norm": 0.0,
    })
    return cells


def test_field_perception_estimates_people_and_destinations_from_predicted_field():
    cells = _rollout_cells()
    result = field_sign_perception(cells, "sign_1", [2.5, 2.5], "e1")
    assert result["total"] == pytest.approx(3.0)
    assert result["eligible_count"] == pytest.approx(2.0)
    assert result["by_target"]["e1"] == pytest.approx(1.0)
    assert result["by_target"]["s0"] == pytest.approx(2.0)
    assert result["mean_speed"] > 0.0


def test_rollout_uses_predicted_state_and_applies_event_only_when_due():
    model = SpatialTemporalFieldMLP(51, hidden=8)
    with torch.no_grad():
        model.evac_head.bias.fill_(-20.0)
    cells = _rollout_cells()
    initial = {
        "cells": cells, "current_t": 0.0,
        "history_features": np.zeros((2, 2, 10), dtype=np.float32),
        "last_action_times": {},
    }
    x = np.zeros(51, dtype=np.float32)
    mean = np.zeros(51, dtype=np.float32)
    std = np.ones(51, dtype=np.float32)
    future = rollout_step(model, initial, mean, std, events=[{
        "effective_t": 0.75, "sign_id": "sign_1", "new_target": "e1",
    }])
    assert future["current_t"] == 0.5
    assert future["cells"]["sign_targets"] == [2]
    assert np.all(np.isfinite(future["cells"]["density"]))
    assert future["history_features"][1, 1, 8] == 0.5
    assert future["history_features"][1, 1, 9] == 1.0
    future = rollout_step(model, future, mean, std, events=[{
        "effective_t": 0.75, "sign_id": "sign_1", "new_target": "e1",
    }])
    assert future["cells"]["sign_targets"] == [0]
    assert future["last_action_times"]["sign_1"] == 0.75


def test_online_metrics_excludes_empty_destination_cells():
    actual = _rollout_cells()
    predicted = {key: (value.copy() if isinstance(value, np.ndarray) else value)
                 for key, value in actual.items()}
    actual["density"][0] = 0.0
    actual["intent"] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    predicted["intent"] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    metrics = _metrics(predicted, actual, predicted_alive=2.0)
    assert metrics["destination_tv"] == 1.0


def test_online_persistence_alive_uses_current_count(tmp_path, monkeypatch):
    model = SpatialTemporalFieldMLP(51, hidden=8)
    with torch.no_grad():
        model.evac_head.bias.fill_(-20.0)
    model_path = tmp_path / "model.pt"
    torch.save({
        "state_dict": model.state_dict(), "mean": torch.zeros(51), "std": torch.ones(51),
        "feature_names": [str(index) for index in range(51)], "config": {"hidden": 8},
    }, model_path)
    data_path = tmp_path / "samples.npz"
    np.savez(data_path,
             seed=np.asarray([7, 7]), is_intervention=np.asarray([True, True]),
             event_index=np.asarray([0, 0]), group=np.asarray([0, 0]),
             source=np.asarray([0, 0]), current_t=np.asarray([0.0, 0.0]),
             source_files=np.asarray(["unused.jsonl"]),
             history_features=np.zeros((2, 2, 10), dtype=np.float32))
    current = _rollout_cells()
    actual = _rollout_cells()
    actual["density"] = [0.08, 0.12]
    rows = [{"t": 0.0, "cells": current, "action_events": []},
            {"t": 0.5, "cells": actual, "action_events": []}]
    monkeypatch.setattr("tools.eval_online_rollout.load_rows", lambda _: rows)
    result = evaluate(model_path, data_path, tmp_path / "metrics.json", steps=1)
    baseline = result["episodes"][0]["steps"][0]["persistence"]
    assert baseline["alive_mae"] == pytest.approx(2.0)


def test_cached_rollout_matrix_reports_overall_and_family(tmp_path):
    from station_rl.test_spatial_temporal import _rollout_training_fixture, _use_four_steps
    from tools.eval_rollout_matrix import evaluate_matrix
    data, steps = _rollout_training_fixture()
    _use_four_steps(steps)
    data["seed"] = np.asarray([7, 7, 7, 7])
    data["family"] = np.asarray([0, 0, 0, 0])
    data["family_names"] = np.asarray(["family0"])
    data_path = tmp_path / "samples.npz"
    np.savez(data_path, **data)
    steps_path = tmp_path / "steps.pkl"
    import pickle
    with steps_path.open("wb") as handle:
        pickle.dump({0: steps[0]}, handle)
    model = SpatialTemporalFieldMLP(51, hidden=8)
    with torch.no_grad():
        model.evac_head.bias.fill_(-30.0)
    model_path = tmp_path / "model.pt"
    torch.save({"state_dict": model.state_dict(), "mean": torch.zeros(51),
                "std": torch.ones(51), "feature_names": [str(i) for i in range(51)],
                "config": {"hidden": 8}}, model_path)
    result = evaluate_matrix(model_path, data_path, steps_path, tmp_path / "matrix.json")
    assert result["overall"]["count"] == 1
    assert result["families"]["family0"]["count"] == 1
    assert result["split"] == "test"
    assert result["coverage"]["four_step_groups"] == 1


def _capture_rollout_action_input(monkeypatch):
    import station_rl.online_rollout as online

    actual = online.build_features
    observed = []

    def wrapped(row, state, horizon, perceptions, last_action_times, planned_action_times=None):
        x, names = actual(row, state, horizon, perceptions, last_action_times,
                          planned_action_times=planned_action_times)
        observed.append({
            "sign_targets": list(row["cells"]["sign_targets"]),
            "last_action_times": dict(last_action_times),
            "planned_action_times": dict(planned_action_times or {}),
            "row_keys": set(row),
            "x": x.copy(), "names": list(names),
        })
        return x, names

    monkeypatch.setattr(online, "build_features", wrapped)
    return observed


def _action_rollout_initial():
    return {
        "cells": _rollout_cells(), "current_t": 0.0,
        "history_features": np.zeros((2, 2, 10), dtype=np.float32),
        "last_action_times": {},
    }


@pytest.mark.parametrize("effective_t", [0.0, 0.25, 0.5])
def test_due_action_is_encoded_before_prediction(monkeypatch, effective_t):
    observed = _capture_rollout_action_input(monkeypatch)
    model = SpatialTemporalFieldMLP(51, hidden=8)
    initial = _action_rollout_initial()
    original_targets = list(initial["cells"]["sign_targets"])
    original_history = initial["history_features"].copy()
    future = rollout_step(
        model, initial, np.zeros(51, dtype=np.float32), np.ones(51, dtype=np.float32),
        events=[{"effective_t": effective_t, "sign_id": "sign_1", "new_target": "e1"}])
    assert observed[0]["sign_targets"] == [0]
    assert observed[0]["last_action_times"] == {"sign_1": effective_t}
    assert "future" not in observed[0]["row_keys"]
    assert future["cells"]["sign_targets"] == [0]
    assert future["last_action_times"] == {"sign_1": effective_t}
    assert initial["cells"]["sign_targets"] == original_targets
    assert np.array_equal(initial["history_features"], original_history)


def test_action_plan_changes_model_input_without_future_observation(monkeypatch):
    observed = _capture_rollout_action_input(monkeypatch)
    model = SpatialTemporalFieldMLP(51, hidden=8)
    initial = _action_rollout_initial()
    mean = np.zeros(51, dtype=np.float32)
    std = np.ones(51, dtype=np.float32)
    rollout_step(model, initial, mean, std, events=[])
    rollout_step(model, initial, mean, std, events=[{
        "effective_t": 0.0, "sign_id": "sign_1", "new_target": "e1"}])
    assert observed[0]["sign_targets"] == [2]
    assert observed[0]["last_action_times"] == {}
    assert not np.array_equal(observed[0]["x"], observed[1]["x"])
    assert all("future" not in row["row_keys"] for row in observed)


def test_future_action_waits_then_enters_next_prediction(monkeypatch):
    observed = _capture_rollout_action_input(monkeypatch)
    model = SpatialTemporalFieldMLP(51, hidden=8)
    initial = _action_rollout_initial()
    mean = np.zeros(51, dtype=np.float32)
    std = np.ones(51, dtype=np.float32)
    events = [{"effective_t": 0.75, "sign_id": "sign_1", "new_target": "e1"}]
    future = rollout_step(model, initial, mean, std, events=events)
    assert observed[0]["sign_targets"] == [2]
    assert observed[0]["last_action_times"] == {}
    assert future["cells"]["sign_targets"] == [2]
    future = rollout_step(model, future, mean, std, events=events)
    assert observed[1]["sign_targets"] == [0]
    assert observed[1]["last_action_times"] == {"sign_1": 0.75}
    assert future["cells"]["sign_targets"] == [0]


def test_planned_action_effective_time_changes_model_input(monkeypatch):
    observed = _capture_rollout_action_input(monkeypatch)
    model = SpatialTemporalFieldMLP(51, hidden=8)
    initial = _action_rollout_initial()
    mean = np.zeros(51, dtype=np.float32)
    std = np.ones(51, dtype=np.float32)
    for effective_t in [0.0, 0.25, 0.5]:
        rollout_step(model, initial, mean, std, events=[{
            "effective_t": effective_t, "sign_id": "sign_1", "new_target": "e1"}])
    age_index = observed[0]["names"].index("last_action_age")
    ages = [float(row["x"][0, age_index]) for row in observed]
    assert ages == pytest.approx([0.0, -0.25 / 120.0, -0.5 / 120.0])
    assert len({row["x"].tobytes() for row in observed}) == 3


def test_future_observed_action_time_does_not_leak_without_explicit_plan():
    cells = _rollout_cells()
    candidate = cells["exit_ids"][cells["sign_targets"][0]]
    perceptions = {"sign_1": field_sign_perception(cells, "sign_1", [2.5, 2.5], candidate)}
    x, names = build_features(
        {"t": 0.0, "cells": cells, "persons": []}, normalise_cells(cells), 0.5,
        perceptions, {"sign_1": 0.25})
    assert x[0, names.index("last_action_age")] == 1.0
    planned, planned_names = build_features(
        {"t": 0.0, "cells": cells, "persons": []}, normalise_cells(cells), 0.5,
        perceptions, {}, planned_action_times={"sign_1": 0.25})
    assert planned_names == names
    assert planned[0, names.index("last_action_age")] == pytest.approx(-0.25 / 120.0)


def test_legacy_rollout_rejects_multiple_due_events_for_one_sign():
    initial = _action_rollout_initial()
    with pytest.raises(ValueError, match="multiple due events"):
        prepare_action_state(initial, events=[
            {"effective_t": 0.0, "sign_id": "sign_1", "new_target": "e1"},
            {"effective_t": 0.25, "sign_id": "sign_1", "new_target": "s0"},
        ], horizon=0.5)
