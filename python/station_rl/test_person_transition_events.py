import json
from pathlib import Path

import numpy as np
import pytest

from station_rl.person_transition_data import build_transition_samples, sign_feature_rows
from station_rl.sign_response import load_rows

REPO = Path(__file__).resolve().parents[2]


def test_exact_event_action_is_explicit_without_future_sign_leakage():
    person = {"x": 0.0, "z": 0.0, "target_exit": "exit_a",
              "readable_sign_ids": ["sign_1"], "cooldown_remaining": 0.0,
              "guidance_count": 0, "sign_compliant": True, "is_queued": False}
    cells = {"sign_ids": ["sign_1"], "signs": [[1.0, 0.0, 0.0, 1.0, 0.0]],
             "sign_targets": [0], "exit_ids": ["exit_a", "exit_b"],
             "exits": [[1.0, 0.0, 4, 0, 0, 0], [3.0, 0.0, 4, 0, 0, 0]]}
    events = [
        {"t": 20.0, "effective_t": 20.0, "sign_id": "sign_1",
         "old_target": "exit_a", "new_target": "exit_b"},
        {"t": 30.0, "effective_t": 30.0, "sign_id": "sign_1",
         "old_target": "exit_b", "new_target": "exit_a"},
    ]
    assert sign_feature_rows(person, cells, events, 19.5)[0, 4] == pytest.approx(0.01)
    assert sign_feature_rows(person, cells, events, 20.0)[0, 4] == pytest.approx(0.01)
    conditional = sign_feature_rows(
        person, cells, events, 20.0, condition_on_current=True)[0]
    assert conditional[4] == pytest.approx(0.03)
    assert conditional[10] == 0.0
    assert sign_feature_rows(
        person, cells, events, 29.5, condition_on_current=True)[0, 4] == pytest.approx(0.01)


def test_event_conditioned_cache_preserves_observations_and_excludes_future_events():
    data = build_transition_samples(
        [str(REPO / "runs/intervention_matrix_v3")], horizons=(0.5, 2.0),
        frame_cap=12, person_cap=10, seeds=[0], event_offsets=(0.0, 0.2),
        allow_event_at_current=True)
    assert np.any(data["action_conditioned"])
    assert np.any(data["event_count"] == 0)
    assert not np.any((data["direct"] > 0.5) & data["no_contact"])
    for group in np.unique(data["group"][data["action_conditioned"]]):
        group = int(group)
        assert data["event_index"][data["group"] == group][0] >= 0
        assert f"group_observed_sign_targets_{group}" in data
    first = int(np.flatnonzero(data["action_conditioned"])[0])
    source = str(data["source_files"][int(data["source"][first])])
    events = json.loads(Path(source).with_suffix(".event.json").read_text())["events"]
    current_t = float(data["current_t"][first])
    future_t = current_t + float(data["horizon"][first])
    assert all(not (current_t + 1e-6 < float(event.get("effective_t", event["t"])) <= future_t + 1e-6)
               for event in events)
    rows = load_rows(source)
    observed = min(rows, key=lambda row: abs(float(row["t"]) - current_t))
    group = int(data["group"][first])
    np.testing.assert_array_equal(
        data[f"group_observed_sign_targets_{group}"], observed["cells"]["sign_targets"])


def test_default_builder_is_bitwise_identical_to_schema3_cache():
    root = REPO / "runs/intervention_matrix_v3"
    actual = build_transition_samples(
        [str(root)], horizons=(0.5,), frame_cap=1, person_cap=2, seeds=[0])
    with np.load(REPO / "runs/person_transition_v2_cache/samples.npz", allow_pickle=False) as old:
        sources = old["source_files"][old["source"]]
        expected = set(zip(np.asarray(actual["source_files"])[actual["source"]].tolist(),
                           actual["current_t"].tolist(), actual["person_id"].tolist(),
                           actual["requested_horizon"].tolist()))
        selected = np.fromiter((key in expected for key in zip(
            sources.tolist(), old["current_t"].tolist(), old["person_id"].tolist(),
            old["requested_horizon"].tolist())), dtype=bool, count=len(old["base"]))
        assert selected.sum() == len(actual["base"])
        for key in ("base", "signs", "exits", "current_velocity", "future_velocity",
                    "current_position", "future_position", "destination", "current_target",
                    "direct", "direct_known", "eligible", "no_contact", "horizon",
                    "event_index", "response_sign_id", "response_event_index"):
            np.testing.assert_array_equal(actual[key], old[key][selected], err_msg=key)
