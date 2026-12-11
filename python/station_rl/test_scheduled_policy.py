import json

import numpy as np
import pytest

from station_rl.policy_zoo import make_policy


@pytest.fixture
def layout_path(tmp_path):
    path = tmp_path / "layout.json"
    path.write_text(json.dumps({
        "exits": [
            {"id": "exit_s0", "pos": [0, 10]},
            {"id": "exit_e1", "pos": [10, 0]},
        ],
        "signs": [
            {"id": "sign_13", "pos": [0, 9]},
            {"id": "sign_19", "pos": [9, 0]},
        ],
    }))
    return path


def scheduled_policy(layout_path, events):
    return make_policy(
        "schedule@" + json.dumps(events), n_agents=2, n_actions=2,
        layout_path=str(layout_path),
    )


def actions(policy):
    action, log_prob, value = policy.act({})
    assert np.array_equal(log_prob, np.zeros(2, dtype=np.float32))
    assert value == 0.0
    return action.tolist()


def test_defaults_to_nearest_exit_and_does_not_apply_future_event(layout_path):
    policy = scheduled_policy(layout_path, [
        {"t": 10.0, "sign_id": "sign_13", "target_exit": "exit_e1"},
    ])
    assert [actions(policy) for _ in range(5)] == [[1, 0]] * 5
    assert actions(policy) == [0, 0]


def test_applies_sequential_events_on_the_two_second_control_grid(layout_path):
    policy = scheduled_policy(layout_path, [
        {"t": 10.0, "sign_id": "sign_13", "target_exit": "exit_e1"},
        {"t": 20.0, "sign_id": "sign_19", "target_exit": "exit_s0"},
        {"t": 35.0, "sign_id": "sign_13", "target_exit": "exit_s0"},
    ])
    for expected_time, expected in [
        (0, [1, 0]), (2, [1, 0]), (4, [1, 0]), (6, [1, 0]), (8, [1, 0]),
        (10, [0, 0]), (12, [0, 0]), (14, [0, 0]), (16, [0, 0]), (18, [0, 0]),
        (20, [0, 1]), (22, [0, 1]), (24, [0, 1]), (26, [0, 1]), (28, [0, 1]),
        (30, [0, 1]), (32, [0, 1]), (34, [0, 1]), (36, [1, 1]),
    ]:
        assert actions(policy) == expected, expected_time


def test_applies_multiple_sign_changes_at_the_same_time(layout_path):
    policy = scheduled_policy(layout_path, [
        {"t": 4.0, "sign_id": "sign_13", "target_exit": "exit_e1"},
        {"t": 4.0, "sign_id": "sign_19", "target_exit": "exit_s0"},
    ])
    assert actions(policy) == [1, 0]
    assert actions(policy) == [1, 0]
    assert actions(policy) == [0, 1]


@pytest.mark.parametrize("events", [
    [{"t": -0.1, "sign_id": "sign_13", "target_exit": "exit_e1"}],
    [{"t": 4.0, "sign_id": "sign_13", "target_exit": "exit_e1"},
     {"t": 2.0, "sign_id": "sign_19", "target_exit": "exit_s0"}],
    [{"t": 4.0, "sign_id": "missing", "target_exit": "exit_e1"}],
    [{"t": 4.0, "sign_id": "sign_13", "target_exit": "missing"}],
    [{"t": 4.0, "sign_id": "sign_13", "target_exit": "exit_e1"},
     {"t": 4.0, "sign_id": "sign_13", "target_exit": "exit_s0"}],
])
def test_rejects_invalid_schedule(layout_path, events):
    with pytest.raises(ValueError):
        scheduled_policy(layout_path, events)
