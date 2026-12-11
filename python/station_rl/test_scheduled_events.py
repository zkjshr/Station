import numpy as np
import pytest

from station_rl.scheduled_events import (
    materialize_events,
    scheduled_rows_equal,
    validate_observed_schedule,
    validate_scheduled_actions,
)


SIGNS = ["sign_13", "sign_19"]
EXITS = ["exit_e1", "exit_s0"]


def test_materializes_control_times_and_actual_old_targets():
    geometry = {
        "exits": [
            {"id": "exit_e1", "pos": [10, 0]},
            {"id": "exit_s0", "pos": [0, 10]},
        ],
        "signs": [
            {"id": "sign_13", "pos": [0, 9]},
            {"id": "sign_19", "pos": [9, 0]},
        ],
    }
    events = materialize_events([
        {"t": 35.0, "sign_id": "sign_13", "target_exit": "exit_e1"},
        {"t": 50.0, "sign_id": "sign_13", "target_exit": "exit_s0"},
    ], geometry)
    assert events == [
        {"t": 35.0, "effective_t": 36.0, "sign_id": "sign_13",
         "old_target": "exit_s0", "new_target": "exit_e1"},
        {"t": 50.0, "effective_t": 50.0, "sign_id": "sign_13",
         "old_target": "exit_e1", "new_target": "exit_s0"},
    ]


def _actions(rows):
    return np.asarray([rows], dtype=np.int64)


def test_action_validation_checks_longer_arm_after_static_episode_ended():
    static = _actions([[0, 0], [0, 0]])
    intervention = _actions([[0, 0], [0, 0], [0, 1], [0, 1], [1, 1]])
    events = [
        {"t": 4.0, "effective_t": 4.0, "sign_id": "sign_19",
         "old_target": "exit_e1", "new_target": "exit_s0"},
        {"t": 8.0, "effective_t": 8.0, "sign_id": "sign_13",
         "old_target": "exit_e1", "new_target": "exit_s0"},
    ]
    result = validate_scheduled_actions(static, 2, intervention, 5, events, SIGNS, EXITS)
    assert [event["effective_t"] for event in result] == [4.0, 8.0]

    wrong = intervention.copy()
    wrong[0, 4, 1] = 0
    with pytest.raises(ValueError, match="sign_19"):
        validate_scheduled_actions(static, 2, wrong, 5, events, SIGNS, EXITS)

    undeclared = intervention.copy()
    undeclared[0, 3, 0] = 1
    with pytest.raises(ValueError, match="sign_13"):
        validate_scheduled_actions(static, 2, undeclared, 5, events, SIGNS, EXITS)


def test_observed_sign_targets_match_every_event_and_reject_extra_changes():
    events = [
        {"t": 4.0, "effective_t": 4.0, "sign_id": "sign_19",
         "old_target": "exit_e1", "new_target": "exit_s0"},
        {"t": 8.0, "effective_t": 8.0, "sign_id": "sign_13",
         "old_target": "exit_e1", "new_target": "exit_s0"},
    ]

    def row(t, targets):
        return {"t": t, "cells": {
            "sign_ids": SIGNS, "exit_ids": EXITS, "sign_targets": targets,
        }, "action_events": events}

    rows = [row(0.0, [0, 0]), row(3.5, [0, 0]), row(4.0, [0, 0]),
            row(4.2, [0, 1]), row(7.5, [0, 1]), row(8.0, [0, 1]),
            row(8.2, [1, 1]), row(10.0, [1, 1])]
    validate_observed_schedule(rows, events)
    boundary_new = [dict(item) for item in rows]
    boundary_new[2] = row(4.0, [0, 1])
    validate_observed_schedule(boundary_new, events)
    rows[6]["cells"]["sign_targets"] = [0, 1]
    with pytest.raises(ValueError, match="sign_13"):
        validate_observed_schedule(rows, events)


def test_observed_schedule_uses_commanded_baseline_after_precontrol_frame():
    rows = [
        {"t": 0.0, "cells": {"sign_ids": SIGNS, "exit_ids": EXITS,
                             "sign_targets": [0, 0]}, "action_events": []},
        {"t": 0.5, "cells": {"sign_ids": SIGNS, "exit_ids": EXITS,
                             "sign_targets": [1, 0]}, "action_events": []},
    ]
    validate_observed_schedule(rows, [], initial_targets=[1, 0])
    rows[1]["cells"]["sign_targets"] = [0, 0]
    with pytest.raises(ValueError, match="sign_13"):
        validate_observed_schedule(rows, [], initial_targets=[1, 0])


def test_repeat_comparison_only_relaxes_declared_sign_at_event_boundary():
    events = [{"effective_t": 4.0, "sign_id": "sign_19"}]

    def row(t, targets, density=0.1):
        return {"t": t, "persons": [{"id": 0, "x": 1.0}],
                "action_events": events,
                "cells": {"sign_ids": SIGNS, "sign_targets": targets, "density": [density, density]}}

    a = [row(4.0, [0, 0]), row(4.2, [0, 1])]
    b = [row(4.0, [0, 1]), row(4.2, [0, 1])]
    assert scheduled_rows_equal(a, b, events)
    assert not scheduled_rows_equal(a, [row(4.0, [1, 1]), row(4.2, [0, 1])], events)
    assert not scheduled_rows_equal(a, [row(4.0, [0, 1]), row(4.2, [0, 0])], events)
    assert not scheduled_rows_equal(a, [row(4.0, [0, 1], density=0.2), row(4.2, [0, 1])], events)
