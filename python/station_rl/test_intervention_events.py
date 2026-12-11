import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.run_intervention_matrix_v3 import resolve_run_layout

from station_rl.intervention_events import (
    action_events_for_arm,
    assert_actual_action_events,
    build_matrix_report,
    exit_oscillations,
    person_value,
    response_strata,
    sampling_interval,
    validate_v2_person,
)


def test_layout_population_options_preserve_defaults_and_allow_independent_conditions():
    sandbox = Path("/repo/_sandbox")
    layout, pedestrians = resolve_run_layout(SimpleNamespace(sandbox=sandbox, layout=None, pedestrians=500))
    assert layout == sandbox / "runs/collection_sight/layouts_v11/hot_block.json"
    assert pedestrians == 500
    custom = sandbox / "runs/collection_sight/layouts_v11s/uniform.json"
    layout, pedestrians = resolve_run_layout(SimpleNamespace(sandbox=sandbox, layout=custom, pedestrians=750))
    assert layout == custom and pedestrians == 750
    with pytest.raises(ValueError):
        resolve_run_layout(SimpleNamespace(sandbox=sandbox, layout=None, pedestrians=0))


def test_person_value_supports_v1_and_v2():
    legacy = [7, 1, 2, 0.1, 0.2, "exit_s0", 2, 1]
    modern = {"id": 7, "target_exit": "exit_s0", "guidance_count": 1}
    assert person_value(legacy, "id") == 7
    assert person_value(legacy, "target_exit") == "exit_s0"
    assert person_value(modern, "target_exit") == "exit_s0"
    assert person_value(modern, "guidance_count") == 1


def _person(pid, target="exit_s0", readable=None, cooldown=0.0, guidance=1):
    return {
        "id": pid, "target_exit": target,
        "readable_sign_ids": readable or [],
        "cooldown_remaining": cooldown,
        "guidance_count": guidance,
        "last_read_sign_id": readable[0] if readable else "",
        "last_sign_read_sim_time": 20.0,
        "last_destination_change_sim_time": 20.0,
        "target_is_fallback": False,
    }


def test_godot_cooldown_default_override_and_telemetry_fields():
    result = subprocess.run(
        ["/Applications/Godot.app/Contents/MacOS/Godot", "--headless", "--path", ".", "--script", "tests/test_intervention_telemetry.gd"],
        cwd="/Volumes/MacSSD/Library/VibeCoding/WorldModel/Godot_LearningAgents",
        text=True, capture_output=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "TELEMETRY_PASS" in result.stdout


def test_sampling_interval_uses_real_event_time():
    assert sampling_interval(19.5, 20.0) == 0.5
    assert sampling_interval(20.0, 20.0) == 0.2
    assert sampling_interval(20.2, 20.0) == 0.2
    assert sampling_interval(20.4, 20.0) == 0.2
    assert sampling_interval(30.0, 20.0) == 0.5
    assert sampling_interval(30.2, 20.0) == 0.5
    assert sampling_interval(31.0, 20.0) == 0.5
    assert sampling_interval(50.0, 20.0) == 1.0
    event_times = [20.0, 36.0, 50.0]
    assert sampling_interval(35.8, event_times) == 0.5
    assert sampling_interval(36.0, event_times) == 0.2
    assert sampling_interval(49.8, event_times) == 0.5
    assert sampling_interval(50.0, event_times) == 0.2
    assert sampling_interval(70.0, event_times) == 0.5
    assert sampling_interval(81.0, event_times) == 1.0


def test_v2_person_contract_and_action_events():
    person = {
        "id": 0, "x": 1, "z": 2, "vx": 0, "vz": 0,
        "target_exit": "exit_s0", "sign_state": 2, "guidance_count": 1,
        "nav_target_x": 3, "nav_target_z": 4, "path_dir_x": 1, "path_dir_z": 0,
        "readable_sign_ids": ["sign_19"], "sign_distance": 2.0, "sign_los": True,
        "cooldown_remaining": 0.0, "sign_compliant": True, "target_is_fallback": False, "is_queued": False,
        "last_sign_read_sim_time": 10.0, "last_read_sign_id": "sign_19",
        "last_destination_change_sim_time": 10.0,
    }
    validate_v2_person(person)
    assert action_events_for_arm("static_c0", 20.0) == []
    single = action_events_for_arm("single_c0", 20.0)
    assert single == [{"t": 20.0, "sign_id": "sign_19", "old_target": "exit_s0", "new_target": "exit_e1"}]
    multi = action_events_for_arm("multi_c0", 20.0)
    assert [event["sign_id"] for event in multi] == ["sign_13", "sign_16", "sign_19"]
    assert all(event["t"] == 20.0 and event["new_target"] == "exit_e1" for event in multi)


def _matrix_seed(arm, responders=1):
    return {
        "arm": arm, "seed": 0, "repro_identical": True, "prefix_equal": True,
        "strata": {"responded": list(range(responders)), "no_contact": [99]},
        "oscillations": 0, "series": [], "persistence": {},
    }


def test_matrix_report_requires_four_arms_and_keeps_no_contact_out():
    per_seed = [_matrix_seed(arm) for arm in ("static_c6", "static_c0", "single_c0", "multi_c0")]
    report = build_matrix_report(per_seed, ["a.jsonl"], [0.5, 1.0])
    assert report["mechanism_pass"]
    assert report["arm_summaries"]["multi_c0"]["responder_mean"] == 1.0
    assert report["arm_summaries"]["multi_c0"]["mechanism_pass"]
    assert report["arm_summaries"]["multi_c0"]["no_contact_mean"] == 1.0
    assert build_matrix_report(per_seed[:-1], ["a.jsonl"], [0.5])["mechanism_pass"] is False
    bad = [_matrix_seed(arm, responders=0 if arm == "multi_c0" else 1) for arm in ("static_c6", "static_c0", "single_c0", "multi_c0")]
    assert not build_matrix_report(bad, ["a.jsonl"], [0.5])["mechanism_pass"]
    assert not build_matrix_report(bad, ["a.jsonl"], [0.5])["arm_summaries"]["multi_c0"]["mechanism_pass"]


def test_exit_oscillations_detects_return_to_previous_target():
    rows = [
        {"t": 20.0, "persons": [{"id": 0, "target_exit": "exit_s0"}]},
        {"t": 21.0, "persons": [{"id": 0, "target_exit": "exit_e1"}]},
        {"t": 25.0, "persons": [{"id": 0, "target_exit": "exit_s0"}]},
    ]
    assert exit_oscillations(rows, window_s=6.0) == 1


def test_response_strata_requires_actual_read_of_changed_sign():
    rows = [
        {"t": 20.0, "persons": [_person(0)]},
        {"t": 20.5, "persons": [_person(0, target="exit_e1")]},
    ]
    result = response_strata(rows, 20.0, ["sign_19"], "exit_s0", "exit_e1")
    assert result["responded"] == []
    assert result["no_contact"] == [0]


def test_response_strata_uses_latest_contact_conditions():
    rows = [
        {"t": 20.0, "persons": [_person(0, readable=["sign_19"], cooldown=2.0)]},
        {"t": 20.5, "persons": [_person(0, readable=["sign_19"], cooldown=0.0)]},
        {"t": 21.0, "persons": [_person(0, readable=["sign_19"], cooldown=0.0)]},
    ]
    result = response_strata(rows, 20.0, ["sign_19"], "exit_s0", "exit_e1")
    assert result["cooldown_blocked"] == []
    assert result["other_unresponded"] == [0]


def test_actual_action_events_validate_plan_and_sign_targets():
    events = action_events_for_arm("single_c0", 20.0)
    rows = [
        {"t": 19.5, "cells": {"sign_ids": ["sign_19"], "sign_targets": [2], "exit_ids": ["exit_e1", "exit_n3", "exit_s0", "exit_w2"]}, "action_events": events},
        {"t": 20.2, "cells": {"sign_ids": ["sign_19"], "sign_targets": [0], "exit_ids": ["exit_e1", "exit_n3", "exit_s0", "exit_w2"]}, "action_events": events},
    ]
    assert_actual_action_events(rows, events, 20.0)
    rows[1]["action_events"] = []
    try:
        assert_actual_action_events(rows, events, 20.0)
        assert False, "missing row event metadata must fail"
    except ValueError:
        pass


def test_response_strata_keeps_nonresponders_separate():
    rows = [
        {"t": 20.0, "persons": [
            _person(0, readable=["sign_19"]),
            _person(1),
            _person(2, readable=["sign_19"], cooldown=4.0),
            _person(3, readable=["sign_19"], guidance=3),
            _person(4),
            _person(5, target="exit_e1", readable=["sign_19"]),
            _person(6, readable=["sign_19"]),
        ]},
        {"t": 20.5, "persons": [
            _person(0, target="exit_e1", readable=["sign_19"]),
            _person(1),
            _person(2, readable=["sign_19"], cooldown=4.0),
            _person(3, readable=["sign_19"], guidance=3),
            _person(4),
            _person(5, target="exit_e1", readable=["sign_19"]),
            _person(6, readable=["sign_19"]),
        ]},
        {"t": 21.0, "persons": [
            _person(0, target="exit_e1", readable=["sign_19"]),
            _person(1, target="exit_e1", readable=["sign_19"]),
            _person(2, readable=["sign_19"], cooldown=4.0),
            _person(3, readable=["sign_19"], guidance=3),
            _person(4),
            _person(5, target="exit_e1", readable=["sign_19"]),
            _person(6, readable=["sign_19"]),
        ]},
    ]
    result = response_strata(rows, 20.0, ["sign_19"], "exit_s0", "exit_e1")
    assert result["responded"] == [0, 1]
    assert result["late_contact_responded"] == [1]
    assert result["cooldown_blocked"] == [2]
    assert result["guidance_blocked"] == [3]
    assert result["no_contact"] == [4]
    assert result["same_target"] == [5]
    assert result["other_unresponded"] == [6]


def test_response_strata_rejects_stale_read_and_fallback():
    for stale, fallback in ((True, False), (False, True)):
        initial = _person(0, readable=["sign_19"])
        changed = _person(0, target="exit_e1", readable=["sign_19"])
        changed["last_sign_read_sim_time"] = 19.0 if stale else 20.1
        changed["last_destination_change_sim_time"] = 20.5
        changed["target_is_fallback"] = fallback
        rows = [{"t": 20.0, "persons": [initial]}, {"t": 20.5, "persons": [changed]}]
        result = response_strata(rows, 20.0, ["sign_19"], "exit_s0", "exit_e1")
        assert result["responded"] == []
