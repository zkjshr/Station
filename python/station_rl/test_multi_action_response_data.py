import json

import numpy as np

from station_rl.regional_response_data import multi_action_labels


def _person(pid, target="old", signs=None, queued=False):
    return {
        "id": pid, "x": 0.0, "z": 0.0, "vx": 0.0, "vz": 0.0,
        "target_exit": target, "readable_sign_ids": signs or [],
        "cooldown_remaining": 0.0, "guidance_count": 0,
        "sign_compliant": True, "is_queued": queued,
        "target_is_fallback": False, "last_read_sign_id": "",
        "last_sign_read_sim_time": -1.0, "last_destination_change_sim_time": -1.0,
        "nav_target_x": 0.0, "nav_target_z": 0.0, "path_dir_x": 0.0, "path_dir_z": 0.0,
        "sign_distance": 0.0, "sign_los": True, "sign_state": 0,
    }


def _respond(person, sign, target):
    person = dict(person)
    person.update({"target_exit": target, "last_read_sign_id": sign,
                   "last_sign_read_sim_time": 0.1,
                   "last_destination_change_sim_time": 0.2})
    return person


def test_multi_action_labels_assign_each_person_to_one_sign():
    actions = [
        {"sign_id": "sign_a", "old_target": "old", "new_target": "new_a",
         "effective_t": 0.0, "pos": [0.0, 0.0]},
        {"sign_id": "sign_b", "old_target": "old", "new_target": "new_b",
         "effective_t": 0.0, "pos": [2.0, 0.0]},
    ]
    first = _person(1, signs=["sign_a", "sign_b"])
    second = _person(2, signs=["sign_b", "sign_a"])
    second["x"] = 1.1
    second["z"] = 0.0
    same_target = _person(3, target="new_a", signs=["sign_a", "sign_b"])
    queued = _person(4, signs=["sign_a", "sign_b"], queued=True)
    current = {"t": 0.0, "persons": [first, second, same_target, queued]}
    future = {"t": 1.0, "persons": [
        _respond(first, "sign_a", "new_a"), _respond(second, "sign_b", "new_b"),
        same_target, queued]}
    grid = {"nx": 1, "nz": 1, "cell": 10.0, "ox": -5.0, "oz": -5.0}
    labels = multi_action_labels([current, future], 0, 1, actions, grid)
    assert np.array_equal(labels["eligible_set"], np.asarray([[1.0, 1.0]]))
    assert np.array_equal(labels["early_set"], np.asarray([[1.0, 1.0]]))
    assert np.array_equal(labels["late_set"], np.zeros((1, 2)))
    assert labels["eligible_set"].sum() == 2.0
    assert labels["early_set"].sum() == 2.0


def test_multi_action_labels_preserve_input_action_column_order():
    actions = [
        {"sign_id": "sign_b", "old_target": "old", "new_target": "new_b",
         "effective_t": 0.0, "pos": [0.0, 0.0]},
        {"sign_id": "sign_a", "old_target": "old", "new_target": "new_a",
         "effective_t": 0.0, "pos": [2.0, 0.0]},
    ]
    person = _person(1, signs=["sign_a", "sign_b"])
    current = {"t": 0.0, "persons": [person]}
    future = {"t": 1.0, "persons": [_respond(person, "sign_b", "new_b")]}
    grid = {"nx": 1, "nz": 1, "cell": 10.0, "ox": -5.0, "oz": -5.0}
    labels = multi_action_labels([current, future], 0, 1, actions, grid)
    assert np.array_equal(labels["eligible_set"], np.asarray([[1.0, 0.0]]))
    assert np.array_equal(labels["early_set"], np.asarray([[1.0, 0.0]]))


def test_first_only_arm_schedule_keeps_only_first_event_time():
    from tools.run_intervention_matrix_v3 import events_for_arm

    events = [
        {"effective_t": 10.0, "sign_id": "sign_19"},
        {"effective_t": 10.0, "sign_id": "sign_13"},
        {"effective_t": 35.0, "sign_id": "sign_13"},
    ]
    assert events_for_arm(events, "first_only") == events[:2]
    assert events_for_arm(events, "static") == []
    assert events_for_arm(events, "intervention") == events


def test_source_files_include_first_only_arm(tmp_path):
    from station_rl.field_response_data import _source_files

    (tmp_path / "config.json").write_text(json.dumps({"families": ["multi_seq"]}))
    (tmp_path / "multi_seq" / "first_only").mkdir(parents=True)
    (tmp_path / "multi_seq" / "first_only" / "seed0_rep0_t120.jsonl").write_text("{}\n")
    rows = list(_source_files(tmp_path))
    assert len(rows) == 1
    assert rows[0][0:2] == ("multi_seq", "first_only")


def test_first_only_sampling_uses_full_event_schedule(tmp_path):
    import json
    from station_rl.field_response_data import _sampling_times

    (tmp_path / "config.json").write_text(json.dumps({"effective_events": {
        "multi_seq": [{"effective_t": 10.0}, {"effective_t": 35.0}]}}))
    (tmp_path / "seed0_rep0_t120.event.json").write_text(json.dumps({
        "arm": "first_only", "sample_times": [10.0]}))
    times = _sampling_times(
        tmp_path / "seed0_rep0_t120.jsonl", [],
        json.loads((tmp_path / "config.json").read_text()))
    assert 35.0 in times


def test_source_eligibility_includes_other_exit_and_unassigned_people():
    actions = [{"sign_id": "sign_a", "old_target": "old", "new_target": "new",
                "effective_t": 0.0, "pos": [0.0, 0.0]}]
    other = _person(1, target="other", signs=["sign_a"])
    empty = _person(2, target="", signs=["sign_a"])
    empty["guidance_count"] = 3
    current = {"t": 0.0, "persons": [other, empty], "cells": {
        "exit_ids": ["old", "other", "new"], "sign_ids": ["sign_a"],
        "signs": [[0.0, 0.0, 0.0, 1.0]], "sign_targets": [0]}}
    future = {"t": 0.5, "persons": [
        _respond(other, "sign_a", "new"), _respond(empty, "sign_a", "new")]}
    grid = {"nx": 1, "nz": 1, "cell": 10.0, "ox": -5.0, "oz": -5.0}
    labels = multi_action_labels([current, future], 0, 1, actions, grid)
    assert np.array_equal(labels["eligible_source"], np.asarray([[[0.0, 1.0, 0.0]]]))
    assert np.array_equal(labels["eligible_unassigned"], np.asarray([[1.0]]))
    assert np.array_equal(labels["early_source"], labels["eligible_source"])
    assert np.array_equal(labels["early_unassigned"], labels["eligible_unassigned"])
    assert labels["eligible_set"].sum() == 2.0
    assert labels["early"].sum() == 2.0


def test_nearest_unchanged_readable_sign_blocks_changed_action():
    actions = [{"sign_id": "sign_a", "old_target": "old", "new_target": "new",
                "effective_t": 0.0, "pos": [2.0, 0.0]}]
    person = _person(1, target="old", signs=["sign_a", "sign_near"])
    current = {"t": 0.0, "persons": [person], "cells": {
        "exit_ids": ["old", "new"], "sign_ids": ["sign_a", "sign_near"],
        "signs": [[2.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]],
        "sign_targets": [0, 0]}}
    future = {"t": 0.5, "persons": [person]}
    grid = {"nx": 1, "nz": 1, "cell": 10.0, "ox": -5.0, "oz": -5.0}
    labels = multi_action_labels([current, future], 0, 1, actions, grid)
    assert labels["eligible_set"].sum() == 0.0
    assert labels["early"].sum() == 0.0


def test_unassigned_fraction_uses_all_people_as_denominator():
    from station_rl.regional_response_data import unassigned_fraction

    people = [_person(1, target="old"), _person(2, target="")]
    grid = {"nx": 1, "nz": 1, "cell": 10.0, "ox": -5.0, "oz": -5.0}
    assert np.array_equal(unassigned_fraction(people, grid), np.asarray([0.5], dtype=np.float32))


def test_source_cache_augmentation_uses_raw_frames_and_preserves_base_state(tmp_path):
    from station_rl.regional_response_data import augment_source_eligible_cache
    from station_rl.test_regional_field_model import _group

    other = _person(1, target="other", signs=["sign_a"])
    empty = _person(2, target="", signs=["sign_a"])
    cells = {"exit_ids": ["old", "other", "new"], "sign_ids": ["sign_a"],
             "signs": [[0.0, 0.0, 0.0, 1.0]], "sign_targets": [0],
             "grid": {"nx": 1, "nz": 1, "cell": 10.0, "ox": -5.0, "oz": -5.0},
             "density": [0.08], "speed": [0.0], "vx": [0.0], "vz": [0.0],
             "intent": [0.0, 0.5, 0.0], "walkable": [1.0], "connect": [0.0, 0.0],
             "exits": [[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]] * 3}
    rows = [{"t": 0.0, "persons": [other, empty], "cells": cells},
            {"t": 0.5, "persons": [_respond(other, "sign_a", "new"),
                                   _respond(empty, "sign_a", "new")], "cells": cells}]
    source = tmp_path / "source.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    data = _group(cells=1, exits=3, signs=1, action=True)
    data["group_action_new_target"][0, 0] = 2
    data.update({"source_files": np.asarray([str(source)]), "group_source": np.zeros(1, dtype=int),
                 "group_future_t": np.asarray([0.5]), "group_action_effective_t": np.zeros((1, 1)),
                 "group_horizon": np.asarray([0.5]), "group_requested_horizon": np.asarray([0.5]),
                 "input_keys": np.asarray(["group_current_*"]),
                 "label_keys": np.asarray(["group_future_*"])})
    base = tmp_path / "base.npz"
    out = tmp_path / "source.npz"
    np.savez(base, **data)
    result = augment_source_eligible_cache(base, out)
    assert out.is_file()
    assert np.array_equal(result["group_current_0"], data["group_current_0"])
    assert np.array_equal(result["group_current_unassigned_0"], np.asarray([0.5], dtype=np.float32))
    assert np.array_equal(result["group_future_unassigned_0"], np.asarray([0.0], dtype=np.float32))
    assert np.array_equal(result["group_action_eligible_source_0"], np.asarray([[[0.0, 1.0, 0.0]]]))
    assert np.array_equal(result["group_action_eligible_unassigned_0"], np.asarray([[1.0]]))
    assert "group_action_eligible_source_*" in result["input_keys"]
    assert "group_responder_early_*" in result["label_keys"]


def test_legacy_response_cache_keeps_old_source_filter(tmp_path):
    from station_rl.regional_response_data import augment_response_cache
    from station_rl.test_regional_field_model import _group

    other = _person(1, target="other", signs=["sign_a"])
    empty = _person(2, target="", signs=["sign_a"])
    cells = {"exit_ids": ["old", "other", "new"], "sign_ids": ["sign_a"],
             "signs": [[0.0, 0.0, 0.0, 1.0]], "sign_targets": [0],
             "grid": {"nx": 1, "nz": 1, "cell": 10.0, "ox": -5.0, "oz": -5.0},
             "density": [0.08], "speed": [0.0], "vx": [0.0], "vz": [0.0],
             "intent": [0.0, 0.5, 0.0], "walkable": [1.0], "connect": [0.0, 0.0],
             "exits": [[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]] * 3}
    rows = [{"t": 0.0, "persons": [other, empty], "cells": cells},
            {"t": 0.5, "persons": [_respond(other, "sign_a", "new"),
                                   _respond(empty, "sign_a", "new")], "cells": cells}]
    source = tmp_path / "source.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    data = _group(cells=1, exits=3, signs=1, action=True)
    data["group_action_new_target"][0, 0] = 2
    data.update({"source_files": np.asarray([str(source)]), "group_source": np.zeros(1, dtype=int),
                 "group_future_t": np.asarray([0.5]), "group_action_effective_t": np.zeros((1, 1)),
                 "group_horizon": np.asarray([0.5]), "group_requested_horizon": np.asarray([0.5]),
                 "input_keys": np.asarray(["group_current_*"]),
                 "label_keys": np.asarray(["group_future_*"])})
    base = tmp_path / "base.npz"
    np.savez(base, **data)
    result = augment_response_cache(base, tmp_path / "legacy.npz")
    assert result["group_responder_eligible_0"].sum() == 0.0
    assert result["group_responder_early_0"].sum() == 0.0
    assert result["group_action_eligible_set_0"].sum() == 0.0
