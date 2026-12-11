import numpy as np

from station_rl.intent_response_data import (
    FEATURE_NAMES,
    class_index,
    is_direct_response,
    seed_split,
    switch_label,
    select_frame_indices,
    select_persons,
    time_index,
)


def test_prediction_horizon_is_not_action_age():
    assert "prediction_horizon" in FEATURE_NAMES
    assert "action_age" in FEATURE_NAMES
    assert FEATURE_NAMES.index("prediction_horizon") != FEATURE_NAMES.index("action_age")


def test_direct_response_requires_real_intervention():
    event = {"t": 20.0, "sign_id": "sign_19", "old_target": "exit_s0", "new_target": "exit_s0"}
    assert not is_direct_response("exit_s0", "exit_s0", "sign_19", event)
    event["new_target"] = "exit_e1"
    assert is_direct_response("exit_s0", "exit_e1", "sign_19", event)


def test_switch_label_excludes_evacuation():
    assert switch_label("exit_s0", "exit_e1")
    assert not switch_label("exit_s0", "__evac__")


def test_seed_split_is_exclusive():
    assert {seed_split(seed) for seed in range(6)} == {"train"}
    assert seed_split(6) == "val"
    assert seed_split(7) == "test"


def test_time_index_uses_real_samples_and_rejects_missing_horizon():
    times = np.array([20.0, 20.2, 20.5, 21.0])
    assert time_index(times, 0, 0.5) == 2
    assert time_index(times, 1, 20.0) is None
    assert time_index(times, 0, 30.0) is None


def test_class_index_distinguishes_none_and_evac():
    assert class_index("__none__") == 0
    assert class_index("__evac__") == 5
    assert class_index("exit_e1") == 1


def test_sampling_is_deterministic_and_keeps_contact_strata():
    people = [{"id": i, "readable_sign_ids": ["sign_19"] if i % 3 == 0 else []} for i in range(20)]
    a = select_persons(people, cap=8)
    b = select_persons(people, cap=8)
    assert a == b
    assert len(a) == 8
    assert any(person["readable_sign_ids"] for person in a)
    assert any(not person["readable_sign_ids"] for person in a)
    assert select_frame_indices(100, 24) == select_frame_indices(100, 24)
    assert len(select_frame_indices(100, 24)) == 24


def test_large_sampling_preserves_contact_and_noncontact_quotas():
    contact = [{"id": i, "readable_sign_ids": ["sign_19"]} for i in range(100)]
    noncontact = [{"id": 100 + i, "readable_sign_ids": []} for i in range(100)]
    selected = select_persons(contact + noncontact, cap=80)
    assert sum(bool(person["readable_sign_ids"]) for person in selected) == 40
    assert sum(not person["readable_sign_ids"] for person in selected) == 40
