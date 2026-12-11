import numpy as np

from station_rl.regional_response_data import responder_labels


def _person(pid, target="old", readable=True, cooldown=0.0, guidance=0,
            compliant=True, queued=False):
    return {
        "id": pid, "x": 0.0, "z": 0.0, "vx": 0.0, "vz": 0.0,
        "target_exit": target, "readable_sign_ids": ["sign"] if readable else [],
        "cooldown_remaining": cooldown, "guidance_count": guidance,
        "sign_compliant": compliant, "is_queued": queued,
        "target_is_fallback": False, "last_read_sign_id": "",
        "last_sign_read_sim_time": -1.0,
        "last_destination_change_sim_time": -1.0,
    }


def _responded(person, readable=True):
    person = dict(person)
    person.update({
        "target_exit": "new", "readable_sign_ids": ["sign"] if readable else [],
        "last_read_sign_id": "sign", "last_sign_read_sim_time": 0.1,
        "last_destination_change_sim_time": 0.2,
    })
    return person


def test_responder_labels_separate_eligible_early_and_late_contact():
    eligible_responder = _person(1)
    eligible_nonresponder = _person(2)
    late_contact = _person(3, readable=False)
    same_target = _person(4, target="new")
    cooldown = _person(5, cooldown=2.0)
    guidance = _person(6, guidance=3)
    noncompliant = _person(7, compliant=False)
    queued = _person(8, queued=True)
    current = {"t": 0.0, "persons": [
        eligible_responder, eligible_nonresponder, late_contact, same_target,
        cooldown, guidance, noncompliant, queued]}
    future = {"t": 1.0, "persons": [
        _responded(eligible_responder), eligible_nonresponder,
        _responded(late_contact), same_target, cooldown, guidance, noncompliant, queued]}
    grid = {"nx": 1, "nz": 1, "cell": 10.0, "ox": -5.0, "oz": -5.0}
    labels = responder_labels(
        [current, future], 0, 1, "sign", "old", "new", [0.0, 0.0], grid)
    assert np.array_equal(labels["eligible"], np.asarray([2.0]))
    assert np.array_equal(labels["early"], np.asarray([1.0]))
    assert np.array_equal(labels["late"], np.asarray([1.0]))
    assert np.array_equal(labels["readable"], np.asarray([7.0]))
    assert np.array_equal(labels["same_target"], np.asarray([1.0]))
    assert np.array_equal(labels["cooldown_blocked"], np.asarray([1.0]))
    assert np.array_equal(labels["guidance_blocked"], np.asarray([1.0]))
    assert np.array_equal(labels["noncompliant"], np.asarray([1.0]))
    assert np.array_equal(labels["queued"], np.asarray([1.0]))
