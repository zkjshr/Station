import math

from station_rl.sign_perception import sign_perception


def _person(pid, x, z, target="exit_s0", readable=None, cooldown=0.0, guidance=1,
            compliant=True, queued=False, vx=0.0, vz=0.0, path_x=0.0, path_z=0.0):
    return {
        "id": pid, "x": x, "z": z, "vx": vx, "vz": vz,
        "target_exit": target, "readable_sign_ids": ["sign_19"] if readable is None else readable,
        "cooldown_remaining": cooldown, "guidance_count": guidance,
        "sign_compliant": compliant, "is_queued": queued,
        "path_dir_x": path_x, "path_dir_z": path_z,
    }


def test_sign_perception_separates_eligible_blocked_and_approaching():
    persons = [
        _person(0, 1, 0),
        _person(1, 2, 0, cooldown=3.0),
        _person(2, 3, 0, guidance=3),
        _person(3, 4, 0, compliant=False),
        _person(4, 5, 0, target="exit_e1"),
        _person(5, 15, 0, vx=-1.0, path_x=-1.0),
        _person(6, 20, 0, vx=1.0, path_x=1.0),
        _person(7, 1, 1, queued=True),
        _person(8, 100, 0, vx=10.0),
    ]
    result = sign_perception(persons, "sign_19", (0, 0), candidate_exit="exit_e1")
    assert result["total"] == 6
    assert result["eligible_count"] == 1
    assert result["cooldown_blocked"] == 1
    assert result["guidance_blocked"] == 1
    assert result["noncompliant"] == 1
    assert result["same_target"] == 1
    assert result["queued"] == 1
    assert result["by_target"] == {"exit_s0": 5, "exit_e1": 1}
    assert result["approaching_5"] == 1
    assert result["approaching_10"] == 1
    assert result["approaching_15"] == 1
    assert math.isclose(result["mean_speed"], 0.25)
    assert math.isclose(result["mean_vx"], 0.0)
    assert math.isclose(result["mean_vz"], 0.0)
    assert math.isclose(result["mean_path_dir_x"], 0.0)
    assert math.isclose(result["mean_path_dir_z"], 0.0)
    assert result["toward_count"] == 1
    assert result["away_count"] == 1
    assert result["lateral_count"] == 6
    assert result["stationary_count"] == 6
    assert result["direction_histogram"] == {"E": 1, "W": 1}
    assert result["by_target_exit_count"] == {"exit_s0": 5, "exit_e1": 1}
    assert result["eta_mean_s"] == 5.0
    assert result["eta_median_s"] == 5.0
    assert result["eta_min_s"] == 5.0
    assert result["eta_max_s"] == 5.0


def test_sign_perception_has_null_eta_when_nobody_approaches():
    result = sign_perception([], "sign_19", (0, 0), candidate_exit="exit_e1")
    assert result["eta_mean_s"] is None
    assert result["eta_median_s"] is None
    assert result["direction_histogram"] == {}
