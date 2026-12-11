import json

import numpy as np
import pytest

from station_rl.sign_response import (
    FLIP_ARM,
    action_protocol_matches,
    assert_valid_pair,
    FLIP_FROM_EXIT,
    FLIP_SIGN_ID,
    FLIP_T,
    FLIP_TO_EXIT,
    build_mechanism_report,
    destination_latencies,
    load_rows,
    paired_prefix_equal,
    repro_rows_equal,
    persistence_errors,
    total_variation,
)


def test_total_variation():
    a = np.array([[1.0, 0.0], [0.5, 0.5]])
    b = np.array([[0.0, 1.0], [0.5, 0.5]])
    np.testing.assert_allclose(total_variation(a, b), [1.0, 0.0])


def test_destination_latency():
    rows = [
        {"t": 19.5, "persons": [[0, 0, 0, 0, 0, "exit_s0", 2, 1]]},
        {"t": 20.0, "persons": [[0, 0, 0, 0, 0, "exit_s0", 2, 1]]},
        {"t": 21.0, "persons": [[0, 0, 0, 0, 0, "exit_e1", 2, 2]]},
    ]
    assert destination_latencies(rows, 20.0, "exit_s0", "exit_e1") == [1.0]


def test_destination_latency_uses_pre_flip_target_and_first_change_only():
    rows = [
        {"t": 19.5, "persons": [[0, 0, 0, 0, 0, "exit_s0", 2, 1], [1, 0, 0, 0, 0, "exit_e1", 2, 1]]},
        {"t": 20.5, "persons": [[0, 0, 0, 0, 0, "exit_w2", 2, 2], [1, 0, 0, 0, 0, "exit_s0", 2, 2]]},
        {"t": 21.0, "persons": [[0, 0, 0, 0, 0, "exit_e1", 2, 3], [1, 0, 0, 0, 0, "exit_e1", 2, 3]]},
        {"t": 22.0, "persons": [[0, 0, 0, 0, 0, "exit_s0", 2, 3], [1, 0, 0, 0, 0, "exit_e1", 2, 3]]},
    ]
    assert destination_latencies(rows, 20.0, "exit_s0", "exit_e1") == []


def test_repro_rows_equal_allows_only_boundary_sign_target_race():
    a = [{"t": 20.0, "cells": {"sign_targets": [2], "density": [1]}, "persons": [], "action_events": []}]
    b = [{"t": 20.0, "cells": {"sign_targets": [0], "density": [1]}, "persons": [], "action_events": []}]
    assert repro_rows_equal(a, b, 20.0)
    a.append({"t": 20.5, "cells": {"sign_targets": [0], "density": [2]}, "persons": [], "action_events": []})
    b.append({"t": 20.5, "cells": {"sign_targets": [0], "density": [3]}, "persons": [], "action_events": []})
    assert not repro_rows_equal(a, b, 20.0)


def test_paired_prefix_ignores_action_event_metadata():
    a = [{"t": 20.0, "cells": {"density": [1]}, "persons": [], "action_events": []}]
    b = [{"t": 20.0, "cells": {"density": [1]}, "persons": [], "action_events": [{"sign_id": "sign_19"}]}]
    assert paired_prefix_equal(a, b, 20.0)


def test_paired_prefix_can_ignore_only_cooldown_telemetry():
    a = [{"t": 19.5, "cells": {}, "persons": [{"id": 0, "target_exit": "exit_s0", "cooldown_remaining": 5.0, "last_sign_read_sim_time": 18.0}]}]
    b = [{"t": 19.5, "cells": {}, "persons": [{"id": 0, "target_exit": "exit_s0", "cooldown_remaining": 0.0, "last_sign_read_sim_time": 18.0}]}]
    assert paired_prefix_equal(a, b, 20.0, ignore_person_keys={"cooldown_remaining", "last_sign_read_sim_time"})
    b[0]["persons"][0]["target_exit"] = "exit_e1"
    assert not paired_prefix_equal(a, b, 20.0, ignore_person_keys={"cooldown_remaining", "last_sign_read_sim_time"})


def test_paired_prefix_requires_same_records_and_times():
    a = [{"t": 19.5, "cells": {"density": [1]}, "persons": []}, {"t": 20.0, "cells": {"density": [2]}, "persons": []}]
    assert paired_prefix_equal(a, a, 20.0)
    b = [{"t": 19.5, "cells": {"density": [9]}, "persons": []}, {"t": 20.0, "cells": {"density": [2]}, "persons": []}]
    assert not paired_prefix_equal(a, b, 20.0)
    with_prefix = [{"t": 19.0, "cells": {}, "persons": []}] + a
    assert not paired_prefix_equal(with_prefix, a, 20.0)


def _json_row(t):
    cells = {key: [] for key in ("density", "speed", "vx", "vz", "intent", "walkable", "connect", "exits", "signs", "sign_targets")}
    cells.update({"grid": {}, "exit_ids": [], "sign_ids": []})
    return json.dumps({"t": t, "cells": cells, "persons": []})


def test_load_rows_ignores_only_truncated_last_line(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(_json_row(0.0) + "\n" + _json_row(0.5) + "\n" + '{"t":')
    assert len(load_rows(path)) == 2
    path.write_text(_json_row(0.0) + "\n" + '{"t":\n' + _json_row(0.5) + "\n")
    with pytest.raises(ValueError, match="line 2"):
        load_rows(path)


def test_load_rows_rejects_non_monotonic_time(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(_json_row(0.5) + "\n" + _json_row(0.0) + "\n")
    with pytest.raises(ValueError, match="strictly increasing"):
        load_rows(path)


def _row(t, density, speed, intent, walkable=None):
    return {
        "t": t,
        "cells": {
            "density": density,
            "speed": speed,
            "intent": intent,
            "walkable": walkable or [1.0, 1.0],
            "vx": [0, 0], "vz": [0, 0],
            "exit_ids": ["exit_e1", "exit_s0"],
        },
        "persons": [],
    }


def test_persistence_errors_uses_time_horizon_and_masks_unwalkable():
    rows = [
        _row(0.0, [1, 999], [1, 999], [1, 0, 1, 0], [1, 0]),
        _row(0.5, [2, 0], [3, 0], [0, 1, 0, 1], [1, 0]),
        _row(1.0, [3, 0], [5, 0], [1, 0, 1, 0], [1, 0]),
    ]
    result = persistence_errors(rows, [0.5, 1.0])
    np.testing.assert_allclose(result[0.5]["intent_tv"], [1.0])
    np.testing.assert_allclose(result[0.5]["speed_mae"], [2.0])
    np.testing.assert_allclose(result[0.5]["density_mae"], [1.0])
    np.testing.assert_allclose(result[1.0]["intent_tv"], [0.0])
    np.testing.assert_allclose(result[1.0]["speed_mae"], [4.0])
    np.testing.assert_allclose(result[1.0]["density_mae"], [2.0])


def test_recorder_contract_and_flip_indices():
    layout_path = "/Volumes/MacSSD/Library/VibeCoding/WorldModel/Godot_LearningAgents/runs/collection_sight/layouts_v11/hot_block.json"
    layout = json.loads(open(layout_path).read())
    sign_ids = sorted(sign["id"] for sign in layout["signs"])
    exit_ids = sorted(exit["id"] for exit in layout["exits"])
    assert sign_ids.index(FLIP_SIGN_ID) == 6
    assert exit_ids.index(FLIP_FROM_EXIT) == 2
    assert exit_ids.index(FLIP_TO_EXIT) == 0
    assert FLIP_T == 20.0
    assert FLIP_ARM == "fork@static_nearest>fixed@n+n+n+n+n+n+0+n+n+n+n>10"


def test_load_rows_validates_cell_fields_and_person_width(tmp_path):
    row = _row(0.0, [1, 1], [1, 1], [1, 0, 1, 0])
    row["cells"].update({
        "grid": {}, "sign_ids": [], "vx": [0, 0], "vz": [0, 0],
        "connect": [], "exits": [], "signs": [], "sign_targets": [],
    })
    row["persons"] = [[0, 0, 0, 0, 0, "exit_s0", 2, 1]]
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps(row) + "\n")
    assert len(load_rows(path)) == 1
    speed = row["cells"].pop("speed")
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="missing cell fields"):
        load_rows(path)
    row["cells"]["speed"] = speed
    row["persons"] = [[0, 0, 0, 0, 0, "exit_s0"]]
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="person columns"):
        load_rows(path)


def _report_seed(**overrides):
    seed = {
        "seed": 0, "responders": 2, "latencies_s": [0.5, 1.0],
        "repro_identical": True, "prefix_equal": True,
        "intent_onset_s": 20.5, "motion_onset_s": 22.0,
        "series": [{"t": 20.5, "intent_tv": 0.1, "speed_mae": 0.0, "density_mae": 0.0}],
        "persistence": {0.5: {"intent_tv": 0.1, "speed_mae": 0.0, "density_mae": 0.0}},
    }
    seed.update(overrides)
    return seed


def test_mechanism_report_has_raw_values_provenance_and_gate():
    report = build_mechanism_report(
        [_report_seed()], source_files=["static/a.jsonl", "flip/a.jsonl"],
        sample_s=0.5, horizons=[0.5, 1.0, 2.0, 4.0, 6.0], flip_t=20.0,
    )
    assert report["mechanism_pass"]
    assert report["sample_s"] == 0.5
    assert report["horizons_s"] == [0.5, 1.0, 2.0, 4.0, 6.0]
    assert report["flip_t"] == 20.0
    assert report["source_files"] == ["static/a.jsonl", "flip/a.jsonl"]
    assert report["per_seed"][0]["latencies_s"] == [0.5, 1.0]
    assert report["responder_mean"] == 2.0


def test_mechanism_report_rejects_missing_response_prefix_or_repro():
    assert not build_mechanism_report([_report_seed(responders=0)], ["a"], 0.5, [0.5], 20.0)["mechanism_pass"]
    assert not build_mechanism_report([_report_seed(prefix_equal=False)], ["a"], 0.5, [0.5], 20.0)["mechanism_pass"]
    assert not build_mechanism_report([_report_seed(repro_identical=False)], ["a"], 0.5, [0.5], 20.0)["mechanism_pass"]
    assert not build_mechanism_report([_report_seed(intent_onset_s=22.0, motion_onset_s=20.5)], ["a"], 0.5, [0.5], 20.0)["mechanism_pass"]


def test_flip_timestamp_is_pre_action_not_response():
    rows = [
        {"t": 19.5, "persons": [[0,0,0,0,0,"exit_s0",2,1], [1,0,0,0,0,"exit_s0",2,1]]},
        {"t": 20.0, "persons": [[0,0,0,0,0,"exit_e1",2,2], [1,0,0,0,0,"exit_s0",2,1]]},
        {"t": 20.5, "persons": [[0,0,0,0,0,"exit_e1",2,2], [1,0,0,0,0,"exit_e1",2,2]]},
    ]
    assert destination_latencies(rows, 20.0, "exit_s0", "exit_e1") == [0.5]


def test_complete_malformed_last_line_is_not_a_partial_line(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(_json_row(0.0) + "\n" + '{"t":\n')
    with pytest.raises(ValueError, match="line 2"):
        load_rows(path)


def test_persistence_ignores_padded_exit_columns():
    a = _row(0.0, [1, 1], [1, 1], [1, 0, 1, 0])
    b = _row(0.5, [1, 1], [1, 1], [1, 999, 1, 999])
    a["cells"]["exit_ids"] = ["exit_e1", ""]
    b["cells"]["exit_ids"] = ["exit_e1", ""]
    assert persistence_errors([a, b], [0.5])[0.5]["intent_tv"] == 0.0


def test_persistence_includes_velocity_components():
    a = _row(0.0, [1, 1], [1, 1], [1, 0, 1, 0])
    b = _row(0.5, [1, 1], [1, 1], [1, 0, 1, 0])
    b["cells"]["vx"] = [2, 0]
    b["cells"]["vz"] = [-1, 0]
    result = persistence_errors([a, b], [0.5])[0.5]
    assert result["vx_mae"] == 1.0
    assert result["vz_mae"] == 0.5


def test_action_protocol_checks_prefix_and_only_flip_sign(tmp_path):
    static = np.zeros((1, 30, 11), dtype=int)
    flip = static.copy()
    flip[0, 10:, [2, 3, 6]] = 1
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(a, actions=static)
    np.savez(b, actions=flip)
    assert action_protocol_matches(a, b, flip_macro=10, sign_indices=(2, 3, 6))
    flip[0, 10:, 5] = 1
    np.savez(b, actions=flip)
    assert not action_protocol_matches(a, b, flip_macro=10, sign_index=6)
    flip = static.copy()
    flip[0, 0, 6] = 1
    np.savez(b, actions=flip)
    assert not action_protocol_matches(a, b, flip_macro=10, sign_index=6)


def test_action_protocol_ignores_padding_after_episode_end(tmp_path):
    static = np.zeros((1, 30, 11), dtype=int)
    flip = static.copy()
    flip[0, 10:, 6] = 1
    flip[0, 20:, 5] = 1
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(a, actions=static, length=[15])
    np.savez(b, actions=flip, length=[30])
    assert not action_protocol_matches(a, b, flip_macro=10, sign_indices=(6,))


def test_action_protocol_allows_only_declared_changes_in_longer_tail(tmp_path):
    static = np.zeros((1, 30, 11), dtype=int)
    flip = static.copy()
    flip[0, 10:, 6] = 1
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(a, actions=static, length=[15])
    np.savez(b, actions=flip, length=[30])
    assert action_protocol_matches(a, b, flip_macro=10, sign_indices=(6,))


def test_repro_rows_equal_rejects_undeclared_boundary_sign():
    a = [{"t": 20.0, "cells": {"sign_targets": [2, 2], "density": [1]}, "persons": [], "action_events": []}]
    b = [{"t": 20.0, "cells": {"sign_targets": [0, 1], "density": [1]}, "persons": [], "action_events": []}]
    assert not repro_rows_equal(a, b, 20.0, allowed_sign_indices=(0,))


def test_invalid_pair_is_rejected_before_statistics():
    assert_valid_pair(True, True, seed=0)
    with pytest.raises(ValueError, match="seed 0"):
        assert_valid_pair(False, True, seed=0)
    with pytest.raises(ValueError, match="seed 0"):
        assert_valid_pair(True, False, seed=0)


def test_persistence_errors_rejects_exit_order_changes():
    a = _row(0.0, [1, 1], [1, 1], [1, 0, 1, 0])
    b = _row(0.5, [1, 1], [1, 1], [1, 0, 1, 0])
    b["cells"]["exit_ids"] = ["exit_s0", "exit_e1"]
    with pytest.raises(ValueError, match="exit_ids"):
        persistence_errors([a, b], [0.5])
