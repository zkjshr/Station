from pathlib import Path

import numpy as np
import pytest

from station_rl.hongqiao_design import (candidate_actions, choose_wm_candidate,
                                        episode_metrics, same_initial_state)
from station_rl.layout_encoder import load_layout


def _synthetic_cells():
    exits = np.zeros((5, 3, 6), np.float32)
    exits[:, 0, 2] = 2.0
    exits[:, 1, 2] = 1.0
    exits[1, 0, 3:] = [0.1, 0.25, 0.05]
    exits[1, 1, 3:] = [0.05, 0.05, 0.1]
    exits[2, 0, 3:] = [0.2, 0.5, 0.1]
    exits[2, 1, 3:] = [0.1, 0.1, 0.2]
    exits[3, 0, 3:] = [0.3, 0.6, 0.2]
    exits[3, 1, 3:] = [0.2, 0.2, 0.2]
    raster = np.zeros((5, 6, 1, 2), np.float32)
    raster[:, 4] = [1.0, 0.5]
    raster[:, 5] = 1.0
    raster[1, 0, 0, 0] = 2.5 / 5.0
    raster[2, 0, 0, 0] = 3.0 / 5.0
    raster[1, 0, 0, 1] = 4.0 / 5.0
    return raster, exits


def test_episode_metrics_uses_last_nonzero_frame_and_physical_units():
    raster, exits = _synthetic_cells()
    out = episode_metrics(raster, exits, max_ped=100, macro_seconds=5)
    assert out["time_to_50"] == 10
    assert out["time_to_80"] == 15
    assert out["time_to_90"] == ">20s"
    assert out["final_people"] == pytest.approx(80.0)
    assert out["final_ratio"] == pytest.approx(0.8)
    assert out["max_queue_people"] == pytest.approx(30.0)
    assert out["max_density"] == pytest.approx(3.0)
    assert out["exposure_gt2_people_seconds"] == pytest.approx(687.5)
    assert out["exit_hhi"] == pytest.approx(0.625)
    assert out["last_valid_index"] == 3
    assert out["curve"]["time_s"] == [0, 5, 10, 15]
    np.testing.assert_allclose(out["curve"]["evac_people"], [0.0, 30.0, 60.0, 80.0])


def test_episode_metrics_handles_no_evacuation_without_inventing_terminal_state():
    raster, exits = _synthetic_cells()
    exits[:] = 0.0
    exits[:, 0, 2] = 2.0
    exits[:, 1, 2] = 1.0
    out = episode_metrics(raster, exits, max_ped=100, macro_seconds=5)
    assert out["final_people"] == 0
    assert out["final_ratio"] == 0
    assert out["exit_hhi"] == 0
    assert out["time_to_50"] == ">20s"


def test_candidates_are_valid_for_hongqiao():
    root = Path(__file__).resolve().parents[2]
    candidates = candidate_actions(str(root / "stages/rhino/hongqiao_layout.json"))
    assert len(candidates) >= 6
    assert len({c["id"] for c in candidates}) == len(candidates)
    assert len({tuple(c["actions"]) for c in candidates}) == len(candidates)
    for candidate in candidates:
        assert len(candidate["actions"]) == 9
        assert all(0 <= action < 9 for action in candidate["actions"])


def test_choose_wm_candidate_sets_scale_and_preserves_tie_order(monkeypatch):
    candidates = [{"id": "a", "actions": [0] * 9},
                  {"id": "b", "actions": [1] * 9},
                  {"id": "c", "actions": [2] * 9}]

    class WM:
        def __init__(self):
            self.scale = None
            self.max_ped = 1.0

        def set_scale(self, value):
            self.scale = value

    scores = {"a": 1.0, "b": 2.0, "c": 2.0}
    wm = WM()
    cells0 = {"exits": [[0.0, 0.0, 1.0, 0.2, 0.4, 0.1]]}

    def fake_imagine(wm, cells, actions, horizon, geo=False, readout="reward"):
        assert cells["exits"][0][3] == pytest.approx(100.0)
        assert cells["exits"][0][5] == pytest.approx(50.0)
        assert cells["exits"][0][4] == pytest.approx(0.4)
        assert horizon == 10
        assert readout == "throughput"
        key = "abc"[actions[0]]
        return scores[key], None, None

    monkeypatch.setattr("station_rl.hongqiao_design.imagine", fake_imagine)
    chosen = choose_wm_candidate(cells0, candidates, wm, horizon=10,
                                 max_ped=500)
    assert chosen["id"] == "b"
    assert chosen["pred_people"] == 2.0
    assert wm.scale == 500
    assert cells0["exits"][0][3] == 0.2


def test_choose_wm_candidate_requires_checkpoint_training_unit():
    class WM:
        def set_scale(self, value):
            pass

    with pytest.raises(ValueError, match="训练人数单位"):
        choose_wm_candidate({"exits": []}, [{"id": "a", "actions": [0]}],
                            WM(), max_ped=500)


def test_same_initial_state_checks_exact_raster(tmp_path):
    paths = []
    for i in range(2):
        path = tmp_path / f"{i}.npz"
        np.savez(path, cells_raster=np.zeros((1, 6, 1, 1), np.float32))
        paths.append(str(path))
    assert same_initial_state(paths)
    np.savez(paths[1], cells_raster=np.ones((1, 6, 1, 1), np.float32))
    assert not same_initial_state(paths)
    with pytest.raises(ValueError):
        same_initial_state([paths[0]])


def test_same_initial_state_ignores_later_frames_in_episode_npz(tmp_path):
    first = np.zeros((1, 2, 6, 1, 1), np.float32)
    second = first.copy()
    second[0, 1, 0, 0, 0] = 1.0
    paths = [tmp_path / "first.npz", tmp_path / "second.npz"]
    np.savez(paths[0], cells_raster=first)
    np.savez(paths[1], cells_raster=second)
    assert same_initial_state([str(p) for p in paths])
    second[0, 0, 0, 0, 0] = 1.0
    np.savez(paths[1], cells_raster=second)
    assert not same_initial_state([str(p) for p in paths])
