import json

import numpy as np

from station_rl import wm_compliance_eval as we


def test_eval_writes_horizon_source_and_per_episode_sweep(monkeypatch, tmp_path):
    source = tmp_path / "data_eval_only.npz"
    np.savez(source,
             length=np.array([9]),
             layout_file_per_episode=np.array(["layout_v2.json"]),
             arm_per_episode=np.array(["conc@2"]),
             replica_group_per_episode=np.array(["0|0|0"]),
             replica_idx_per_episode=np.array([0]))
    out = tmp_path / "eval.json"

    class WM:
        def eval(self):
            return self

    monkeypatch.setattr(we, "load_cell_wm", lambda path: WM())
    monkeypatch.setattr(we, "load_cells_data", lambda path, k: {
        "sel": [0], "T_use": 9, "meta": {"config": {"max_pedestrians": 1000}},
    })
    monkeypatch.setattr(we, "_CellsView", lambda data: object())
    monkeypatch.setattr(we, "truth_evac", lambda view, r, T, max_ped: 15.0)

    def fake_pred(wm, view, data, r, T, max_ped, comp_override=None):
        return {None: 12.0, 0.4: 8.0, 0.6: 10.0, 0.8: 12.0, 1.0: 20.0}[comp_override]

    monkeypatch.setattr(we, "evac_pred", fake_pred)
    monkeypatch.setattr("sys.argv", [
        "wm_compliance_eval", "--wm", "fake.pt", "--npz", f"c0.8={source}",
        "--max-steps", "9", "--sweep", "--out", str(out),
    ])

    we.main()

    result = json.loads(out.read_text())
    entry = result["cells"]["c0.8"]
    assert entry["horizon_macro_steps"] == 9
    assert entry["horizon_sim_s"] == 54
    assert entry["source_npz"] == str(source)
    assert entry["per_episode"] == [{
        "layout": "layout_v2.json", "arm": "conc@2", "e": 0, "replica": 0,
        "pred": 12.0, "truth": 15.0,
        "sweep": {"0.4": 8.0, "0.6": 10.0, "0.8": 12.0, "1.0": 20.0},
    }]
    assert entry["wm_gap_ideal_vs_060"] == 0.5
    assert entry["wm_gap_paired_mean"] == 0.5
