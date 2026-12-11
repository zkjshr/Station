from pathlib import Path

import numpy as np
import pytest

from station_rl.policy_zoo import make_policy, policy_act
from station_rl.wm_dynamic_policy import WMDynamicPolicy, sign_content_candidates


LAYOUT = str(Path(__file__).resolve().parents[2] /
             "runs/collection_v2/mesh_layout.json")
META = {"exit_queue_lo": 2, "max_pedestrians": 500}


def test_policy_act_keeps_legacy_call_and_requires_cells_only_for_dynamic():
    class Legacy:
        def act(self, obs):
            return "legacy"

    assert policy_act(Legacy(), np.zeros(3), cells={"ignored": True}) == "legacy"

    class Dynamic:
        needs_cells = True

        def act(self, obs, cells):
            assert cells["valid"]
            return "dynamic"

    assert policy_act(Dynamic(), np.zeros(3), cells={"valid": True}) == "dynamic"
    with pytest.raises(ValueError, match="cells"):
        policy_act(Dynamic(), np.zeros(3))


def test_sign_content_candidates_cover_thirteen_signs_and_four_exits():
    obs = np.zeros(341, np.float32)
    candidates = sign_content_candidates(LAYOUT, obs, META)
    assert len(candidates) >= 5
    assert {c["id"] for c in candidates} >= {"nearest", "balanced", "conc@4"}
    for candidate in candidates:
        assert len(candidate["actions"]) == 13
        assert all(0 <= action < 4 for action in candidate["actions"])


def test_make_policy_uses_meta_max_ped_for_dynamic(monkeypatch):
    class WM:
        max_ped = 1.0

    monkeypatch.setattr("station_rl.cell_world_model.load_cell_wm", lambda _: WM())
    checkpoint = Path(__file__).resolve().parents[2] / "runs/collection_v2/models_zs4aug_scalegate_s42/checkpoint_it20000.pt"
    policy = make_policy(f"wm_dynamic@{checkpoint}", obs_size=341, n_agents=13,
                         n_actions=4, meta={"max_pedestrians": 750},
                         layout_path=LAYOUT)
    assert policy.max_ped == 750.0


def test_dynamic_policy_replans_every_four_macro_steps(monkeypatch):
    chosen = {}

    class WM:
        def __init__(self):
            self.scale = None
            self.max_ped = 1.0

        def set_scale(self, value):
            self.scale = value

    def fake_imagine(wm, cells, actions, horizon, geo=False, readout="throughput"):
        chosen["calls"] = chosen.get("calls", 0) + 1
        assert cells["observable"] is True
        assert horizon == 10
        assert readout == "throughput"
        candidate_map = {tuple(c["actions"]): c["id"] for c in candidates}
        scores = {"nearest": 1.0, "balanced": 2.0, "conc@4": 3.0}
        return scores.get(candidate_map[tuple(actions)], 0.0), None, None

    monkeypatch.setattr("station_rl.hongqiao_design.imagine", fake_imagine)
    wm = WM()
    policy = WMDynamicPolicy(LAYOUT, n_agents=13, n_actions=4, meta=META,
                             wm=wm, replan=4, max_ped=500, horizon=10)
    obs = np.zeros(341, np.float32)
    cells = {"observable": True}
    candidates = sign_content_candidates(LAYOUT, obs, META)
    expected = next(c["actions"] for c in candidates if c["id"] == "conc@4")
    for macro in range(5):
        actions, _, _ = policy.act(obs, cells=cells)
        assert actions.tolist() == expected
    assert chosen["calls"] == 2 * len(candidates)
    assert len(policy.choice_history) == 2
    assert policy.choice_history[-1]["id"] == "conc@4"
    assert wm.scale == 500
    with pytest.raises(ValueError, match="cells"):
        policy.act(obs)
