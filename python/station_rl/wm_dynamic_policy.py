"""基于当前可观测cells的动态标识显示内容选择。"""
from __future__ import annotations

import numpy as np

from station_rl.hongqiao_design import choose_wm_candidate
from station_rl.hotspot_policies import (BalancedPolicy, OracleDetourPolicy,
                                         _load_geometry, _static_acts)
from station_rl.policy_zoo import ConcentrationPolicy, make_policy


def sign_content_candidates(layout_path, obs, meta):
    exits, signs = _load_geometry(layout_path)
    n_agents, n_actions = len(signs), len(exits)
    candidates = [
        {"id": "nearest", "actions": _static_acts(exits, signs).tolist()},
        {"id": "balanced", "actions": BalancedPolicy(
            layout_path, n_agents, n_actions)._acts.tolist()},
    ]
    for m in (2, 4, 8):
        candidates.append({"id": f"conc@{m}", "actions": ConcentrationPolicy(
            layout_path, n_agents, n_actions, m=m, seed=0)._acts.tolist()})
    rule = make_policy("rule", obs_size=len(obs), n_agents=n_agents,
                       n_actions=n_actions, meta=meta, layout_path=layout_path)
    candidates.append({"id": "shortest_queue", "actions": rule.act(obs)[0].tolist()})
    if "hotspot_center" in meta:
        detour = OracleDetourPolicy(layout_path, n_agents, n_actions)
        detour.set_hotspot(meta["hotspot_center"])
        candidates.append({"id": "detour", "actions": detour._acts.tolist()})
    for name, exit_id in (("all_north", "exit_n3"), ("all_south", "exit_s0")):
        target = next(i for i, exit_ in enumerate(exits) if exit_["id"] == exit_id)
        candidates.append({"id": name, "actions": [target] * n_agents})
    return candidates


class WMDynamicPolicy:
    needs_cells = True

    def __init__(self, layout_path, n_agents, n_actions, meta, wm,
                 replan=4, max_ped=500.0, horizon=10):
        if replan <= 0 or horizon <= 0 or max_ped <= 0:
            raise ValueError("replan/horizon/max_ped 必须为正")
        self.layout_path = layout_path
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.meta = dict(meta)
        self.wm = wm
        self.replan = int(replan)
        self.max_ped = float(max_ped)
        self.horizon = int(horizon)
        self._acts = _static_acts(*_load_geometry(layout_path))
        self._t = 0
        self.choice_history = []

    def set_hotspot(self, center):
        self.meta["hotspot_center"] = center

    def act(self, obs, cells=None):
        if cells is None:
            raise ValueError("WMDynamicPolicy 需要当前cells")
        if self._t % self.replan == 0:
            chosen = choose_wm_candidate(
                cells, sign_content_candidates(self.layout_path, obs, self.meta),
                self.wm, horizon=self.horizon, max_ped=self.max_ped)
            self._acts = np.asarray(chosen["actions"], dtype=np.int64)
            self.choice_history.append({
                "macro_step": self._t, "id": chosen["id"],
                "pred_people": chosen["pred_people"],
                "all_candidates": chosen["all_candidates"],
            })
        self._t += 1
        return self._acts.copy(), np.zeros(self.n_agents, np.float32), 0.0
