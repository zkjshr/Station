"""虹桥疏散方案候选与ABM结果指标，不把模型评分当作仿真收益。"""
from __future__ import annotations

import numpy as np

from station_rl.hotspot_policies import BalancedPolicy, _load_geometry, _static_acts
from station_rl.policy_zoo import ConcentrationPolicy
from station_rl.wm_counterfactual import imagine


def candidate_actions(layout_path: str) -> list[dict]:
    exits, signs = _load_geometry(layout_path)
    n_agents = len(signs)
    n_actions = len(exits)
    nearest = _static_acts(exits, signs)
    balanced = BalancedPolicy(layout_path, n_agents, n_actions)._acts
    conc = ConcentrationPolicy(layout_path, n_agents, n_actions, m=4, seed=0)._acts
    south_pair = np.array([6, 6, 7, 6, 6, 7, 6, 7, 6], dtype=np.int64)
    north_pair = np.array([4, 4, 5, 4, 4, 5, 4, 5, 4], dtype=np.int64)
    avoid = nearest.copy()
    for i, sign in enumerate(signs):
        if int(avoid[i]) in (2, 8):
            avoid[i] = min((e for e in range(n_actions) if e not in (2, 8)),
                           key=lambda e: np.linalg.norm(
                               np.asarray(sign["pos"]) - np.asarray(exits[e]["pos"])))
    return [
        {"id": "nearest", "actions": nearest.tolist()},
        {"id": "balanced", "actions": balanced.tolist()},
        {"id": "south_central", "actions": [2] * n_agents},
        {"id": "north_central", "actions": [8] * n_agents},
        {"id": "south_pair", "actions": south_pair.tolist()},
        {"id": "north_pair", "actions": north_pair.tolist()},
        {"id": "avoid_central", "actions": avoid.tolist()},
        {"id": "conc@4", "actions": conc.tolist()},
    ]


def _wm_training_max_ped(wm) -> float:
    value = getattr(wm, "max_ped", None)
    if value is None:
        raise ValueError("checkpoint 缺少训练人数单位 max_ped")
    if hasattr(value, "detach"):
        value = value.detach().cpu().item()
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("checkpoint 训练人数单位 max_ped 必须为正")
    return value


def choose_wm_candidate(cells0, candidates, wm, horizon: int = 10,
                        max_ped: float = 500.0) -> dict:
    """用当前 cells 筛查候选，返回的 pred_people 始终是物理人数。

    Godot 的 queue/throughput 是在线 max_ped 份额；checkpoint 的 max_ped
    buffer 记录训练时的人数单位。两边可能不同，必须同时转换输入和输出，
    set_scale 只负责规模条件，不能代替单位转换。
    """
    training_max_ped = _wm_training_max_ped(wm)
    wm.set_scale(float(max_ped))
    cells = dict(cells0)
    if "exits" in cells0:
        exits = np.asarray(cells0["exits"], dtype=np.float32).copy()
        if exits.size:
            exits[..., [3, 5]] *= np.float32(max_ped / training_max_ped)
        cells["exits"] = exits
    scored = []
    for candidate in candidates:
        pred, _, _ = imagine(wm, cells, np.asarray(candidate["actions"], dtype=np.int64),
                             horizon=horizon, geo=bool(getattr(wm, "geo_feat", False)),
                             readout="throughput")
        scored.append({**candidate, "pred_people": float(pred * training_max_ped)})
    chosen = None
    for candidate in scored:
        if chosen is None or candidate["pred_people"] > chosen["pred_people"]:
            chosen = candidate
    return {**chosen, "all_candidates": scored}


def _time_at(cumulative, fraction: float, macro_seconds: float):
    indices = np.flatnonzero(cumulative >= fraction)
    if len(indices) == 0:
        return f">{int((len(cumulative) - 1) * macro_seconds)}s"
    return int(indices[0] * macro_seconds)


def episode_metrics(cells_raster, cells_exits, max_ped: float,
                    macro_seconds: float) -> dict:
    exits = np.asarray(cells_exits, dtype=np.float64)
    raster = np.asarray(cells_raster, dtype=np.float64)
    if raster.ndim != 4 or raster.shape[0] != exits.shape[0] or raster.shape[1] < 6:
        raise ValueError("cells_raster/cells_exits 时间或通道不匹配")
    valid_exits = np.any(exits[..., 2] > 0.0, axis=0)
    if not np.any(valid_exits):
        raise ValueError("没有有效出口")
    real = exits[:, valid_exits]
    cumulative = real[..., 4].sum(-1)
    nonzero = np.flatnonzero(cumulative > 0.0)
    last = int(nonzero[-1]) if len(nonzero) else 0
    final_ratio = float(cumulative[last])
    density = raster[:, 0] * 5.0
    walkable = raster[:, 4]
    valid = walkable >= 0.8
    crowded = (density > 2.0) & valid
    curve_end = last if np.any(nonzero) else len(cumulative) - 1
    return {
        "final_people": final_ratio * max_ped,
        "final_ratio": final_ratio,
        "time_to_50": _time_at(cumulative, 0.5, macro_seconds),
        "time_to_80": _time_at(cumulative, 0.8, macro_seconds),
        "time_to_90": _time_at(cumulative, 0.9, macro_seconds),
        "max_queue_people": float(real[..., 3].max() * max_ped),
        "max_density": float(density[valid].max()) if np.any(valid) else 0.0,
        "exposure_gt2_people_seconds": float(
            (density[crowded] * 25.0 * walkable[crowded]).sum() * macro_seconds),
        "remaining_people_estimate": float(
            (density[last] * 25.0 * walkable[last]).sum()),
        "exit_hhi": (float(((real[last, :, 4] / cumulative[last]) ** 2).sum())
                      if cumulative[last] > 0 else 0.0),
        "last_valid_index": last,
        "curve": {
            "time_s": (np.arange(curve_end + 1) * macro_seconds).tolist(),
            "evac_people": (cumulative[:curve_end + 1] * max_ped).tolist(),
        },
    }


def same_initial_state(npz_paths: list[str]) -> bool:
    if len(npz_paths) < 2:
        raise ValueError("初始状态配对至少需要两个NPZ")
    initial = None
    for path in npz_paths:
        with np.load(path, allow_pickle=True) as data:
            raster = np.asarray(data["cells_raster"])
        current = raster[0, 0] if raster.ndim >= 5 else raster[0]
        if initial is None:
            initial = current
        elif not np.array_equal(initial, current):
            return False
    return True

