import numpy as np
import torch

from station_rl.conservative_field_data import exit_state_features
from station_rl.field_response_data import build_features, normalise_cells
from station_rl.spatial_temporal_data import neighbor_state, grid_topology


def _cell_centers(grid):
    nx = int(grid["nx"])
    indices = np.arange(nx * int(grid["nz"]))
    return np.column_stack([
        float(grid["ox"]) + (indices % nx + 0.5) * float(grid["cell"]),
        float(grid["oz"]) + (indices // nx + 0.5) * float(grid["cell"]),
    ])


def field_sign_perception(cells, sign_id, sign_pos, candidate_exit):
    state = normalise_cells(cells)
    centers = _cell_centers(cells["grid"])
    dx, dz = float(sign_pos[0]) - centers[:, 0], float(sign_pos[1]) - centers[:, 1]
    distance = np.hypot(dx, dz)
    area = float(cells["grid"]["cell"]) ** 2 * np.asarray(cells["walkable"])
    count = state[:, -1] * area
    vx, vz = state[:, 5], state[:, 6]
    speed = state[:, 4]
    near = distance <= 10.0 + 1e-6
    approach = (distance > 10.0) & (distance <= 25.0)
    radial = np.divide(dx * vx + dz * vz, distance, out=np.zeros_like(distance), where=distance > 1e-9)
    intent = state[:, :4]
    exit_ids = list(cells["exit_ids"])
    candidate_index = exit_ids.index(candidate_exit) if candidate_exit in exit_ids else -1
    by_target = {exit_id: float((count[near] * intent[near, index]).sum()) for index, exit_id in enumerate(exit_ids)}

    def weighted(values, mask):
        return float((count[mask] * values[mask]).sum() / max(count[mask].sum(), 1e-8)) if mask.any() else 0.0

    eligible = count[near].sum()
    if candidate_index >= 0:
        eligible = float((count[near] * (1.0 - intent[near, candidate_index])).sum())
    etas = []
    for horizon in (5, 10, 15):
        with np.errstate(divide="ignore", invalid="ignore"):
            eta = (distance - 10.0) / radial
        mask = approach & (radial > 0.0) & (eta <= horizon)
        etas.append(int(round(count[mask].sum())))
    labels = ["E", "SE", "S", "SW", "W", "NW", "N", "NE"]
    angle = (np.degrees(np.arctan2(vz, vx)) + 22.5) // 45
    histogram = {label: float(count[(approach | near) & (angle % 8 == index) & (speed > 0.1)].sum())
                 for index, label in enumerate(labels)}
    eta_estimates = (distance - 10.0) / np.where(radial > 0.0, radial, np.nan)
    valid_eta = approach & np.isfinite(eta_estimates) & (eta_estimates >= 0.0)
    eta_values, eta_weights = eta_estimates[valid_eta], count[valid_eta]
    eta_mean = float(np.average(eta_values, weights=eta_weights)) if eta_weights.sum() else None
    if eta_weights.sum():
        order = np.argsort(eta_values)
        cumulative = np.cumsum(eta_weights[order])
        eta_median = float(eta_values[order][np.searchsorted(cumulative, cumulative[-1] / 2.0)])
        eta_min, eta_max = float(eta_values.min()), float(eta_values.max())
    else:
        eta_median = eta_min = eta_max = None
    return {
        "total": float(count[near].sum()), "eligible_count": eligible,
        "cooldown_blocked": 0, "guidance_blocked": 0, "noncompliant": 0,
        "same_target": float((count[near] * intent[near, candidate_index]).sum()) if candidate_index >= 0 else 0,
        "queued": 0, "toward_count": float(count[(approach | near) & (radial > 0.1)].sum()),
        "away_count": float(count[(approach | near) & (radial < -0.1)].sum()),
        "lateral_count": float(count[(approach | near) & (np.abs(radial) <= 0.1)].sum()),
        "stationary_count": float(count[(approach | near) & (speed <= 0.1)].sum()),
        "approaching_5": etas[0], "approaching_10": etas[1], "approaching_15": etas[2],
        "mean_speed": weighted(speed, approach | near), "mean_vx": weighted(vx, approach | near),
        "mean_vz": weighted(vz, approach | near),
        "mean_path_dir_x": weighted(vx, approach | near), "mean_path_dir_z": weighted(vz, approach | near),
        "by_target": by_target, "by_target_exit_count": by_target,
        "direction_histogram": histogram, "eta_mean_s": eta_mean, "eta_median_s": eta_median,
        "eta_min_s": eta_min, "eta_max_s": eta_max,
    }


def _perceptions(cells):
    perceptions = {}
    for index, sign_id in enumerate(cells["sign_ids"]):
        target = int(cells["sign_targets"][index])
        candidate = cells["exit_ids"][target] if 0 <= target < len(cells["exit_ids"]) else None
        perceptions[sign_id] = field_sign_perception(
            cells, sign_id, cells["signs"][index][:2], candidate)
    return perceptions


def prepare_action_state(initial, events=(), horizon=0.5):
    current_t = float(initial["current_t"])
    next_t = current_t + float(horizon)
    cells = {key: (value.copy() if isinstance(value, np.ndarray) else value)
             for key, value in initial["cells"].items()}
    cells["sign_targets"] = list(initial["cells"]["sign_targets"])
    last_action_times = dict(initial.get("last_action_times", {}))
    due = sorted(
        (event for event in events
         if current_t - 1e-6 <= float((event["effective_t"] if "effective_t" in event else event["t"])) <= next_t + 1e-6),
        key=lambda event: float((event["effective_t"] if "effective_t" in event else event["t"])))
    planned_action_times = {}
    for event in due:
        if event["sign_id"] in planned_action_times:
            raise ValueError("legacy rollout cannot encode multiple due events for one sign in one step")
        effective_t = float((event["effective_t"] if "effective_t" in event else event["t"]))
        sign_index = list(cells["sign_ids"]).index(event["sign_id"])
        cells["sign_targets"][sign_index] = list(cells["exit_ids"]).index(event["new_target"])
        last_action_times[event["sign_id"]] = effective_t
        planned_action_times[event["sign_id"]] = effective_t
    return cells, last_action_times, next_t, planned_action_times


def rollout_step(model, initial, mean, std, events=(), horizon=0.5, device="cpu", return_output=False):
    device = torch.device(device)
    action_cells, last_action_times, next_t, planned_action_times = prepare_action_state(
        initial, events, horizon)
    perceptions = _perceptions(action_cells)
    x, _ = build_features(
        {"t": initial["current_t"], "cells": action_cells, "persons": []},
        normalise_cells(action_cells), horizon, perceptions, last_action_times,
        planned_action_times=planned_action_times)
    cells = initial["cells"]
    current = normalise_cells(cells)
    history_input = initial["history_features"]
    if isinstance(history_input, torch.Tensor):
        history_input = history_input.detach().cpu().numpy()
    with torch.set_grad_enabled(model.training and return_output):
        exit_offsets = None
        if getattr(model, "requires_exit_offsets", False):
            exits = np.asarray(cells["exits"], dtype=np.float32)
            exit_offsets = ((exits[None, :, :2] - _cell_centers(cells["grid"])[:, None, :]) / 100.0).astype(np.float32)
        grid_neighbors = grid_connect = grid_cell = None
        if getattr(model, "requires_grid_topology", False):
            grid_neighbors, grid_connect, grid_cell = grid_topology(cells)
        output = model(
            torch.from_numpy((x - mean) / std).float().to(device),
            torch.from_numpy(current).float().to(device),
            torch.from_numpy(neighbor_state(cells)).float().to(device),
            torch.from_numpy(history_input).float().to(device),
            torch.from_numpy(np.tile(exit_state_features(cells["exits"]), (current.shape[0], 1))).float().to(device),
            torch.from_numpy(float(cells["grid"]["cell"]) ** 2 * np.asarray(cells["walkable"], dtype=np.float32)).float().to(device),
            torch.zeros(current.shape[0], dtype=torch.long, device=device),
            exit_offsets=(torch.from_numpy(exit_offsets).float().to(device) if exit_offsets is not None else None),
            grid_neighbors=(torch.from_numpy(grid_neighbors).long().to(device) if grid_neighbors is not None else None),
            grid_connect=(torch.from_numpy(grid_connect).float().to(device) if grid_connect is not None else None),
            grid_cell=(torch.from_numpy(grid_cell).float().to(device) if grid_cell is not None else None),
            dt=torch.full((current.shape[0],), float(horizon), dtype=torch.float32, device=device))
    next_cells = {key: (value.copy() if isinstance(value, np.ndarray) else value)
                  for key, value in action_cells.items()}
    next_cells["speed"] = output["speed"].detach().cpu().numpy()
    next_cells["vx"] = output["vx"].detach().cpu().numpy()
    next_cells["vz"] = output["vz"].detach().cpu().numpy()
    next_cells["density"] = output["density"].detach().cpu().numpy()
    next_cells["intent"] = torch.softmax(output["destination_logits"], dim=1).detach().cpu().numpy().reshape(-1)
    predicted_evac = output["predicted_evac"].detach().cpu().numpy()[0]
    next_cells["exits"] = np.asarray(cells["exits"], dtype=np.float32).copy()
    next_cells["exits"][:, 4] += predicted_evac
    next_cells["exits"][:, 5] = predicted_evac / horizon
    next_cells["time_norm"] = next_t / 120.0
    next_cells["evacuated_ratio"] = float(next_cells["exits"][:, 4].sum() / 500.0)
    history = history_input.copy()
    history[0] = history[1]
    history[:, 1, :8] = current
    history[:, 1, 8] = horizon
    history[:, 1, 9] = 1.0
    result = {
        "cells": next_cells, "current_t": next_t, "history_features": history,
        "last_action_times": last_action_times, "alive": float(output["alive"].detach().cpu().numpy()[0]),
    }
    return (result, output) if return_output else result


def rollout(model, initial, mean, std, steps, events=(), horizon=0.5, device="cpu"):
    states = []
    current = initial
    for _ in range(steps):
        current = rollout_step(model, current, mean, std, events, horizon, device)
        states.append(current)
    return states
