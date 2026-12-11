import numpy as np

from station_rl.field_response_data import build_features, normalise_cells
from station_rl.conservative_field_data import exit_evac_delta
from station_rl.online_rollout import _perceptions, _cell_centers
from station_rl.sign_response import load_rows
from station_rl.spatial_temporal_data import grid_topology


def build_rollout_features(base, roots):
    del roots
    source_files = [str(value) for value in base["source_files"]]
    groups = np.unique(base["group"])
    output = np.zeros_like(base["X"])
    feature_names = None
    for source_index, path in enumerate(source_files):
        source_groups = [group for group in groups
                         if int(base["source"][np.flatnonzero(base["group"] == group)[0]]) == source_index]
        if not source_groups:
            continue
        rows = load_rows(path)
        times = np.asarray([row["t"] for row in rows], dtype=float)
        events = rows[0].get("action_events", [])
        last_action_times = {
            event["sign_id"]: float(event.get("effective_t", event["t"]))
            for event in events
        }
        for group in source_groups:
            indices = np.flatnonzero(base["group"] == group)
            current_t = float(base["current_t"][indices[0]])
            current_index = int(np.argmin(np.abs(times - current_t)))
            if abs(float(times[current_index]) - current_t) > 1e-3:
                raise ValueError(f"rollout feature current observation missing: {path}@{current_t}")
            row = rows[current_index]
            current = normalise_cells(row["cells"])
            horizon = float(base["horizon"][indices[0]])
            features, feature_names = build_features(
                row, current, horizon, _perceptions(row["cells"]), last_action_times)
            output[indices] = features
    if feature_names != list(base["feature_names"]):
        raise ValueError("rollout feature schema mismatch")
    return {"X": output}


def build_rollout_steps(base, roots, max_steps=2):
    del roots
    max_steps = int(max_steps)
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    source_files = [str(value) for value in base["source_files"]]
    unique_groups, counts = np.unique(base["group"], return_counts=True)
    order = np.argsort(base["group"], kind="stable")
    grouped_indices = dict(zip(
        (int(group) for group in unique_groups),
        np.split(order, np.cumsum(counts)[:-1]),
    ))
    result = {}
    for source_index, path in enumerate(source_files):
        source_groups = []
        for group, indices in grouped_indices.items():
            first = indices[0]
            requested = float(base["requested_horizon"][first])
            if int(base["source"][first]) == source_index and requested <= max_steps * 0.5 + 1e-6:
                source_groups.append(group)
        if not source_groups:
            continue
        rows = load_rows(path)
        times = np.asarray([row["t"] for row in rows], dtype=float)
        events = rows[0].get("action_events", [])
        last_action_times = {
            event["sign_id"]: float(event.get("effective_t", event["t"]))
            for event in events
        }
        for group in source_groups:
            indices = grouped_indices[group]
            current_t = float(base["current_t"][indices[0]])
            current_index = int(np.argmin(np.abs(times - current_t)))
            if abs(float(times[current_index]) - current_t) > 1e-3:
                raise ValueError(f"rollout current observation missing: {path}@{current_t}")
            requested = float(base["requested_horizon"][indices[0]])
            measured = float(base["horizon"][indices[0]])
            steps = max(1, min(max_steps, int(round(requested / 0.5))))
            if abs(measured - steps * 0.5) > 0.11:
                continue
            final_index = int(np.argmin(np.abs(times - (current_t + measured))))
            if final_index <= current_index or abs(float(times[final_index]) - (current_t + measured)) > 0.11:
                continue
            current_cells = rows[current_index]["cells"]
            intermediates = []
            for step in range(1, steps):
                target_t = current_t + step * 0.5
                target_index = int(np.argmin(np.abs(times - target_t)))
                if target_index <= current_index or abs(float(times[target_index]) - target_t) > 0.11:
                    break
                target_cells = rows[target_index]["cells"]
                intermediates.append({
                    "state": normalise_cells(target_cells),
                    "evac_target": exit_evac_delta(current_cells["exits"], target_cells["exits"]),
                    "t": float(times[target_index]),
                })
            if len(intermediates) != steps - 1:
                continue
            mid_cells = intermediates[0]["state"] if intermediates else normalise_cells(rows[final_index]["cells"])
            mid_evac = intermediates[0]["evac_target"] if intermediates else exit_evac_delta(
                current_cells["exits"], rows[final_index]["cells"]["exits"])
            result[group] = {
                "cells": current_cells, "current_t": current_t,
                "history_features": base["history_features"][indices].copy(),
                "last_action_times": last_action_times,
                "steps": steps, "intermediates": intermediates,
                "mid": mid_cells, "mid_evac_target": mid_evac,
                "events": events,
            }
    return result


def build_exit_offsets(base, roots):
    del roots
    source_files = [str(value) for value in base["source_files"]]
    unique_groups, counts = np.unique(base["group"], return_counts=True)
    order = np.argsort(base["group"], kind="stable")
    grouped_indices = dict(zip(
        (int(group) for group in unique_groups),
        np.split(order, np.cumsum(counts)[:-1]),
    ))
    output = np.zeros((len(base["group"]), 4, 2), dtype=np.float32)
    for source_index, path in enumerate(source_files):
        source_groups = [group for group, indices in grouped_indices.items()
                         if int(base["source"][indices[0]]) == source_index]
        if not source_groups:
            continue
        rows = load_rows(path)
        times = np.asarray([row["t"] for row in rows], dtype=float)
        for group in source_groups:
            indices = grouped_indices[group]
            current_t = float(base["current_t"][indices[0]])
            current_index = int(np.argmin(np.abs(times - current_t)))
            if abs(float(times[current_index]) - current_t) > 1e-3:
                raise ValueError(f"exit offset current observation missing: {path}@{current_t}")
            cells = rows[current_index]["cells"]
            exits = np.asarray(cells["exits"], dtype=np.float32)
            if exits.shape[0] != 4:
                raise ValueError("exit_conditioned schema expects four exits")
            offsets = (exits[None, :, :2] - _cell_centers(cells["grid"])[:, None, :]) / 100.0
            output[indices] = offsets.astype(np.float32)
    return output


def build_grid_topology(base, roots):
    del roots
    source_files = [str(value) for value in base["source_files"]]
    unique_groups, counts = np.unique(base["group"], return_counts=True)
    order = np.argsort(base["group"], kind="stable")
    grouped_indices = dict(zip(
        (int(group) for group in unique_groups),
        np.split(order, np.cumsum(counts)[:-1]),
    ))
    output = {
        "grid_neighbors": np.zeros((len(base["group"]), 4), dtype=np.int64),
        "grid_connect": np.zeros((len(base["group"]), 4), dtype=np.float32),
        "grid_cell": np.zeros(len(base["group"]), dtype=np.float32),
    }
    for source_index, path in enumerate(source_files):
        source_groups = [group for group, indices in grouped_indices.items()
                         if int(base["source"][indices[0]]) == source_index]
        if not source_groups:
            continue
        rows = load_rows(path)
        times = np.asarray([row["t"] for row in rows], dtype=float)
        for group in source_groups:
            indices = grouped_indices[group]
            current_t = float(base["current_t"][indices[0]])
            current_index = int(np.argmin(np.abs(times - current_t)))
            if abs(float(times[current_index]) - current_t) > 1e-3:
                raise ValueError(f"grid topology current observation missing: {path}@{current_t}")
            neighbors, connect, cell = grid_topology(rows[current_index]["cells"])
            output["grid_neighbors"][indices] = neighbors
            output["grid_connect"][indices] = connect
            output["grid_cell"][indices] = cell
    return output