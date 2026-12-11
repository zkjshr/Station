from pathlib import PurePosixPath

import numpy as np

from station_rl.regional_field_data import regional_state, assigned_destination_state


def _new_row():
    return {
        "count_error": 0.0, "density_error": 0.0, "velocity_error": 0.0,
        "destination_error": 0.0, "cells": 0, "velocity_values": 0,
        "destination_values": 0, "predicted_only_cells": 0,
        "predicted_only_absolute": 0.0, "alive_error": [], "groups": set(), "episodes": set(),
    }


def _add(row, current, future, predicted, area, cell_mask, group, source, future_unassigned=None):
    if not cell_mask.any():
        return
    current = regional_state(current, area)
    future = regional_state(future, area, unassigned=future_unassigned)
    predicted = regional_state(predicted, area)
    for key in ["count", "density"]:
        row[f"{key}_error"] += float(np.abs(predicted[key][cell_mask] - future[key][cell_mask]).sum())
    for key in ["speed", "vx", "vz"]:
        occupied = ((np.abs(current["count"]) + np.abs(future["count"])) > 1e-6) & cell_mask
        row["velocity_error"] += float(np.abs(predicted[key][occupied] - future[key][occupied]).sum())
        row["velocity_values"] += int(occupied.sum())
    row["destination_error"] += float(np.abs(
        predicted["destination_count"][cell_mask] - future["destination_count"][cell_mask]).sum())
    row["cells"] += int(cell_mask.sum())
    row["destination_values"] += int(cell_mask.sum()) * future["destination_count"].shape[1]
    only = cell_mask & (predicted["count"] > 1e-6) & (future["count"] <= 1e-6)
    row["predicted_only_cells"] += int(only.sum())
    row["predicted_only_absolute"] += float(np.abs(predicted["count"][only] - future["count"][only]).sum())
    row["alive_error"].append(abs(float(predicted["count"].sum() - future["count"].sum())))
    row["groups"].add(group)
    row["episodes"].add(source)


def _finish(row):
    cells = row["cells"]
    velocity_denominator = row["velocity_values"]
    destination_denominator = row["destination_values"]
    groups = len(row["groups"])
    episodes = len(row["episodes"])
    return {
        "count_mae": row["count_error"] / cells if cells else None,
        "density_mae": row["density_error"] / cells if cells else None,
        "velocity_mae": row["velocity_error"] / velocity_denominator if velocity_denominator else None,
        "destination_count_mae": row["destination_error"] / destination_denominator if destination_denominator else None,
        "alive_mae": float(np.mean(row["alive_error"])) if row["alive_error"] else None,
        "predicted_only_cells": row["predicted_only_cells"],
        "predicted_only_count_absolute": row["predicted_only_absolute"],
        "groups": groups, "episodes": episodes, "cells": cells,
        "velocity_values": velocity_denominator,
        "support_ok": bool(groups >= 20 and episodes >= 3),
    }


def evaluate_regional_predictions(data, predict, group_mask=None):
    groups = len(data["group_current_t"])
    selected = np.ones(groups, dtype=bool) if group_mask is None else np.asarray(group_mask, dtype=bool)
    if selected.shape != (groups,):
        raise ValueError("group mask has wrong shape")
    rows = {}
    for group in np.flatnonzero(selected):
        group = int(group)
        current = data[f"group_current_{group}"]
        future = data[f"group_future_{group}"]
        predicted = predict(group)
        if predicted.shape != future.shape:
            raise ValueError("prediction and future state shapes differ")
        area = data[f"group_area_{group}"]
        source = int(data["group_source"][group])
        event_count = int(data.get("group_event_count", np.ones(groups))[group])
        event_index = int(data["group_event_index"][group])
        phase = "static" if event_count == 0 else "pre" if event_index < 0 else "post"
        horizon = float(data["group_requested_horizon"][group])
        horizon_name = f"h={horizon:g}"
        phases = ["overall", phase, horizon_name, f"{phase}|{horizon_name}"]
        if data["group_action_mask"][group].any():
            phases.extend(["action-current", f"action-current|{horizon_name}"])
        grid_x = int(data["group_grid_nx"][group])
        cell = float(data["group_grid_cell"][group])
        indices = np.arange(len(area))
        centers = np.column_stack([
            float(data["group_grid_ox"][group]) + (indices % grid_x + 0.5) * cell,
            float(data["group_grid_oz"][group]) + (indices // grid_x + 0.5) * cell,
        ])
        sign_positions = np.asarray(data[f"group_signs_{group}"][:, :2])
        exit_positions = np.asarray(data[f"group_exits_{group}"][:, :2])
        sign_distance = np.linalg.norm(centers[:, None, :] - sign_positions[None, :, :], axis=2).min(axis=1)
        exit_distance = np.linalg.norm(centers[:, None, :] - exit_positions[None, :, :], axis=2).min(axis=1)
        cell_layers = [(phase, np.ones(len(area), dtype=bool)) for phase in phases]
        cell_layers.extend([
            ("near_sign", sign_distance <= 10.0), ("far_sign", sign_distance > 10.0),
            ("near_exit", exit_distance <= 10.0), ("far_exit", exit_distance > 10.0),
        ])
        for name, cell_mask in cell_layers:
            row = rows.setdefault(name, _new_row())
            _add(row, current, future, predicted, area, cell_mask, group, source,
                 data.get(f"group_future_unassigned_{group}"))
    return {name: _finish(row) for name, row in rows.items()}


def fit_group_mean(data):
    values = {}
    for group in range(len(data["group_current_t"])):
        if int(data["group_split"][group]) != 0:
            continue
        key = (int(data["group_family"][group]),
               round(float(data["group_requested_horizon"][group]), 6),
               int(data["group_layout_id"][group]))
        values.setdefault(key, []).append(assigned_destination_state(
            data[f"group_future_{group}"], data.get(f"group_future_unassigned_{group}")))
    result = {}
    for key, arrays in values.items():
        shapes = {array.shape for array in arrays}
        if len(shapes) != 1:
            raise ValueError("group mean requires one grid/exit shape per family/horizon/layout")
        result[key] = np.mean(np.stack(arrays), axis=0)
    return result


def group_mean_predictions(data, means):
    def predict(group):
        key = (int(data["group_family"][group]),
               round(float(data["group_requested_horizon"][group]), 6),
               int(data["group_layout_id"][group]))
        if key not in means:
            raise ValueError(f"no train group mean for {key}")
        return means[key]
    return predict


def static_pair_indices(data):
    def episode_path(group):
        if "source_files" not in data:
            return ""
        source = int(data["group_source"][group])
        path = PurePosixPath(str(data["source_files"][source]).replace("\\", "/"))
        arms = {"static", "static_c0", "intervention", "single_c0", "multi_c0", "first_only"}
        return str(PurePosixPath(*("<arm>" if part in arms else part for part in path.parts)))

    def key(group):
        return (episode_path(group), int(data["group_seed"][group]), int(data["group_family"][group]),
                round(float(data["group_current_t"][group]), 6),
                round(float(data["group_requested_horizon"][group]), 6),
                int(data["group_layout_id"][group]),
                int(data["group_spawn_id"][group]) if "group_spawn_id" in data else 0,
                int(data["group_replica"][group]))

    static = {}
    result = {}
    for group in range(len(data["group_current_t"])):
        arm = str(data["arm_names"][int(data["group_arm"][group])])
        if arm.startswith("static"):
            if key(group) in static:
                raise ValueError(f"multiple static groups for {key(group)}")
            static[key(group)] = group
    for group in range(len(data["group_current_t"])):
        arm = str(data["arm_names"][int(data["group_arm"][group])])
        if arm == "intervention" and key(group) in static:
            result[group] = static[key(group)]
    return result


def static_future_predictions(data):
    return {group: assigned_destination_state(
        data[f"group_future_{static_group}"], data.get(f"group_future_unassigned_{static_group}"))
        for group, static_group in static_pair_indices(data).items()}


def static_pair_audit(data):
    pairs = static_pair_indices(data)
    current_equal = 0
    post_diverged = 0
    action_current_equal = 0
    action_current_different = 0
    for intervention, static in pairs.items():
        equal = np.array_equal(data[f"group_current_{intervention}"], data[f"group_current_{static}"])
        current_equal += int(equal)
        if int(data["group_event_index"][intervention]) >= 0 and not equal:
            post_diverged += 1
        if data["group_action_mask"][intervention].any():
            action_current_equal += int(equal)
            action_current_different += int(not equal)
    return {
        "pairs": len(pairs), "current_equal": current_equal,
        "current_different": len(pairs) - current_equal,
        "post_diverged": post_diverged,
        "action_current_equal": action_current_equal,
        "action_current_different": action_current_different,
        "same_state_counterfactual_gate": bool(pairs) and current_equal == len(pairs),
        "interpretation": "paired-arm future oracle; post-action current states may diverge and are not same-G_t counterfactual evidence",
    }
