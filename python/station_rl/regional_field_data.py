import json
from pathlib import Path
import re

import numpy as np


REGIONAL_SCHEMA = "regional_field_v1"


def regional_state(state, area, n_exits=None, unassigned=None):
    state = np.asarray(state)
    area = np.asarray(area)
    if state.ndim != 2 or area.ndim != 1:
        raise ValueError("state must be [cells,exits+4] and area [cells]")
    n_exits = int(n_exits if n_exits is not None else state.shape[1] - 4)
    if n_exits < 0 or state.shape[1] != n_exits + 4 or len(state) != len(area):
        raise ValueError("state, exit count and area are inconsistent")
    if not np.all(np.isfinite(state)) or not np.all(np.isfinite(area)) or np.any(area <= 0.0):
        raise ValueError("regional state and area must be finite with positive area")
    count = state[:, -1] * area
    destination_count = state[:, :n_exits] * count[:, None]
    if unassigned is not None:
        unassigned = np.asarray(unassigned)
        if (unassigned.shape != (len(state),) or not np.all(np.isfinite(unassigned))
                or np.any(unassigned < 0.0) or np.any(unassigned > 1.0)):
            raise ValueError("unassigned must be a finite fraction per cell")
        destination_count = destination_count * (1.0 - unassigned[:, None])
    return {
        "count": count,
        "density": state[:, -1],
        "speed": state[:, n_exits],
        "vx": state[:, n_exits + 1],
        "vz": state[:, n_exits + 2],
        "destination_count": destination_count,
    }


def assigned_destination_state(state, unassigned=None):
    if unassigned is None:
        return state
    result = np.asarray(state).copy()
    exits = result.shape[1] - 4
    result[:, :exits] *= (1.0 - np.asarray(unassigned)[:, None])
    return result


def due_action_plan(events, current_t, horizon, exit_ids, sign_ids):
    current_t = float(current_t)
    horizon = float(horizon)
    if not np.isfinite(current_t) or not np.isfinite(horizon) or horizon <= 0.0:
        raise ValueError("current time and horizon must be finite, with positive horizon")
    plan = []
    for order, event in enumerate(events):
        effective_t = float(event["effective_t"] if "effective_t" in event else event["t"])
        if current_t - 1e-6 <= effective_t <= current_t + horizon + 1e-6:
            plan.append({
                "sign_index": list(sign_ids).index(event["sign_id"]),
                "old_target_index": list(exit_ids).index(event["old_target"]),
                "new_target_index": list(exit_ids).index(event["new_target"]),
                "effective_t": effective_t, "relative_t": effective_t - current_t,
                "event_order": order,
            })
    return sorted(plan, key=lambda row: (row["effective_t"], row["event_order"]))


def _first_row(path):
    with Path(path).open() as handle:
        return json.loads(handle.readline())


def _source_layout(source, layout_sources):
    source_path = Path(source)
    matches = [(len(str(root)), root, value) for root, value in layout_sources.items()
               if source_path.is_relative_to(Path(root))]
    if not matches:
        raise ValueError(f"source has no audited layout: {source}")
    return max(matches)[2]


def _replica(path):
    match = re.search(r"_rep(\d+)", Path(path).name)
    return int(match.group(1)) if match else 0


def _field_group_map(field):
    result = {}
    for group in sorted(set(int(value) for value in field["group"])):
        index = int(np.flatnonzero(field["group"] == group)[0])
        source = str(field["source_files"][int(field["source"][index])])
        key = (source, round(float(field["current_t"][index]), 6),
               round(float(field["requested_horizon"][index]), 6))
        if key in result:
            raise ValueError(f"duplicate field group key: {key}")
        result[key] = group
    return result


def build_regional_cache(person_cache, field_cache, audit_path, out):
    person_cache, field_cache, out = Path(person_cache), Path(field_cache), Path(out)
    audit = json.loads(Path(audit_path).read_text())
    layout_sources = audit["layout_sources"]
    with np.load(person_cache, allow_pickle=False) as raw:
        person = {key: raw[key] for key in raw.files}
    with np.load(field_cache, allow_pickle=False) as raw:
        field = {key: raw[key] for key in raw.files}
    field_map = _field_group_map(field)
    groups = sorted(set(int(value) for value in person["group"]))
    source_rows = [_first_row(path) for path in person["source_files"]]
    source_exit_ids = [list(row["cells"]["exit_ids"]) for row in source_rows]
    source_sign_ids = [list(row["cells"]["sign_ids"]) for row in source_rows]
    source_signs = [np.asarray(row["cells"]["signs"], dtype=np.float32)[:, :4] for row in source_rows]
    layouts = [_source_layout(str(path), layout_sources) for path in person["source_files"]]
    physical_ids = sorted({value["physical_geometry_sha256"] for value in layouts})
    spawn_ids = sorted({value["layout_sha256"] for value in layouts})
    layout_payloads = []
    for physical_id in physical_ids:
        record = next(value for value in layouts if value["physical_geometry_sha256"] == physical_id)
        raw_layout = json.loads(Path(record["layout"]).read_text())
        layout_payloads.append(json.dumps({
            "physical_geometry_sha256": physical_id,
            "floor": raw_layout.get("floor"), "exits": raw_layout.get("exits"),
            "signs": [{key: value for key, value in sign.items() if key != "target_exit"}
                      for sign in raw_layout.get("signs", [])],
        }, sort_keys=True))
    spawn_payloads = []
    for spawn_id in spawn_ids:
        record = next(value for value in layouts if value["layout_sha256"] == spawn_id)
        raw_layout = json.loads(Path(record["layout"]).read_text())
        spawn_payloads.append(json.dumps({
            "layout_sha256": spawn_id, "spawn_mode": raw_layout.get("spawn_mode"),
            "spawn_override": raw_layout.get("spawn_override"),
        }, sort_keys=True))
    output = {
        "schema": np.asarray(REGIONAL_SCHEMA),
        "input_keys": np.asarray([
            "group_current_*", "group_area_*", "group_exits_*", "group_signs_*",
            "group_connect_*", "group_observed_sign_targets_*", "group_action_*", "group_current_t",
            "group_horizon", "group_layout_id", "group_spawn_id", "group_field_index",
        ]),
        "label_keys": np.asarray(["group_future_*"]),
        "source_files": person["source_files"], "family_names": person["family_names"],
        "arm_names": person["arm_names"], "direction_names": person["direction_names"],
        "layout_ids": np.asarray(physical_ids), "layout_payloads": np.asarray(layout_payloads),
        "spawn_ids": np.asarray(spawn_ids), "spawn_payloads": np.asarray(spawn_payloads),
        "field_cache_path": np.asarray(str(field_cache.resolve())),
        "field_cache_sha256": np.asarray(audit["field_caches"].get(
            str(field_cache).replace("\\", "/").removeprefix("runs/"), {}).get("file_sha256", "")),
    }
    scalar_keys = {
        "group_source": "source", "group_seed": "seed", "group_family": "family",
        "group_arm": "arm", "group_event_index": "event_index", "group_event_count": "event_count",
        "group_direction": "direction", "group_current_t": "current_t",
        "group_horizon": "horizon", "group_requested_horizon": "requested_horizon",
        "group_grid_nx": "grid_nx", "group_grid_nz": "grid_nz", "group_grid_cell": "grid_cell",
        "group_grid_ox": "grid_ox", "group_grid_oz": "grid_oz",
    }
    for target, source in scalar_keys.items():
        if source in {"grid_nx", "grid_nz", "grid_cell", "grid_ox", "grid_oz"}:
            output[target] = np.asarray([person[source][position] for position in range(len(groups))])
        else:
            output[target] = np.asarray([person[source][np.flatnonzero(person["group"] == group)[0]]
                                         for group in groups])
    output["group_future_t"] = (output["group_current_t"].astype(np.float64)
                                   + output["group_horizon"].astype(np.float64))
    if "split" in person:
        output["group_split"] = np.asarray([
            person["split"][np.flatnonzero(person["group"] == group)[0]] for group in groups], dtype=np.int32)
    else:
        output["group_split"] = np.full(len(groups), -1, dtype=np.int32)
    output["group_replica"] = np.asarray([
        _replica(str(person["source_files"][int(person["source"][np.flatnonzero(person["group"] == group)[0]])]))
        for group in groups], dtype=np.int32)
    output["group_layout_id"] = np.asarray([
        physical_ids.index(layouts[int(output["group_source"][index])]["physical_geometry_sha256"])
        for index in range(len(groups))], dtype=np.int32)
    output["group_spawn_id"] = np.asarray([
        spawn_ids.index(layouts[int(output["group_source"][index])]["layout_sha256"])
        for index in range(len(groups))], dtype=np.int32)
    output["group_exit_count"] = np.asarray([
        len(source_exit_ids[int(source)]) for source in output["group_source"]], dtype=np.int32)
    output["group_sign_count"] = np.asarray([
        len(source_sign_ids[int(source)]) for source in output["group_source"]], dtype=np.int32)
    max_exits = int(output["group_exit_count"].max())
    max_signs = int(output["group_sign_count"].max())
    output["group_exit_mask"] = np.arange(max_exits)[None, :] < output["group_exit_count"][:, None]
    output["group_sign_mask"] = np.arange(max_signs)[None, :] < output["group_sign_count"][:, None]
    plans = []
    field_indices = []
    for new_group, old_group in enumerate(groups):
        index = int(np.flatnonzero(person["group"] == old_group)[0])
        source = int(person["source"][index])
        cells = source_rows[source]["cells"]
        current = person[f"group_current_{old_group}"]
        future = person[f"group_future_{old_group}"]
        if current.shape[1] != len(source_exit_ids[source]) + 4:
            raise ValueError("person cache exit width does not match source")
        output[f"group_current_{new_group}"] = current
        output[f"group_future_{new_group}"] = future
        output[f"group_area_{new_group}"] = person[f"group_area_{old_group}"]
        output[f"group_exits_{new_group}"] = person[f"group_exits_{old_group}"]
        output[f"group_signs_{new_group}"] = source_signs[source]
        output[f"group_connect_{new_group}"] = np.asarray(
            source_rows[source]["cells"]["connect"], dtype=np.float32).reshape(-1, 2)
        output[f"group_observed_sign_targets_{new_group}"] = person[f"group_observed_sign_targets_{old_group}"]
        plans.append(due_action_plan(
            cells.get("action_events", source_rows[source].get("action_events", [])),
            float(person["current_t"][index]), float(person["horizon"][index]),
            source_exit_ids[source], source_sign_ids[source]))
        key = (str(person["source_files"][source]), round(float(person["current_t"][index]), 6),
               round(float(person["requested_horizon"][index]), 6))
        field_group = field_map.get(key, -1)
        if field_group >= 0:
            field_rows = field["group"] == field_group
            if not np.array_equal(field["current"][field_rows], current):
                raise ValueError(f"matched field current differs for regional group {new_group}")
            if not np.array_equal(field["future"][field_rows], future):
                raise ValueError(f"matched field future differs for regional group {new_group}")
        field_indices.append(field_group)
    output["group_field_index"] = np.asarray(field_indices, dtype=np.int32)
    output["group_field_available"] = output["group_field_index"] >= 0
    max_actions = max((len(plan) for plan in plans), default=0)
    for name in ["sign_index", "old_target_index", "new_target_index"]:
        output[f"group_action_{name.removesuffix('_index')}"] = np.full(
            (len(groups), max_actions), -1, dtype=np.int32)
    output["group_action_sign_index"] = np.full((len(groups), max_actions), -1, dtype=np.int32)
    output["group_action_old_target"] = np.full((len(groups), max_actions), -1, dtype=np.int32)
    output["group_action_new_target"] = np.full((len(groups), max_actions), -1, dtype=np.int32)
    output["group_action_effective_t"] = np.zeros((len(groups), max_actions), dtype=np.float32)
    output["group_action_relative_t"] = np.zeros((len(groups), max_actions), dtype=np.float32)
    output["group_action_mask"] = np.zeros((len(groups), max_actions), dtype=bool)
    for group, plan in enumerate(plans):
        for index, event in enumerate(plan):
            output["group_action_mask"][group, index] = True
            output["group_action_sign_index"][group, index] = event["sign_index"]
            output["group_action_old_target"][group, index] = event["old_target_index"]
            output["group_action_new_target"][group, index] = event["new_target_index"]
            output["group_action_effective_t"][group, index] = event["effective_t"]
            output["group_action_relative_t"][group, index] = event["relative_t"]
    validate_regional_cache(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **output)
    metadata = {
        "schema": REGIONAL_SCHEMA, "groups": len(groups),
        "rows_current_cells": int(sum(len(output[f"group_current_{group}"]) for group in range(len(groups)))),
        "person_cache": str(person_cache.resolve()), "person_cache_sha256": audit["person_caches"][
            str(person_cache.parent.relative_to(Path("runs"))).replace("\\", "/")]["file_sha256"],
        "field_cache": str(field_cache.resolve()), "field_cache_sha256": output["field_cache_sha256"].item(),
        "horizons": sorted(set(float(value) for value in output["group_requested_horizon"])),
        "interpolated": False, "future_truth_is_label_only": True,
        "history": "referenced only where group_field_available=true; never fabricated",
        "field_matched_groups": int(output["group_field_available"].sum()),
        "action_groups": int(output["group_action_mask"].any(axis=1).sum()),
        "physical_layout_ids": physical_ids, "spawn_ids": spawn_ids,
        "data_roles": audit["data_roles"], "support_contract": audit["support_contract"],
    }
    out.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def real_history(rows, current_index, n_exits, depth=2):
    from station_rl.field_response_data import normalise_cells

    current_t = float(rows[current_index]["t"])
    states = np.zeros((depth, *normalise_cells(rows[current_index]["cells"], n_exits).shape), dtype=np.float32)
    times = np.zeros(depth, dtype=np.float64)
    dt = np.zeros(depth, dtype=np.float64)
    valid = np.zeros(depth, dtype=bool)
    for offset in range(depth):
        index = current_index - depth + offset
        if index < 0:
            continue
        states[offset] = normalise_cells(rows[index]["cells"], n_exits)
        times[offset] = float(rows[index]["t"])
        dt[offset] = current_t - times[offset]
        valid[offset] = True
    return {"state": states, "time": times, "dt": dt, "valid": valid}


def past_action_plan(events, current_t, exit_ids, sign_ids):
    result = []
    for order, event in enumerate(events):
        effective_t = float(event["effective_t"] if "effective_t" in event else event["t"])
        if effective_t < float(current_t) - 1e-6:
            result.append({
                "sign_index": list(sign_ids).index(event["sign_id"]),
                "old_target_index": list(exit_ids).index(event["old_target"]),
                "new_target_index": list(exit_ids).index(event["new_target"]),
                "effective_t": effective_t, "relative_t": effective_t - float(current_t),
                "event_order": order,
            })
    return sorted(result, key=lambda row: (row["effective_t"], row["event_order"]))


def exit_states(rows, current_index, future_index, population=None):
    current = np.asarray(rows[current_index]["cells"]["exits"], dtype=np.float32).copy()
    future = np.asarray(rows[future_index]["cells"]["exits"], dtype=np.float32).copy()
    if population is not None:
        if population <= 0:
            raise ValueError("exit state population must be positive")
        current[:, 3:] *= float(population)
        future[:, 3:] *= float(population)
    return current, future


def augment_regional_cache(base_cache, out, history_depth=2):
    import hashlib
    from station_rl.field_response_data import normalise_cells
    from station_rl.sign_response import load_rows

    base_cache, out = Path(base_cache), Path(out)
    with np.load(base_cache, allow_pickle=False) as raw:
        data = {key: raw[key] for key in raw.files}
    validate_regional_cache(data)
    base_metadata = json.loads(base_cache.with_suffix(".meta.json").read_text())
    person_metadata = json.loads(Path(base_metadata["person_cache"]).with_suffix(".meta.json").read_text())
    raw_hashes = {entry["path"]: entry["sha256"] for entry in person_metadata["source_fingerprint"]["files"]
                  if str(entry["path"]).endswith(".jsonl")}
    rows_by_source = [load_rows(path) for path in data["source_files"]]
    groups = len(data["group_current_t"])
    data["schema"] = np.asarray("regional_field_v2")
    data["input_keys"] = np.asarray(list(data["input_keys"]) + [
        "group_history_*", "group_observed_action_*", "group_exit_state_current_*"])
    data["label_keys"] = np.asarray(list(data["label_keys"]) + ["group_exit_state_future_*"])
    data["raw_source_sha256"] = np.asarray([
        raw_hashes.get(str(path), hashlib.sha256(Path(path).read_bytes()).hexdigest())
        for path in data["source_files"]])
    histories = []
    observed = []
    history_time = np.zeros((groups, history_depth), dtype=np.float64)
    history_dt = np.zeros((groups, history_depth), dtype=np.float64)
    history_valid = np.zeros((groups, history_depth), dtype=bool)
    for group in range(groups):
        source = int(data["group_source"][group])
        rows = rows_by_source[source]
        times = np.asarray([row["t"] for row in rows], dtype=float)
        current_t = float(data["group_current_t"][group])
        future_t = float(data["group_future_t"][group])
        current_index = int(np.argmin(np.abs(times - current_t)))
        future_index = int(np.argmin(np.abs(times - future_t)))
        if abs(times[current_index] - current_t) > 0.11 or abs(times[future_index] - future_t) > 0.11:
            raise ValueError(f"regional group {group} lacks exact current/future source frames")
        n_exits = int(data["group_exit_count"][group])
        if not np.array_equal(normalise_cells(rows[current_index]["cells"], n_exits), data[f"group_current_{group}"]):
            raise ValueError(f"regional group {group} current source mismatch")
        if not np.array_equal(normalise_cells(rows[future_index]["cells"], n_exits), data[f"group_future_{group}"]):
            raise ValueError(f"regional group {group} future source mismatch")
        history = real_history(rows, current_index, n_exits, history_depth)
        history["dt"] = np.where(history["valid"], current_t - history["time"], 0.0)
        histories.append(history["state"])
        history_time[group], history_dt[group], history_valid[group] = history["time"], history["dt"], history["valid"]
        data[f"group_history_state_{group}"] = history["state"]
        current_exit, future_exit = exit_states(
            rows, current_index, future_index, population=len(rows[0]["persons"]))
        data[f"group_exit_state_current_{group}"] = current_exit
        data[f"group_exit_state_future_{group}"] = future_exit
        events = rows[current_index].get("action_events", [])
        observed.append(past_action_plan(
            events, current_t, list(rows[current_index]["cells"]["exit_ids"]),
            list(rows[current_index]["cells"]["sign_ids"])))
        if data["group_action_mask"][group].any() and not history_valid[group].any():
            raise ValueError(f"action-current group {group} has no real history")
    data["group_history_time"] = history_time
    data["group_history_dt"] = history_dt
    data["group_history_valid"] = history_valid
    max_observed = max((len(plan) for plan in observed), default=0)
    data["group_observed_action_mask"] = np.zeros((groups, max_observed), dtype=bool)
    for key, dtype in [("sign_index", np.int32), ("old_target", np.int32), ("new_target", np.int32)]:
        data[f"group_observed_action_{key}"] = np.full((groups, max_observed), -1, dtype=dtype)
    data["group_observed_action_effective_t"] = np.zeros((groups, max_observed), dtype=np.float32)
    data["group_observed_action_relative_t"] = np.zeros((groups, max_observed), dtype=np.float32)
    for group, plan in enumerate(observed):
        for index, event in enumerate(plan):
            data["group_observed_action_mask"][group, index] = True
            for key in ["sign_index", "old_target", "new_target"]:
                data[f"group_observed_action_{key}"][group, index] = event[key if key == "sign_index" else key + "_index"]
            data["group_observed_action_effective_t"][group, index] = event["effective_t"]
            data["group_observed_action_relative_t"][group, index] = event["relative_t"]
    validate_regional_cache(data)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() or out.with_suffix(".meta.json").exists():
        raise FileExistsError(out)
    np.savez_compressed(out, **data)
    metadata = dict(base_metadata)
    metadata.update({
        "schema": "regional_field_v2", "base_cache": str(base_cache.resolve()),
        "base_cache_sha256": hashlib.sha256(base_cache.read_bytes()).hexdigest(),
        "history_depth": history_depth, "history_interpolated": False,
        "history_valid_groups": int(history_valid.any(axis=1).sum()),
        "action_groups_with_history": int((data["group_action_mask"].any(axis=1) & history_valid.any(axis=1)).sum()),
        "observed_action_groups": int(data["group_observed_action_mask"].any(axis=1).sum()),
        "exit_state_columns": ["x", "z", "width", "queue", "evac", "throughput"],
        "exit_state_count_units": "persons; source fraction columns scaled by initial population",
        "future_exit_state_is_label_only": True,
    })
    out.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def validate_regional_cache(data):
    if any("future" in str(key) for key in data.get("input_keys", [])):
        raise ValueError("future truth cannot be an input")
    groups = len(data["group_current_t"])
    source_splits = {}
    for group in range(groups):
        current = data[f"group_current_{group}"]
        future = data[f"group_future_{group}"]
        n_exits = int(data["group_exit_count"][group])
        area = data[f"group_area_{group}"]
        regional_state(current, area, n_exits)
        regional_state(future, area, n_exits)
        connect = np.asarray(data[f"group_connect_{group}"])
        if connect.shape != (len(area), 2) or not np.all(np.isfinite(connect)):
            raise ValueError("connect must be finite with shape [cells,2]")
        if current.shape != future.shape:
            raise ValueError("current and future regional states must have equal shape")
        if abs(float(data["group_future_t"][group] - data["group_current_t"][group]
                   - data["group_horizon"][group])) > 1e-6:
            raise ValueError("actual horizon does not match current/future timestamps")
        source = int(data["group_source"][group])
        split = int(data["group_split"][group])
        if source in source_splits and source_splits[source] != split:
            raise ValueError("source episodes cannot span splits")
        source_splits[source] = split
        mask = data["group_action_mask"][group]
        for index in np.flatnonzero(mask):
            effective_t = float(data["group_action_effective_t"][group, index])
            relative_t = float(data["group_action_relative_t"][group, index])
            if abs(relative_t - (effective_t - float(data["group_current_t"][group]))) > 1e-6:
                raise ValueError("action relative time is inconsistent")
            if relative_t < -1e-6 or relative_t > float(data["group_horizon"][group]) + 1e-6:
                raise ValueError("action is outside the prediction horizon")
            if not 0 <= int(data["group_action_sign_index"][group, index]) < int(data["group_sign_count"][group]):
                raise ValueError("action sign index is invalid")
            for key in ["group_action_old_target", "group_action_new_target"]:
                if not 0 <= int(data[key][group, index]) < n_exits:
                    raise ValueError("action target index is invalid")
    if "group_history_valid" in data:
        for group in range(groups):
            current = data[f"group_current_{group}"]
            history = data[f"group_history_state_{group}"]
            if history.shape[1:] != current.shape:
                raise ValueError("history state shape differs from current state")
            for index in np.flatnonzero(data["group_history_valid"][group]):
                history_t = float(data["group_history_time"][group, index])
                if history_t >= float(data["group_current_t"][group]) - 1e-6:
                    raise ValueError("history must be strictly before current time")
                if abs(float(data["group_history_dt"][group, index])
                       - (float(data["group_current_t"][group]) - history_t)) > 1e-6:
                    raise ValueError("history dt is inconsistent")
            current_exit = data[f"group_exit_state_current_{group}"]
            future_exit = data[f"group_exit_state_future_{group}"]
            if current_exit.shape != future_exit.shape or current_exit.shape != (int(data["group_exit_count"][group]), 6):
                raise ValueError("exit state must be [exits,6]")
            for index in np.flatnonzero(data["group_observed_action_mask"][group]):
                relative_t = float(data["group_observed_action_relative_t"][group, index])
                effective_t = float(data["group_observed_action_effective_t"][group, index])
                if relative_t >= -1e-6 or abs(relative_t - (effective_t - float(data["group_current_t"][group]))) > 1e-6:
                    raise ValueError("observed action must be a past event with exact age")
    return True
