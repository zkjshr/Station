from pathlib import Path

import numpy as np

from station_rl.field_response_data import (
    _sampling_times,
    _source_files,
    crosses_event,
    measured_horizon,
    normalise_cells,
    select_field_frames,
)
from station_rl.intent_response_data import feature_vector, select_persons, time_index
from station_rl.intervention_events import response_strata
from station_rl.person_response_data import _eligible, label_person_response
from station_rl.sign_perception import sign_perception
from station_rl.sign_response import load_rows

BASE_DIM = 57
SIGN_DIM = 11
EXIT_DIM = 7


def switch_from_destination(destination, current_target, exit_count):
    destination = np.asarray(destination)
    current_target = np.asarray(current_target)
    current_semantic = np.where(current_target >= 0, current_target, int(exit_count))
    return ((destination != current_semantic) & (destination != int(exit_count) + 1)).astype(np.float32)


def sign_feature_rows(person, cells, events, current_t, condition_on_current=False):
    sign_rows = np.asarray(cells["signs"], dtype=np.float32)
    exits = np.asarray(cells["exits"], dtype=np.float32)
    exit_ids = list(cells["exit_ids"])
    result = []
    for index, sign_id in enumerate(cells["sign_ids"]):
        dx = float(sign_rows[index, 0]) - float(person["x"])
        dz = float(sign_rows[index, 1]) - float(person["z"])
        target_index = int(cells["sign_targets"][index])
        if condition_on_current:
            for event in events:
                event_time = float(event["effective_t"] if "effective_t" in event else event["t"])
                if event["sign_id"] == sign_id and abs(event_time - float(current_t)) <= 1e-6:
                    if event["new_target"] not in exit_ids:
                        raise ValueError("conditioned sign target is not an observed exit")
                    target_index = exit_ids.index(event["new_target"])
        target_dx = target_dz = 0.0
        if 0 <= target_index < len(exits):
            target_dx = (float(exits[target_index, 0]) - float(person["x"])) / 100.0
            target_dz = (float(exits[target_index, 1]) - float(person["z"])) / 100.0
        changed = [float(event["effective_t"] if "effective_t" in event else event["t"]) for event in events
                   if event["sign_id"] == sign_id
                   and float(event["effective_t"] if "effective_t" in event else event["t"]) <= float(current_t) + 1e-6]
        age = (float(current_t) - max(changed)) / 120.0 if changed else 1.0
        target = exit_ids[target_index] if 0 <= target_index < len(exit_ids) else ""
        result.append([
            dx / 25.0, dz / 25.0, float(sign_rows[index, 2]), float(sign_rows[index, 3]),
            target_dx, target_dz, np.hypot(dx, dz) / 25.0,
            float(sign_id in person.get("readable_sign_ids", [])),
            float(person.get("cooldown_remaining", 0.0) <= 0.0
                  and person.get("guidance_count", 0) < 3
                  and person.get("sign_compliant", True)
                  and not person.get("is_queued", False)),
            float(bool(target) and target != person["target_exit"]), age,
        ])
    return np.asarray(result, dtype=np.float32).reshape(-1, SIGN_DIM)


def _exit_geometry(person, cells, target):
    ids = list(cells["exit_ids"])
    if target not in ids:
        return [0.0, 0.0, 0.0, 0.0]
    row = cells["exits"][ids.index(target)]
    dx = float(row[0]) - float(person["x"])
    dz = float(row[1]) - float(person["z"])
    return [dx / 100.0, dz / 100.0, np.hypot(dx, dz) / 100.0, 1.0]


def _invariant_base_features(base, person, cells, event):
    result = list(base)
    if len(result) != 48:
        raise ValueError("expected the original 48 person features")
    current = _exit_geometry(person, cells, person["target_exit"])
    if current[3] and current[2] > 0.0:
        speed = np.hypot(float(person["vx"]), float(person["vz"]))
        alignment = (float(person["vx"]) * current[0] + float(person["vz"]) * current[1]) / (
            max(speed, 1e-6) * current[2])
    else:
        alignment = 0.0
    result[6:11] = current + [alignment]
    result[24:28] = _exit_geometry(person, cells, event["old_target"])
    result[28:32] = _exit_geometry(person, cells, event["new_target"])
    return result


def _response_context(person, cells, events, strata, current_t, condition_on_current=False):
    if len(events) != len(strata):
        raise ValueError("events and response strata must have equal length")
    person_id = int(person["id"])
    event_indices = [
        index for index, event in enumerate(events)
        if float(event["effective_t"] if "effective_t" in event else event["t"]) <= float(current_t) + 1e-6
        and person["target_exit"] == event["old_target"]
    ]
    eligible = False
    for index in event_indices:
        sign_id = events[index]["sign_id"]
        if sign_id not in cells["sign_ids"]:
            continue
        sign_index = list(cells["sign_ids"]).index(sign_id)
        event_time = float(events[index]["effective_t"] if "effective_t" in events[index] else events[index]["t"])
        if condition_on_current and abs(event_time - float(current_t)) <= 1e-6:
            candidate = events[index]["new_target"]
            if candidate not in cells["exit_ids"]:
                raise ValueError("conditioned response target is not an observed exit")
        else:
            target_index = int(cells["sign_targets"][sign_index])
            if not 0 <= target_index < len(cells["exit_ids"]):
                continue
            candidate = cells["exit_ids"][target_index]
        eligible = eligible or _eligible(person, sign_id, candidate)
    no_contact = bool(event_indices) and all(
        person_id in strata[index]["no_contact"] for index in event_indices)
    return {"eligible": bool(eligible), "no_contact": bool(no_contact),
            "event_indices": event_indices}


def _exit_feature_rows(person, cells):
    exit_rows = np.asarray(cells["exits"], dtype=np.float32)
    ids = list(cells["exit_ids"])
    result = []
    for index, row in enumerate(exit_rows):
        dx = float(row[0]) - float(person["x"])
        dz = float(row[1]) - float(person["z"])
        result.append([
            dx / 100.0, dz / 100.0, float(row[2]) / 40.0,
            float(row[3]), float(row[4]), float(ids[index] == person["target_exit"]),
            np.hypot(dx, dz) / 100.0,
        ])
    return np.asarray(result, dtype=np.float32).reshape(-1, EXIT_DIM)


def _feature_event(cells, events, current_t):
    past = [event for event in events
            if float(event["effective_t"] if "effective_t" in event else event["t"]) <= float(current_t) + 1e-6]
    if past:
        event = dict(past[-1])
        event["t"] = float(event["effective_t"] if "effective_t" in event else event["t"])
        return event
    if events:
        event = dict(events[0])
        event["new_target"] = event["old_target"]
        event["t"] = float(current_t)
        return event
    sign_ids = list(cells["sign_ids"])
    sign_id = "sign_19" if "sign_19" in sign_ids else sign_ids[0]
    target_index = int(cells["sign_targets"][sign_ids.index(sign_id)])
    target = list(cells["exit_ids"])[target_index]
    return {"t": float(current_t), "effective_t": float(current_t),
            "sign_id": sign_id, "old_target": target, "new_target": target}


def _select_event_frames(times, event_times, offsets):
    times = np.asarray(times, dtype=float)
    selected = set()
    for event_time in event_times:
        for offset in offsets:
            target = float(event_time) + float(offset)
            index = int(np.searchsorted(times, target - 1e-6, side="left"))
            if index < len(times) and abs(float(times[index]) - target) <= 0.11:
                selected.add(index)
    return sorted(selected)


def _crosses_transition_event(current_t, future_t, events, allow_current):
    if not allow_current:
        return crosses_event(current_t, future_t, events)
    return any(current_t + 1e-6 < float(event["effective_t"] if "effective_t" in event else event["t"])
               <= future_t + 1e-6 for event in events)


def _cell_features(person, cells):
    grid = cells["grid"]
    nx, nz, cell = int(grid["nx"]), int(grid["nz"]), float(grid["cell"])
    ix = int(np.floor((float(person["x"]) - float(grid["ox"])) / cell))
    iz = int(np.floor((float(person["z"]) - float(grid["oz"])) / cell))
    if not (0 <= ix < nx and 0 <= iz < nz):
        raise ValueError("person position is outside the grid")
    index = iz * nx + ix
    return [
        float(cells["density"][index]) / 4.0, float(cells["speed"][index]) / 1.5,
        float(cells["vx"][index]) / 1.5, float(cells["vz"][index]) / 1.5,
        float(cells["walkable"][index]), float(cells["connect"][2 * index]),
        float(cells["connect"][2 * index + 1]),
    ]


def _pad_set_rows(values, feature_dim):
    if not values:
        raise ValueError("no person transition samples")
    width = max(len(np.asarray(value).reshape(-1, feature_dim)) for value in values)
    result = np.zeros((len(values), width, feature_dim), dtype=np.float32)
    mask = np.zeros((len(values), width), dtype=bool)
    for index, value in enumerate(values):
        row = np.asarray(value, dtype=np.float32).reshape(-1, feature_dim)
        result[index, :len(row)] = row
        mask[index, :len(row)] = True
    return result, mask


def build_transition_samples(roots, horizons=(0.5, 1.0, 2.0), frame_cap=12,
                             person_cap=40, seeds=None, event_offsets=None,
                             allow_event_at_current=False):
    if isinstance(roots, (str, Path)):
        roots = [roots]
    specs = []
    for root in roots:
        specs.extend((Path(root), *spec) for spec in _source_files(root))
    if seeds is not None:
        allowed = {int(seed) for seed in seeds}
        specs = [spec for spec in specs
                 if int(spec[3].name.split("_")[0].replace("seed", "")) in allowed]
    specs = [spec for spec in specs if float(spec[3].stem.rsplit("_t", 1)[1]) >= 10.0]
    if not specs:
        raise ValueError("no full person transition sources")
    family_names = sorted({spec[1] for spec in specs})
    arm_names = sorted({spec[2] for spec in specs})
    reason_codes = {}
    output = {key: [] for key in (
        "base", "signs", "exits", "current_velocity", "future_velocity",
        "current_position", "future_position", "destination", "direct", "direct_known",
        "future_active", "current_target", "switch", "remaining_delay", "event_delay", "horizon", "requested_horizon", "seed",
        "family", "arm", "eligible", "no_contact", "person_id", "current_t",
        "event_index", "reason", "source", "group", "event_count",
        "response_sign_id", "response_event_index", "direction", "response_direction",
        "action_conditioned", "action_time", "observed_sign_targets",
        "sign_count", "exit_count", "group_current", "group_future", "group_area", "group_exits",
        "grid_nx", "grid_nz", "grid_cell", "grid_ox", "grid_oz",
        "eval_base", "eval_signs", "eval_exits", "eval_velocity", "eval_position", "eval_target")}
    direction_codes = {}
    source_files = []
    group = 0
    for source_index, (root, family, arm, path, config) in enumerate(specs):
        seed = int(path.name.split("_")[0].replace("seed", ""))
        rows = load_rows(path)
        source_files.append(str(path))
        first_cells = rows[0]["cells"]
        sign_positions = {sign_id: first_cells["signs"][index][:2]
                          for index, sign_id in enumerate(first_cells["sign_ids"])}
        times = np.asarray([row["t"] for row in rows], dtype=float)
        events = rows[0].get("action_events", [])
        strata = [response_strata(rows, float(event["effective_t"] if "effective_t" in event else event["t"]),
                                 [event["sign_id"]], event["old_target"], event["new_target"])
                  for event in events]
        sample_times = _sampling_times(path, rows, config)
        if event_offsets is not None and sample_times:
            frame_indices = _select_event_frames(times, sample_times, event_offsets)
        else:
            frame_indices = select_field_frames(times, sample_times, cap=frame_cap)
        for current_index in frame_indices:
            current = rows[current_index]
            current_t = float(current["t"])
            feature_event = _feature_event(current["cells"], events, current_t)
            sign_id = feature_event["sign_id"]
            perception = sign_perception(
                current["persons"], sign_id, sign_positions[sign_id], feature_event["new_target"])
            selected = select_persons(current["persons"], cap=person_cap, sign_id=sign_id)
            active_event = max((index for index, event in enumerate(events)
                                if float(event["effective_t"] if "effective_t" in event else event["t"]) < current_t - 1e-6
                                or (allow_event_at_current and abs(float(
                                    event["effective_t"] if "effective_t" in event else event["t"]) - current_t) <= 1e-6)),
                               default=-1)
            action_conditioned = bool(allow_event_at_current and any(
                abs(float(event["effective_t"] if "effective_t" in event else event["t"]) - current_t) <= 1e-6
                for event in events))
            action_time = (float(events[active_event]["effective_t"]
                                 if "effective_t" in events[active_event] else events[active_event]["t"])
                           if active_event >= 0 else -1.0)
            direction = f"{feature_event['old_target']}->{feature_event['new_target']}"
            if direction not in direction_codes:
                direction_codes[direction] = len(direction_codes)
            for horizon in horizons:
                future_index = time_index(times, current_index, horizon)
                if future_index is None or _crosses_transition_event(
                        current_t, float(times[future_index]), events, allow_event_at_current):
                    continue
                actual_horizon = measured_horizon(times, current_index, future_index)
                future_rows = rows[current_index + 1:future_index + 1]
                future_map = {int(person["id"]): person for person in rows[future_index]["persons"]}
                exit_ids = list(current["cells"]["exit_ids"])
                for person in selected:
                    future_person = future_map.get(int(person["id"]))
                    future_target = future_person["target_exit"] if future_person is not None else "__evac__"
                    destination = exit_ids.index(future_target) if future_target in exit_ids else len(exit_ids) + int(future_target == "__evac__")
                    base = feature_vector(person, sign_id, sign_positions[sign_id], feature_event,
                                          current_t, actual_horizon, perception)
                    base = _invariant_base_features(base, person, current["cells"], feature_event)
                    base.extend([float(person["x"]) / 100.0, float(person["z"]) / 100.0])
                    base.extend(_cell_features(person, current["cells"]))
                    if len(base) != BASE_DIM:
                        raise ValueError(f"unexpected base feature width: {len(base)}")
                    response = label_person_response(person, future_rows, events, current_t)
                    context = _response_context(
                        person, current["cells"], events, strata, current_t,
                        condition_on_current=allow_event_at_current)
                    response_event_index = int(response["response_event_index"])
                    response_direction = -1
                    if response_event_index >= 0:
                        response_event = events[response_event_index]
                        name = f"{response_event['old_target']}->{response_event['new_target']}"
                        if name not in direction_codes:
                            direction_codes[name] = len(direction_codes)
                        response_direction = direction_codes[name]
                    reason = response["reason"]
                    if reason not in reason_codes:
                        reason_codes[reason] = len(reason_codes)
                    output["base"].append(base)
                    output["signs"].append(sign_feature_rows(
                        person, current["cells"], events, current_t,
                        condition_on_current=allow_event_at_current))
                    output["exits"].append(_exit_feature_rows(person, current["cells"]))
                    output["current_velocity"].append([person["vx"], person["vz"]])
                    output["future_velocity"].append([
                        future_person["vx"] if future_person is not None else 0.0,
                        future_person["vz"] if future_person is not None else 0.0])
                    output["current_position"].append([person["x"], person["z"]])
                    output["future_position"].append([
                        future_person["x"] if future_person is not None else person["x"],
                        future_person["z"] if future_person is not None else person["z"]])
                    output["destination"].append(destination)
                    output["direct"].append(float(response["direct"]))
                    output["direct_known"].append(bool(response["direct_known"]))
                    output["future_active"].append(future_person is not None)
                    output["current_target"].append(exit_ids.index(person["target_exit"]) if person["target_exit"] in exit_ids else -1)
                    output["switch"].append(switch_from_destination(destination, output["current_target"][-1], len(exit_ids)))
                    output["remaining_delay"].append(float(response["remaining_response_delay"] or 0.0))
                    output["event_delay"].append(float(response["event_response_delay"] or 0.0))
                    output["horizon"].append(actual_horizon)
                    output["requested_horizon"].append(float(horizon))
                    output["seed"].append(seed)
                    output["family"].append(family_names.index(family))
                    output["arm"].append(arm_names.index(arm))
                    output["eligible"].append(context["eligible"])
                    output["no_contact"].append(context["no_contact"])
                    output["person_id"].append(int(person["id"]))
                    output["current_t"].append(current_t)
                    output["event_index"].append(active_event)
                    output["event_count"].append(len(events))
                    output["response_sign_id"].append(response["response_sign_id"])
                    output["response_event_index"].append(response_event_index)
                    output["direction"].append(direction_codes[direction])
                    output["response_direction"].append(response_direction)
                    output["action_conditioned"].append(action_conditioned)
                    output["action_time"].append(action_time)
                    output["sign_count"].append(len(current["cells"]["sign_ids"]))
                    output["exit_count"].append(len(exit_ids))
                    output["reason"].append(reason_codes[reason])
                    output["source"].append(source_index)
                    output["group"].append(group)
                group_grid = current["cells"]["grid"]
                group_area = float(group_grid["cell"]) ** 2 * np.asarray(
                    current["cells"]["walkable"], dtype=np.float32)
                full_base, full_signs, full_exits, full_targets = [], [], [], []
                for full_person in current["persons"]:
                    features = feature_vector(full_person, sign_id, sign_positions[sign_id], feature_event,
                                              current_t, actual_horizon, perception)
                    features = _invariant_base_features(features, full_person, current["cells"], feature_event)
                    features.extend([float(full_person["x"]) / 100.0, float(full_person["z"]) / 100.0])
                    features.extend(_cell_features(full_person, current["cells"]))
                    full_base.append(features)
                    full_signs.append(sign_feature_rows(
                        full_person, current["cells"], events, current_t,
                        condition_on_current=allow_event_at_current))
                    full_exits.append(_exit_feature_rows(full_person, current["cells"]))
                    full_targets.append(exit_ids.index(full_person["target_exit"]) if full_person["target_exit"] in exit_ids else -1)
                output["eval_base"].append(np.asarray(full_base, dtype=np.float32).reshape(-1, BASE_DIM))
                output["eval_signs"].append(np.asarray(full_signs, dtype=np.float32))
                output["eval_exits"].append(np.asarray(full_exits, dtype=np.float32))
                output["eval_velocity"].append(np.asarray([[p["vx"], p["vz"]] for p in current["persons"]], dtype=np.float32).reshape(-1, 2))
                output["eval_position"].append(np.asarray([[p["x"], p["z"]] for p in current["persons"]], dtype=np.float32).reshape(-1, 2))
                output["eval_target"].append(np.asarray(full_targets, dtype=np.int32))
                output["group_current"].append(normalise_cells(current["cells"], n_exits=len(exit_ids)))
                output["group_future"].append(normalise_cells(rows[future_index]["cells"], n_exits=len(exit_ids)))
                output["group_area"].append(group_area)
                output["group_exits"].append(np.asarray(current["cells"]["exits"], dtype=np.float32)[:, :2])
                output["observed_sign_targets"].append(np.asarray(
                    current["cells"]["sign_targets"], dtype=np.int32))
                output["grid_nx"].append(int(group_grid["nx"]))
                output["grid_nz"].append(int(group_grid["nz"]))
                output["grid_cell"].append(float(group_grid["cell"]))
                output["grid_ox"].append(float(group_grid["ox"]))
                output["grid_oz"].append(float(group_grid["oz"]))
                group += 1
    float_keys = {"current_velocity", "future_velocity", "current_position", "future_position",
                  "switch", "remaining_delay", "event_delay", "horizon", "requested_horizon", "current_t", "action_time", "group_area", "grid_cell",
                  "grid_ox", "grid_oz"}
    bool_keys = {"direct_known", "future_active", "eligible", "no_contact", "action_conditioned"}
    result = {
        "feature_names": [f"base_{i}" for i in range(BASE_DIM)],
        "family_names": family_names, "arm_names": arm_names,
        "source_files": source_files, "reason_names": sorted(reason_codes, key=reason_codes.get),
        "direction_names": sorted(direction_codes, key=direction_codes.get),
        "label_schema": 2, "feature_semantics": "relative_exit_geometry_v2",
    }
    result["signs"], result["sign_mask"] = _pad_set_rows(output["signs"], SIGN_DIM)
    result["exits"], result["exit_mask"] = _pad_set_rows(output["exits"], EXIT_DIM)
    max_exits = result["exits"].shape[1]
    destination = np.asarray(output["destination"], dtype=np.int32).copy()
    for index, (label, exit_count) in enumerate(zip(destination, output["exit_count"])):
        if label == exit_count:
            destination[index] = max_exits
        elif label == exit_count + 1:
            destination[index] = max_exits + 1
        elif label < 0 or label > exit_count + 1:
            raise ValueError("invalid destination label")
    output["destination"] = destination
    for key, values in output.items():
        if key == "base":
            result[key] = np.asarray(values, dtype=np.float32).reshape(-1, BASE_DIM)
        elif key in {"signs", "exits", "observed_sign_targets", "group_current", "group_future", "group_exits", "group_area",
                     "eval_base", "eval_signs", "eval_exits", "eval_velocity", "eval_position", "eval_target"}:
            continue
        elif key in float_keys:
            result[key] = np.asarray(values, dtype=np.float32)
        elif key in bool_keys:
            result[key] = np.asarray(values, dtype=bool)
        elif key == "response_sign_id":
            result[key] = np.asarray(values, dtype=str)
        else:
            result[key] = np.asarray(values, dtype=np.int32)
    for group in range(len(output["group_current"])):
        result[f"group_current_{group}"] = np.asarray(output["group_current"][group], dtype=np.float32)
        result[f"group_future_{group}"] = np.asarray(output["group_future"][group], dtype=np.float32)
        result[f"group_exits_{group}"] = np.asarray(output["group_exits"][group], dtype=np.float32)
        result[f"group_area_{group}"] = np.asarray(output["group_area"][group], dtype=np.float32)
        result[f"group_observed_sign_targets_{group}"] = np.asarray(
            output["observed_sign_targets"][group], dtype=np.int32)
        for key in ("base", "signs", "exits", "velocity", "position", "target"):
            result[f"group_eval_{key}_{group}"] = output[f"eval_{key}"][group]
    return result
