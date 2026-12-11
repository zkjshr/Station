import hashlib
import json
from pathlib import Path

import numpy as np

from station_rl.intervention_events import response_strata
from station_rl.intent_response_data import time_index
from station_rl.sign_perception import sign_perception
from station_rl.sign_response import load_rows


def normalise_cells(cells, n_exits=4):
    density = np.asarray(cells["density"], dtype=np.float32)
    n_cells = len(density)
    intent = np.asarray(cells["intent"], dtype=np.float32).reshape(n_cells, n_exits).copy()
    totals = intent.sum(axis=1, keepdims=True)
    np.divide(intent, totals, out=intent, where=totals > 0.0)
    state = np.column_stack([
        intent,
        np.asarray(cells["speed"], dtype=np.float32),
        np.asarray(cells["vx"], dtype=np.float32),
        np.asarray(cells["vz"], dtype=np.float32),
        density,
    ])
    return state.astype(np.float32, copy=False)


def transition_masks(current, future, walkable_area):
    current = np.asarray(current)
    future = np.asarray(future)
    area = np.asarray(walkable_area)
    current_count = current[:, -1] * area
    future_count = future[:, -1] * area
    occupied = (current_count + future_count) > 1e-6
    return {
        "destination": (future_count > 1e-6) & (future[:, :-1].sum(axis=1) > 0.5),
        "density": occupied & (area > 0.0),
    }


def crosses_event(current_t, future_t, events):
    if float(future_t) <= float(current_t):
        raise ValueError("future_t must be later than current_t")
    for event in events:
        effective_t = float(event["effective_t"] if "effective_t" in event else event["t"])
        if float(current_t) <= effective_t + 1e-6 and effective_t <= float(future_t) + 1e-6:
            return True
    return False


def measured_horizon(times, current_index, future_index):
    value = float(times[future_index]) - float(times[current_index])
    if value <= 0.0:
        raise ValueError("horizon must be positive")
    return value


def _event_response_matches(person, event, current_t, observed_t):
    effective_t = float(event["effective_t"] if "effective_t" in event else event["t"])
    read_t = float(person.get("last_sign_read_sim_time", -1.0))
    change_t = float(person.get("last_destination_change_sim_time", -1.0))
    return (
        person["target_exit"] == event["new_target"]
        and person.get("last_read_sign_id", "") == event["sign_id"]
        and effective_t - 1e-6 <= read_t <= observed_t + 1e-6
        and current_t - 1e-6 <= change_t <= observed_t + 1e-6
        and not person.get("target_is_fallback", True)
    )


def direct_responders(current_persons, future_persons, events, current_t, future_t=None):
    future_t = float(current_t) if future_t is None else float(future_t)
    future_by_id = {int(person["id"]): person for person in future_persons}
    responders = set()
    for person in current_persons:
        future = future_by_id.get(int(person["id"]))
        if future is None:
            continue
        for event in events:
            effective_t = float(event["effective_t"] if "effective_t" in event else event["t"])
            if effective_t >= float(current_t) - 1e-6:
                continue
            if (person["target_exit"] == event["old_target"]
                    and _event_response_matches(future, event, current_t, future_t)):
                responders.add(int(person["id"]))
                break
    return responders


def direct_response_indices(rows, current_index, events):
    current_row = rows[current_index]
    current_t = float(current_row["t"])
    pending = {}
    for person in current_row["persons"]:
        relevant = []
        for event in events:
            effective_t = float(event["effective_t"] if "effective_t" in event else event["t"])
            if effective_t < current_t - 1e-6 and person["target_exit"] == event["old_target"]:
                relevant.append(event)
        if relevant:
            pending[int(person["id"])] = relevant
    first_response = {}
    for row_index in range(current_index + 1, len(rows)):
        if not pending:
            break
        observed_t = float(rows[row_index]["t"])
        for person in rows[row_index]["persons"]:
            person_id = int(person["id"])
            if person_id not in pending:
                continue
            for event in pending[person_id]:
                if _event_response_matches(person, event, current_t, observed_t):
                    first_response[person_id] = row_index
                    del pending[person_id]
                    break
    return first_response


def direct_responders_between(rows, current_index, future_index, events):
    if not 0 <= current_index < future_index < len(rows):
        raise ValueError("invalid current/future row indices")
    return {
        person_id for person_id, row_index in direct_response_indices(rows, current_index, events).items()
        if row_index <= future_index
    }


_DIRECTIONS = ("E", "SE", "S", "SW", "W", "NW", "N", "NE")


def select_field_frames(times, event_times, cap=12):
    times = np.asarray(times, dtype=float)
    if len(times) <= cap:
        return list(range(len(times)))
    selected = set()
    for event_t in event_times:
        for offset in (0.0, 1.0, 4.0):
            index = int(np.argmin(np.abs(times - (float(event_t) + offset))))
            selected.add(index)
    for index in np.linspace(0, len(times) - 1, cap, dtype=int):
        if len(selected) >= cap:
            break
        selected.add(int(index))
    if len(selected) < cap:
        for index in np.linspace(0, len(times) - 1, cap * 3, dtype=int):
            selected.add(int(index))
            if len(selected) >= cap:
                break
    return sorted(selected)[:cap]


def _perception_row(perception, exit_ids):
    values = [
        perception.get("total", 0) / 50.0,
        perception.get("eligible_count", 0) / 50.0,
        perception.get("approaching_5", 0) / 50.0,
        perception.get("approaching_10", 0) / 50.0,
        perception.get("approaching_15", 0) / 50.0,
        perception.get("toward_count", 0) / 50.0,
        perception.get("away_count", 0) / 50.0,
        perception.get("lateral_count", 0) / 50.0,
        perception.get("stationary_count", 0) / 50.0,
        perception.get("mean_speed", 0.0) / 1.5,
        perception.get("mean_vx", 0.0) / 1.5,
        perception.get("mean_vz", 0.0) / 1.5,
        perception.get("mean_path_dir_x", 0.0),
        perception.get("mean_path_dir_z", 0.0),
        (min(max(perception.get("eta_median_s") / 60.0, 0.0), 1.0)
         if perception.get("eta_median_s") is not None else 1.0),
    ]
    values.extend(perception.get("by_target_exit_count", {}).get(exit_id, 0) / 50.0
                  for exit_id in exit_ids)
    histogram = perception.get("direction_histogram", {})
    values.extend(histogram.get(direction, 0) / 50.0 for direction in _DIRECTIONS)
    return values


def build_features(row, current_state, horizon, perceptions, last_action_times=None,
                   planned_action_times=None):
    cells = row["cells"]
    grid = cells["grid"]
    nx, nz, cell = int(grid["nx"]), int(grid["nz"]), float(grid["cell"])
    n_cells = nx * nz
    if len(current_state) != n_cells:
        raise ValueError("state does not match grid")
    exit_ids = list(cells["exit_ids"])
    sign_ids = list(cells["sign_ids"])
    sign_rows = np.asarray(cells["signs"], dtype=np.float32)
    indices = np.arange(n_cells)
    x = (float(grid["ox"]) + (indices % nx + 0.5) * cell) / float(grid["size_x"])
    z = (float(grid["oz"]) + (indices // nx + 0.5) * cell) / float(grid["size_z"])
    base = np.column_stack([
        current_state[:, -1] / 4.0,
        current_state[:, 4:7] / 1.5,
        current_state[:, :4],
        np.asarray(cells["walkable"], dtype=np.float32),
        np.asarray(cells["connect"], dtype=np.float32).reshape(n_cells, 2),
        x, z,
        np.full(n_cells, float(cells.get("time_norm", 0.0))),
        np.full(n_cells, float(cells.get("evacuated_ratio", 0.0))),
        np.full(n_cells, float(horizon) / 30.0),
    ]).astype(np.float32)
    names = [
        "density", "speed", "vx", "vz", "intent_e1", "intent_n3", "intent_s0", "intent_w2",
        "walkable", "connect_east", "connect_north", "x", "z", "time_norm",
        "evacuated_ratio", "horizon_s",
    ]
    centers = np.column_stack([
        float(grid["ox"]) + (indices % nx + 0.5) * cell,
        float(grid["oz"]) + (indices // nx + 0.5) * cell,
    ])
    sign_pos = sign_rows[:, :2]
    distances = np.linalg.norm(centers[:, None, :] - sign_pos[None, :, :], axis=2)
    weights = np.exp(-distances / 10.0)
    weights /= weights.sum(axis=1, keepdims=True).clip(min=1e-12)
    actions = np.zeros((len(sign_ids), len(exit_ids)), dtype=np.float32)
    for sign_index, target in enumerate(cells["sign_targets"]):
        if 0 <= int(target) < len(exit_ids):
            actions[sign_index, int(target)] = 1.0
    action_features = weights @ actions
    base = np.column_stack([base, action_features])
    names.extend(f"weighted_action_{exit_id}" for exit_id in exit_ids)
    local_rows = []
    for sign_index, sign_id in enumerate(sign_ids):
        target = int(cells["sign_targets"][sign_index])
        candidate = exit_ids[target] if 0 <= target < len(exit_ids) else None
        perception = perceptions.get(sign_id)
        if perception is None:
            perception = sign_perception(
                row["persons"], sign_id, sign_rows[sign_index, :2], candidate)
        local_rows.append(_perception_row(perception, exit_ids))
    local = weights @ np.asarray(local_rows, dtype=np.float32)
    base = np.column_stack([base, local])
    names.extend([
        "local_total", "eligible", "approaching5", "approaching10", "approaching15",
        "toward", "away", "lateral", "stationary", "local_speed", "local_vx", "local_vz",
        "local_path_x", "local_path_z", "eta_median",
    ])
    names.extend(f"local_target_{exit_id}" for exit_id in exit_ids)
    names.extend(f"direction_{direction}" for direction in _DIRECTIONS)
    last_action_times = last_action_times or {}
    planned_action_times = planned_action_times or {}
    current_t = float(row["t"])
    ages = []
    for sign_id in sign_ids:
        if sign_id in planned_action_times:
            changed_t = float(planned_action_times[sign_id])
            if not current_t - 1e-6 <= changed_t <= current_t + float(horizon) + 1e-6:
                raise ValueError("planned action time is outside the prediction horizon")
            ages.append((current_t - changed_t) / 120.0)
        else:
            changed_t = float(last_action_times.get(sign_id, -1.0))
            ages.append((current_t - changed_t) / 120.0
                        if 0.0 <= changed_t <= current_t + 1e-6 else 1.0)
    extra = np.column_stack([
        weights @ sign_rows[:, 2], weights @ sign_rows[:, 3],
        weights @ np.asarray(ages, dtype=np.float32),
        distances.min(axis=1) / 100.0,
    ])
    features = np.column_stack([base, extra]).astype(np.float32)
    names.extend(["sign_sin_yaw", "sign_cos_yaw", "last_action_age", "nearest_sign_distance"])
    if features.shape[1] != len(names):
        raise AssertionError("feature names do not match feature columns")
    return features, names


def _source_files(root):
    root = Path(root)
    config = json.loads((root / "config.json").read_text())
    if "families" in config:
        for family in config["families"]:
            for arm in ("static", "intervention", "first_only"):
                for path in sorted((root / family / arm).glob("seed*_rep0_t*.jsonl")):
                    yield family, arm, path, config
    else:
        for arm in ("single_c0", "multi_c0", "static_c0"):
            for path in sorted((root / arm).glob("seed*_rep0_t*.jsonl")):
                yield arm, arm, path, config


def _person_cells(persons, grid):
    nx, nz, cell = int(grid["nx"]), int(grid["nz"]), float(grid["cell"])
    result = {}
    for person in persons:
        ix = int(np.floor((float(person["x"]) - float(grid["ox"])) / cell))
        iz = int(np.floor((float(person["z"]) - float(grid["oz"])) / cell))
        if 0 <= ix < nx and 0 <= iz < nz:
            result[int(person["id"])] = iz * nx + ix
    return result


def _sampling_times(path, rows, config):
    event_path = path.with_suffix(".event.json")
    if event_path.is_file():
        document = json.loads(event_path.read_text())
        if document.get("arm") == "first_only" and "effective_events" in config:
            schedule = config["effective_events"]
            if isinstance(schedule, dict):
                schedule = [event for family_events in schedule.values() for event in family_events]
            return [float(event["effective_t"]) for event in schedule]
        if document.get("sample_times"):
            return [float(value) for value in document["sample_times"]]
    events = rows[0].get("action_events", [])
    if events:
        return [float(event.get("effective_t", event["t"])) for event in events]
    return [float(config["flip_t"])] if "flip_t" in config else []


def build_field_samples(roots, horizons=(0.5, 1.0, 2.0, 4.0, 6.0, 12.0, 30.0),
                        frame_cap=12, arms=None, seeds=None):
    if isinstance(roots, (str, Path)):
        roots = [roots]
    specs = []
    for root in roots:
        specs.extend((Path(root), *spec) for spec in _source_files(root))
    if arms is not None:
        allowed_arms = set(arms)
        specs = [spec for spec in specs if spec[2] in allowed_arms]
    if seeds is not None:
        allowed_seeds = {int(seed) for seed in seeds}
        specs = [spec for spec in specs
                 if int(spec[3].name.split("_")[0].replace("seed", "")) in allowed_seeds]
    if not specs:
        raise ValueError("no field source files")
    family_names = sorted({spec[1] for spec in specs})
    arm_names = sorted({spec[2] for spec in specs})
    family_codes = {name: index for index, name in enumerate(family_names)}
    arm_codes = {name: index for index, name in enumerate(arm_names)}
    keys = (
        "X", "current", "future", "walkable_area", "group", "responded", "no_contact",
        "horizon", "requested_horizon", "seed", "family", "arm", "event_index", "cell_index", "source", "current_t",
        "is_intervention", "responded_person_count", "no_contact_person_count",
    )
    output = {key: [] for key in keys}
    source_files = []
    feature_names = None
    group = 0
    for source_index, (root, family, arm, path, config) in enumerate(specs):
        seed = int(path.name.split("_")[0].replace("seed", ""))
        rows = load_rows(path)
        source_files.append(str(path))
        times = np.asarray([row["t"] for row in rows], dtype=float)
        events = rows[0].get("action_events", [])
        event_times = [float(event.get("effective_t", event["t"])) for event in events]
        last_action_times = {
            event["sign_id"]: float(event.get("effective_t", event["t"])) for event in events
        }
        strata = [
            response_strata(rows, event.get("effective_t", event["t"]), [event["sign_id"]],
                            event["old_target"], event["new_target"])
            for event in events
        ]
        sample_times = _sampling_times(path, rows, config)
        for current_index in select_field_frames(times, sample_times, cap=frame_cap):
            current_row = rows[current_index]
            current_t = float(current_row["t"])
            current = normalise_cells(current_row["cells"])
            current_cells = current_row["cells"]
            sign_rows = np.asarray(current_cells["signs"], dtype=np.float32)
            perceptions = {}
            for sign_index, sign_id in enumerate(current_cells["sign_ids"]):
                target = int(current_cells["sign_targets"][sign_index])
                candidate = current_cells["exit_ids"][target] if 0 <= target < len(current_cells["exit_ids"]) else None
                perceptions[sign_id] = sign_perception(
                    current_row["persons"], sign_id, sign_rows[sign_index, :2], candidate)
            active_event = -1
            no_contact_ids = set()
            for event_index, event_t in enumerate(event_times):
                if event_t < current_t - 1e-6:
                    active_event = event_index
                    no_contact_ids = set(strata[event_index]["no_contact"])
            response_indices = direct_response_indices(rows, current_index, events)
            for horizon in horizons:
                future_index = time_index(times, current_index, horizon)
                if future_index is None or crosses_event(current_t, float(times[future_index]), events):
                    continue
                future_row = rows[future_index]
                future = normalise_cells(future_row["cells"])
                actual_horizon = measured_horizon(times, current_index, future_index)
                features, names = build_features(
                    current_row, current, actual_horizon, perceptions, last_action_times)
                if feature_names is None:
                    feature_names = names
                elif feature_names != names:
                    raise ValueError("feature schema changed across sources")
                n_cells = len(current)
                person_cells = _person_cells(current_row["persons"], current_cells["grid"])
                responder_ids = {
                    person_id for person_id, response_index in response_indices.items()
                    if response_index <= future_index
                }
                responded = np.zeros(n_cells, dtype=np.float32)
                no_contact = np.zeros(n_cells, dtype=bool)
                for person_id, cell_index in person_cells.items():
                    if person_id in responder_ids:
                        responded[cell_index] = 1.0
                    if person_id in no_contact_ids:
                        no_contact[cell_index] = True
                area = (float(current_cells["grid"]["cell"]) ** 2
                        * np.asarray(current_cells["walkable"], dtype=np.float32))
                output["X"].append(features)
                output["current"].append(current)
                output["future"].append(future)
                output["walkable_area"].append(area)
                output["group"].append(np.full(n_cells, group, dtype=np.int32))
                output["responded"].append(responded)
                output["no_contact"].append(no_contact)
                output["horizon"].append(np.full(n_cells, actual_horizon, dtype=np.float32))
                output["requested_horizon"].append(np.full(n_cells, float(horizon), dtype=np.float32))
                output["seed"].append(np.full(n_cells, seed, dtype=np.int16))
                output["family"].append(np.full(n_cells, family_codes[family], dtype=np.int16))
                output["arm"].append(np.full(n_cells, arm_codes[arm], dtype=np.int16))
                output["event_index"].append(np.full(n_cells, active_event, dtype=np.int16))
                output["cell_index"].append(np.arange(n_cells, dtype=np.int32))
                output["source"].append(np.full(n_cells, source_index, dtype=np.int32))
                output["current_t"].append(np.full(n_cells, current_t, dtype=np.float32))
                output["is_intervention"].append(np.full(n_cells, bool(events), dtype=bool))
                output["responded_person_count"].append(np.full(n_cells, len(responder_ids), dtype=np.int32))
                output["no_contact_person_count"].append(np.full(n_cells, len(no_contact_ids), dtype=np.int32))
                group += 1
    result = {key: np.concatenate(value) for key, value in output.items()}
    result.update({
        "feature_names": feature_names, "family_names": family_names,
        "arm_names": arm_names, "source_files": source_files,
    })
    return result


def source_fingerprint(roots):
    files = set()
    for root in roots:
        root = Path(root).resolve()
        files.add(root / "config.json")
        for _, _, path, _ in _source_files(root):
            files.add(path)
            files.add(path.with_suffix(".npz"))
            event_path = path.with_suffix(".event.json")
            if event_path.is_file():
                files.add(event_path)
    entries = []
    for path in sorted(files, key=lambda value: str(value)):
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(8 * 1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
        entries.append({"path": str(path), "size": path.stat().st_size,
                        "sha256": digest.hexdigest()})
    payload = json.dumps(entries, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return {"sha256": hashlib.sha256(payload).hexdigest(), "files": entries}
