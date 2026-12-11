import json
from pathlib import Path

import numpy as np

from station_rl.sign_perception import sign_perception
from station_rl.sign_response import load_rows

EXITS = ["exit_e1", "exit_n3", "exit_s0", "exit_w2"]
CLASS_TO_INDEX = {"__none__": 0, **{exit_id: i + 1 for i, exit_id in enumerate(EXITS)}, "__evac__": 5}
FEATURE_NAMES = [
    "rel_x", "rel_z", "vx", "vz", "path_dir_x", "path_dir_z",
    "target_e1", "target_n3", "target_s0", "target_w2", "target_none",
    "sign_state", "guidance_count", "cooldown", "compliant", "queued", "fallback",
    "distance", "readable", "sign_los", "last_read_age", "last_change_age",
    "nav_rel_x", "nav_rel_z", "old_e1", "old_n3", "old_s0", "old_w2",
    "new_e1", "new_n3", "new_s0", "new_w2", "action_age", "prediction_horizon", "has_intervention", "time_norm",
    "local_total", "eligible", "approaching15", "toward", "away", "lateral",
    "local_speed", "local_vx", "local_vz", "local_path_x", "local_path_z", "eta_median",
]


def seed_split(seed) -> str:
    if seed < 6:
        return "train"
    if seed == 6:
        return "val"
    return "test"


def class_index(target) -> int:
    return CLASS_TO_INDEX[target or "__none__"]


def time_index(times, current_index, horizon, tolerance=0.11):
    target = float(times[current_index]) + float(horizon)
    for index in range(current_index + 1, len(times)):
        if abs(float(times[index]) - target) <= tolerance:
            return index
        if times[index] > target + tolerance:
            break
    return None


def select_frame_indices(n, cap=24):
    if n <= cap:
        return list(range(n))
    return sorted(set(np.linspace(0, n - 1, cap, dtype=int).tolist()))


def select_persons(persons, cap=80, sign_id="sign_19"):
    groups = [[], []]
    for person in persons:
        groups[int(sign_id not in person.get("readable_sign_ids", []))].append(person)
    selected = []
    for group in groups:
        if not group:
            continue
        group = sorted(group, key=lambda person: person["id"])
        indices = np.linspace(0, len(group) - 1, min(cap, len(group)), dtype=int)
        selected.extend(group[index] for index in sorted(set(indices.tolist())))
    quotas = [cap // 2, cap - cap // 2]
    balanced = []
    for group, quota in zip(groups, quotas):
        group = sorted(group, key=lambda person: person["id"])
        indices = np.linspace(0, len(group) - 1, min(quota, len(group)), dtype=int) if group else np.array([], dtype=int)
        balanced.extend(group[index] for index in sorted(set(indices.tolist())))
    if len(balanced) < cap:
        remaining = [person for person in persons if person not in balanced]
        balanced.extend(remaining[:cap - len(balanced)])
    return balanced


def _target_onehot(target):
    return [float(target == exit_id) for exit_id in EXITS] + [float(not target)]


def _exit_onehot(target):
    return [float(target == exit_id) for exit_id in EXITS]


def is_direct_response(current_target, future_target, last_read_sign_id, event) -> bool:
    return (
        event["old_target"] != event["new_target"]
        and current_target == event["old_target"]
        and future_target == event["new_target"]
        and last_read_sign_id == event["sign_id"]
    )


def switch_label(current_target, future_target) -> bool:
    return future_target != current_target and future_target != "__evac__"


def feature_vector(person, sign_id, sign_pos, event, current_t, horizon, perception) -> list[float]:
    dx = float(sign_pos[0]) - float(person["x"])
    dz = float(sign_pos[1]) - float(person["z"])
    last_read = float(person.get("last_sign_read_sim_time", -1.0))
    last_change = float(person.get("last_destination_change_sim_time", -1.0))
    return [
        dx / 25.0, dz / 25.0, float(person["vx"]) / 1.5, float(person["vz"]) / 1.5,
        float(person.get("path_dir_x", 0.0)), float(person.get("path_dir_z", 0.0)),
        *_target_onehot(person["target_exit"]), float(person.get("sign_state", 0)) / 3.0,
        float(person.get("guidance_count", 0)) / 3.0, float(person.get("cooldown_remaining", 0.0)) / 6.0,
        float(person.get("sign_compliant", True)), float(person.get("is_queued", False)),
        float(person.get("target_is_fallback", False)), np.hypot(dx, dz) / 25.0,
        float(sign_id in person.get("readable_sign_ids", [])), float(person.get("sign_los", False)),
        (current_t - last_read) / 30.0 if last_read >= 0 else 1.0,
        (current_t - last_change) / 30.0 if last_change >= 0 else 1.0,
        (float(person.get("nav_target_x", person["x"])) - float(person["x"])) / 50.0,
        (float(person.get("nav_target_z", person["z"])) - float(person["z"])) / 50.0,
        *_exit_onehot(event["old_target"]), *_exit_onehot(event["new_target"]),
        float(current_t - float(event["t"])) / 30.0, float(horizon) / 30.0, float(event["old_target"] != event["new_target"]),
        current_t / 120.0,
        float(perception["total"]) / 50.0, float(perception["eligible_count"]) / 50.0,
        float(perception["approaching_15"]) / 50.0, float(perception["toward_count"]) / 50.0,
        float(perception["away_count"]) / 50.0, float(perception["lateral_count"]) / 50.0,
        float(perception["mean_speed"]) / 1.5, float(perception["mean_vx"]) / 1.5,
        float(perception["mean_vz"]) / 1.5, float(perception["mean_path_dir_x"]),
        float(perception["mean_path_dir_z"]),
        float(perception["eta_median_s"]) / 60.0 if perception["eta_median_s"] is not None else 1.0,
    ]


def build_samples(root, horizons=(0.5, 1.0, 2.0, 4.0, 6.0, 12.0, 30.0)) -> dict:
    root = Path(root)
    config = json.loads((root / "config.json").read_text())
    layout = json.loads(Path(config["layout"]).read_text())
    sign_positions = {sign["id"]: sign["pos"] for sign in layout["signs"]}
    output = {key: [] for key in ("X", "destination", "switch", "group", "arm", "responded", "horizon", "sign_id", "current_target")}
    for arm in ("single_c0", "multi_c0", "static_c0"):
        for path in sorted((root / arm).glob("seed*_rep0_t120.jsonl")):
            seed = int(path.name.split("_")[0].replace("seed", ""))
            rows = load_rows(path)
            times = np.array([row["t"] for row in rows])
            for current_index in select_frame_indices(len(rows)):
                current = rows[current_index]
                events = current["action_events"] or [{"t": 20.0, "sign_id": "sign_19", "old_target": "exit_s0", "new_target": "exit_s0"}]
                for event in events:
                    sign_id = event["sign_id"]
                    perception = sign_perception(current["persons"], sign_id, sign_positions[sign_id], event["new_target"])
                    selected = select_persons(current["persons"], sign_id=sign_id)
                    for person in selected:
                        for horizon in horizons:
                            future_index = time_index(times, current_index, horizon)
                            if future_index is None:
                                continue
                            future = {person["id"]: person for person in rows[future_index]["persons"]}
                            future_person = future.get(person["id"])
                            target = future_person["target_exit"] if future_person is not None else "__evac__"
                            output["X"].append(feature_vector(person, sign_id, sign_positions[sign_id], event, float(current["t"]), float(horizon), perception))
                            output["destination"].append(class_index(target))
                            output["switch"].append(float(switch_label(person["target_exit"], target)))
                            output["group"].append(seed)
                            output["arm"].append(arm)
                            output["responded"].append(float(is_direct_response(person["target_exit"], target, future_person.get("last_read_sign_id", "") if future_person is not None else "", event)))
                            output["horizon"].append(float(horizon))
                            output["sign_id"].append(sign_id)
                            output["current_target"].append(class_index(person["target_exit"]))
    return {
        "X": np.asarray(output["X"], dtype=np.float32),
        "destination": np.asarray(output["destination"], dtype=np.int64),
        "switch": np.asarray(output["switch"], dtype=np.float32),
        "group": np.asarray(output["group"], dtype=np.int64),
        "arm": np.asarray(output["arm"]),
        "responded": np.asarray(output["responded"], dtype=bool),
        "horizon": np.asarray(output["horizon"], dtype=np.float32),
        "sign_id": np.asarray(output["sign_id"]),
        "current_target": np.asarray(output["current_target"], dtype=np.int64),
        "feature_names": FEATURE_NAMES,
    }
