import hashlib
import json
import math
from pathlib import Path

import numpy as np

from station_rl.intervention_events import response_strata
from station_rl.sign_response import load_rows


def _cell_index(person, grid):
    ix = int(math.floor((float(person["x"]) - grid["ox"]) / grid["cell"]))
    iz = int(math.floor((float(person["z"]) - grid["oz"]) / grid["cell"]))
    if 0 <= ix < grid["nx"] and 0 <= iz < grid["nz"]:
        return iz * grid["nx"] + ix
    return -1


def unassigned_fraction(persons, grid):
    cells = grid["nx"] * grid["nz"]
    total = np.zeros(cells, dtype=np.float32)
    unassigned = np.zeros(cells, dtype=np.float32)
    for person in persons:
        cell = _cell_index(person, grid)
        if cell < 0:
            continue
        total[cell] += 1.0
        unassigned[cell] += float(not person.get("target_exit", ""))
    return np.divide(unassigned, total, out=np.zeros_like(unassigned), where=total > 0.0)


def _sign_geometry(current, actions):
    cells = current.get("cells")
    if cells is not None:
        return (list(cells["exit_ids"]), list(cells["sign_ids"]),
                np.asarray(cells["signs"], dtype=np.float32)[:, :2],
                list(cells["sign_targets"]))
    exit_ids = list(dict.fromkeys(
        target for action in actions for target in [action["old_target"], action["new_target"]]))
    return (exit_ids, [action["sign_id"] for action in actions],
            np.asarray([action["pos"] for action in actions], dtype=np.float32),
            [0] * len(actions))


def _nearest_readable_sign(person, sign_ids, sign_positions, sign_targets):
    readable = set(person.get("readable_sign_ids", []))
    candidates = []
    for index, sign_id in enumerate(sign_ids):
        if sign_id not in readable or sign_targets[index] < 0:
            continue
        distance = math.hypot(float(sign_positions[index, 0]) - float(person["x"]),
                              float(sign_positions[index, 1]) - float(person["z"]))
        if distance <= 10.0 + 1e-6:
            candidates.append((distance, sign_id))
    return min(candidates)[1] if candidates else None


def responder_labels(rows, current_index, future_index, sign_id, old_exit, new_exit,
                     sign_pos, grid):
    action = {"sign_id": sign_id, "old_target": old_exit, "new_target": new_exit,
              "effective_t": float(rows[current_index]["t"]), "pos": sign_pos}
    result = multi_action_labels(rows, current_index, future_index, [action], grid)
    for name in ["readable", "same_target", "cooldown_blocked", "guidance_blocked",
                 "noncompliant", "queued"]:
        result[name] = np.zeros(grid["nx"] * grid["nz"], dtype=np.float32)
    for person in rows[current_index]["persons"]:
        cell = _cell_index(person, grid)
        if cell < 0:
            continue
        distance = math.hypot(float(sign_pos[0]) - float(person["x"]),
                              float(sign_pos[1]) - float(person["z"]))
        if sign_id not in person.get("readable_sign_ids", []) or distance > 10.0 + 1e-6:
            continue
        result["readable"][cell] += 1.0
        result["same_target"][cell] += float(person["target_exit"] == new_exit)
        result["cooldown_blocked"][cell] += float(person.get("cooldown_remaining", 0.0) > 0.0)
        result["guidance_blocked"][cell] += float(
            person.get("guidance_count", 0) >= 3 and bool(person.get("target_exit", "")))
        result["noncompliant"][cell] += float(not person.get("sign_compliant", True))
        result["queued"][cell] += float(person.get("is_queued", False))
    return result


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _legacy_responder_labels(rows, current_index, future_index, sign_id, old_exit, new_exit,
                             sign_pos, grid):
    current = rows[current_index]
    strata = response_strata(rows[:future_index + 1], float(current["t"]), [sign_id], old_exit, new_exit)
    late_ids = set(strata["late_contact_responded"])
    early_ids = set(strata["responded"]) - late_ids
    cells = grid["nx"] * grid["nz"]
    result = {name: np.zeros(cells, dtype=np.float32)
              for name in ["eligible", "early", "late", "readable", "same_target",
                           "cooldown_blocked", "guidance_blocked", "noncompliant", "queued"]}
    sx, sz = float(sign_pos[0]), float(sign_pos[1])
    for person in current["persons"]:
        cell = _cell_index(person, grid)
        if cell < 0:
            continue
        distance = math.hypot(sx - float(person["x"]), sz - float(person["z"]))
        readable = sign_id in person.get("readable_sign_ids", []) and distance <= 10.0 + 1e-6
        if readable:
            result["readable"][cell] += 1
            result["same_target"][cell] += int(person["target_exit"] == new_exit)
        eligible = False
        if readable and person["target_exit"] == old_exit:
            result["cooldown_blocked"][cell] += int(person.get("cooldown_remaining", 0.0) > 0.0)
            result["guidance_blocked"][cell] += int(person.get("guidance_count", 0) >= 3)
            result["noncompliant"][cell] += int(not person.get("sign_compliant", True))
            result["queued"][cell] += int(person.get("is_queued", False))
            eligible = (person.get("cooldown_remaining", 0.0) <= 0.0
                        and person.get("guidance_count", 0) < 3
                        and person.get("sign_compliant", True)
                        and not person.get("is_queued", False))
        result["eligible"][cell] += int(eligible)
        person_id = int(person["id"])
        result["early"][cell] += int(person_id in early_ids)
        result["late"][cell] += int(person_id in late_ids)
    if np.any(result["early"] > result["eligible"] + 1e-6):
        raise ValueError("early responders exceed at-flip eligible people")
    return result


def _legacy_multi_action_labels(rows, current_index, future_index, actions, grid):
    current = rows[current_index]
    cells = grid["nx"] * grid["nz"]
    result = {name: np.zeros((cells, len(actions)), dtype=np.float32)
              for name in ["eligible_set", "early_set", "late_set"]}
    for person in current["persons"]:
        cell = _cell_index(person, grid)
        if cell < 0:
            continue
        candidates = []
        for action_index, action in enumerate(actions):
            sx, sz = float(action["pos"][0]), float(action["pos"][1])
            distance = math.hypot(sx - float(person["x"]), sz - float(person["z"]))
            eligible = (person["target_exit"] == action["old_target"]
                        and action["sign_id"] in person.get("readable_sign_ids", [])
                        and distance <= 10.0 + 1e-6
                        and person["target_exit"] != action["new_target"]
                        and person.get("guidance_count", 0) < 3
                        and not person.get("is_queued", False))
            if eligible:
                candidates.append((float(action.get("effective_t", action.get("t", 0.0))),
                                   distance, action["sign_id"], action_index))
        if candidates:
            _, _, _, selected = min(candidates)
            result["eligible_set"][cell, selected] += 1
    for action_index, action in enumerate(actions):
        effective_t = float(action.get("effective_t", action.get("t", 0.0)))
        strata = response_strata(rows[:future_index + 1], effective_t, [action["sign_id"]],
                                 action["old_target"], action["new_target"])
        late_ids = set(strata["late_contact_responded"])
        early_ids = set(strata["responded"]) - late_ids
        for person in current["persons"]:
            cell = _cell_index(person, grid)
            if cell < 0:
                continue
            person_id = int(person["id"])
            result["early_set"][cell, action_index] += int(person_id in early_ids)
            result["late_set"][cell, action_index] += int(person_id in late_ids)
    if np.any(result["early_set"] > result["eligible_set"] + 1e-6):
        raise ValueError("multi-action early responders exceed eligible people")
    result["eligible"] = result["eligible_set"].sum(axis=1)
    result["early"] = result["early_set"].sum(axis=1)
    result["late"] = result["late_set"].sum(axis=1)
    return result


def _action_labels_for_group(data, group, rows, current_index, future_index, source_eligible=False):
    current = rows[current_index]
    action_indices = np.flatnonzero(data["group_action_mask"][group])
    grid = {
        "nx": int(data["group_grid_nx"][group]),
        "nz": int(data["group_grid_nz"][group]),
        "cell": float(data["group_grid_cell"][group]),
        "ox": float(data["group_grid_ox"][group]),
        "oz": float(data["group_grid_oz"][group]),
    }
    actions = []
    for action_index in action_indices:
        sign_index = int(data["group_action_sign_index"][group, action_index])
        old_index = int(data["group_action_old_target"][group, action_index])
        new_index = int(data["group_action_new_target"][group, action_index])
        actions.append({
            "sign_id": current["cells"]["sign_ids"][sign_index],
            "old_target": current["cells"]["exit_ids"][old_index],
            "new_target": current["cells"]["exit_ids"][new_index],
            "effective_t": float(data["group_action_effective_t"][group, action_index]),
            "pos": data[f"group_signs_{group}"][sign_index, :2],
        })
    if len(actions) == 1:
        action = actions[0]
        label_function = responder_labels if source_eligible else _legacy_responder_labels
        labels = label_function(
            rows, current_index, future_index, action["sign_id"], action["old_target"],
            action["new_target"], action["pos"], grid)
        labels["eligible_set"] = labels["eligible"][:, None]
    else:
        label_function = multi_action_labels if source_eligible else _legacy_multi_action_labels
        labels = label_function(rows, current_index, future_index, actions, grid)
        for name in ["readable", "same_target", "cooldown_blocked",
                     "guidance_blocked", "noncompliant", "queued"]:
            labels[name] = np.zeros(grid["nx"] * grid["nz"], dtype=np.float32)
    return labels


def augment_response_cache(base_path, out):
    base_path, out = Path(base_path), Path(out)
    if out.exists():
        raise FileExistsError(out)
    with np.load(base_path, allow_pickle=False) as raw:
        data = {key: raw[key] for key in raw.files}
    groups = len(data["group_current_t"])
    result = dict(data)
    result["group_response_mask"] = np.zeros(groups, dtype=bool)
    multi_action_excluded = 0
    active_by_source = {}
    for group in range(groups):
        cells = int(data["group_grid_nx"][group] * data["group_grid_nz"][group])
        for name in ["eligible", "early", "late"]:
            result[f"group_responder_{name}_{group}"] = np.zeros(cells, dtype=np.float32)
        result[f"group_action_eligible_set_{group}"] = np.zeros(
            (cells, int(data["group_action_mask"].shape[1])), dtype=np.float32)
        active = bool(data["group_action_mask"][group].any()
                      and float(data["group_requested_horizon"][group]) <= 2.0 + 1e-6
                      and np.all(np.abs(data["group_action_relative_t"][group][
                          data["group_action_mask"][group]]) <= 1e-6))
        if not active:
            continue
        result["group_response_mask"][group] = True
        source = int(data["group_source"][group])
        active_by_source.setdefault(source, []).append(group)
    for source, source_groups in sorted(active_by_source.items()):
        path = str(data["source_files"][source])
        rows = load_rows(path)
        times = np.asarray([float(row["t"]) for row in rows])
        for group in source_groups:
            current_t = float(data["group_current_t"][group])
            future_t = float(data["group_future_t"][group])
            current_index = int(np.argmin(np.abs(times - current_t)))
            future_index = int(np.argmin(np.abs(times - future_t)))
            if (abs(times[current_index] - current_t) > 1e-4
                    or abs(times[future_index] - future_t) > 1e-4):
                raise ValueError("response group does not match raw frame times")
            current = rows[current_index]
            action_index = int(np.flatnonzero(data["group_action_mask"][group])[0])
            sign_index = int(data["group_action_sign_index"][group, action_index])
            old_index = int(data["group_action_old_target"][group, action_index])
            new_index = int(data["group_action_new_target"][group, action_index])
            sign_id = current["cells"]["sign_ids"][sign_index]
            old_exit = current["cells"]["exit_ids"][old_index]
            new_exit = current["cells"]["exit_ids"][new_index]
            labels = _action_labels_for_group(data, group, rows, current_index, future_index)
            old_count = (data[f"group_current_{group}"][:, old_index]
                         * data[f"group_current_{group}"][:, -1]
                         * data[f"group_area_{group}"])
            if np.any(labels["early"] > old_count + 0.05):
                raise ValueError("early responders exceed current old-exit cell count")
            for name, values in labels.items():
                if name != "eligible_set":
                    result[f"group_responder_{name}_{group}"] = values
            result[f"group_action_eligible_set_{group}"] = labels["eligible_set"]
    for key, value in data.items():
        assert np.array_equal(result[key], value)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **result)
    metadata_path = base_path.with_suffix(".meta.json")
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    metadata.update({
        "schema": "regional_field_response_v1",
        "base_cache": str(base_path), "base_cache_sha256": _sha256(base_path),
        "response_groups": int(result["group_response_mask"].sum()),
        "multi_action_groups_excluded": multi_action_excluded,
        "response_horizons": [0.5, 1.0, 2.0],
        "response_interpolated": False,
        "early_late_separate": True,
        "response_source_files": [str(data["source_files"][source])
                                  for source in sorted(active_by_source)],
    })
    out.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return result


def augment_eligible_cache(base_path, out):
    base_path, out = Path(base_path), Path(out)
    if out.exists():
        raise FileExistsError(out)
    with np.load(base_path, allow_pickle=False) as raw:
        data = {key: raw[key] for key in raw.files}
    result = dict(data)
    groups = len(data["group_current_t"])
    names = ["eligible", "readable", "same_target", "cooldown_blocked",
             "guidance_blocked", "noncompliant", "queued"]
    for group in range(groups):
        cells = int(data["group_grid_nx"][group] * data["group_grid_nz"][group])
        for name in names:
            result[f"group_action_{name}_{group}"] = np.zeros(cells, dtype=np.float32)
        result[f"group_action_eligible_set_{group}"] = np.zeros(
            (cells, int(data["group_action_mask"].shape[1])), dtype=np.float32)
    active_by_source = {}
    for group in np.flatnonzero(data["group_response_mask"]):
        active_by_source.setdefault(int(data["group_source"][group]), []).append(int(group))
    for source, source_groups in sorted(active_by_source.items()):
        rows = load_rows(str(data["source_files"][source]))
        times = np.asarray([float(row["t"]) for row in rows])
        for group in source_groups:
            current_t = float(data["group_current_t"][group])
            future_t = float(data["group_future_t"][group])
            current_index = int(np.argmin(np.abs(times - current_t)))
            future_index = int(np.argmin(np.abs(times - future_t)))
            current = rows[current_index]
            action_index = int(np.flatnonzero(data["group_action_mask"][group])[0])
            sign_index = int(data["group_action_sign_index"][group, action_index])
            old_index = int(data["group_action_old_target"][group, action_index])
            new_index = int(data["group_action_new_target"][group, action_index])
            labels = _action_labels_for_group(data, group, rows, current_index, future_index)
            for name in names:
                result[f"group_action_{name}_{group}"] = labels[name]
            result[f"group_action_eligible_set_{group}"] = labels["eligible_set"]
            for name in ["eligible", "early", "late"]:
                assert np.array_equal(labels[name], data[f"group_responder_{name}_{group}"])
    input_keys = list(map(str, data["input_keys"]))
    input_keys.extend(f"group_action_{name}_*" for name in names)
    input_keys.append("group_action_eligible_set_*")
    result["input_keys"] = np.asarray(list(dict.fromkeys(input_keys)))
    label_keys = list(map(str, data.get("label_keys", np.asarray([]))))
    label_keys.extend(["group_responder_early_*", "group_responder_late_*"])
    result["label_keys"] = np.asarray(list(dict.fromkeys(label_keys)))
    for key, value in data.items():
        if key not in {"input_keys", "label_keys"}:
            assert np.array_equal(result[key], value)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **result)
    metadata = json.loads(base_path.with_suffix(".meta.json").read_text())
    metadata.update({
        "schema": "regional_field_eligible_v1",
        "base_response_cache": str(base_path),
        "base_response_cache_sha256": _sha256(base_path),
        "current_eligibility_inputs": names,
        "future_responder_labels": ["early", "late"],
        "eligibility_interpolated": False,
    })
    out.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return result


def augment_source_eligible_cache(base_path, out):
    base_path, out = Path(base_path), Path(out)
    if out.exists():
        raise FileExistsError(out)
    with np.load(base_path, allow_pickle=False) as raw:
        data = {key: raw[key] for key in raw.files}
    groups = len(data["group_current_t"])
    result = dict(data)
    result["group_response_mask"] = np.zeros(groups, dtype=bool)
    names = ["eligible", "readable", "same_target", "cooldown_blocked",
             "guidance_blocked", "noncompliant", "queued"]
    groups_by_source = {}
    for group in range(groups):
        cells = int(data["group_grid_nx"][group] * data["group_grid_nz"][group])
        actions = int(data["group_action_mask"].shape[1])
        exits = int(data["group_exit_count"][group])
        for name in ["eligible", "early", "late"]:
            result[f"group_responder_{name}_{group}"] = np.zeros(cells, dtype=np.float32)
        for name in names:
            result[f"group_action_{name}_{group}"] = np.zeros(cells, dtype=np.float32)
        result[f"group_action_eligible_set_{group}"] = np.zeros((cells, actions), dtype=np.float32)
        for name in ["eligible_source", "early_source"]:
            result[f"group_action_{name}_{group}"] = np.zeros((cells, actions, exits), dtype=np.float32)
        for name in ["eligible_unassigned", "early_unassigned"]:
            result[f"group_action_{name}_{group}"] = np.zeros((cells, actions), dtype=np.float32)
        groups_by_source.setdefault(int(data["group_source"][group]), []).append(group)
    for source, source_groups in sorted(groups_by_source.items()):
        rows = load_rows(str(data["source_files"][source]))
        times = np.asarray([float(row["t"]) for row in rows])
        for group in source_groups:
            current_index = int(np.argmin(np.abs(times - float(data["group_current_t"][group]))))
            future_index = int(np.argmin(np.abs(times - float(data["group_future_t"][group]))))
            if (abs(times[current_index] - float(data["group_current_t"][group])) > 1e-4
                    or abs(times[future_index] - float(data["group_future_t"][group])) > 1e-4):
                raise ValueError("source response group does not match raw frame times")
            grid = {"nx": int(data["group_grid_nx"][group]), "nz": int(data["group_grid_nz"][group]),
                    "cell": float(data["group_grid_cell"][group]),
                    "ox": float(data["group_grid_ox"][group]), "oz": float(data["group_grid_oz"][group])}
            result[f"group_current_unassigned_{group}"] = unassigned_fraction(
                rows[current_index]["persons"], grid)
            result[f"group_future_unassigned_{group}"] = unassigned_fraction(
                rows[future_index]["persons"], grid)
            active = bool(data["group_action_mask"][group].any()
                          and np.all(np.abs(data["group_action_relative_t"][group][
                              data["group_action_mask"][group]]) <= 1e-6))
            if not active:
                continue
            labels = _action_labels_for_group(
                data, group, rows, current_index, future_index, source_eligible=True)
            for name in names:
                result[f"group_action_{name}_{group}"] = labels[name]
            for name in ["eligible_set", "eligible_source", "eligible_unassigned"]:
                result[f"group_action_{name}_{group}"] = labels[name]
            for name in ["eligible", "early", "late"]:
                result[f"group_responder_{name}_{group}"] = labels[name]
            for name in ["early_source", "early_unassigned"]:
                result[f"group_action_{name}_{group}"] = labels[name]
            result["group_response_mask"][group] = bool(
                float(data["group_requested_horizon"][group]) <= 2.0 + 1e-6)
    input_keys = list(map(str, data["input_keys"]))
    input_keys.extend(["group_action_eligible_source_*", "group_action_eligible_unassigned_*",
                       "group_current_unassigned_*"])
    result["input_keys"] = np.asarray(list(dict.fromkeys(input_keys)))
    label_keys = list(map(str, data.get("label_keys", np.asarray([]))))
    label_keys.extend(["group_responder_early_*", "group_responder_late_*",
                       "group_action_early_source_*", "group_action_early_unassigned_*",
                       "group_future_unassigned_*"])
    result["label_keys"] = np.asarray(list(dict.fromkeys(label_keys)))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **result)
    metadata = json.loads(base_path.with_suffix(".meta.json").read_text()) if base_path.with_suffix(".meta.json").is_file() else {}
    metadata.update({"schema": "regional_field_source_eligible_v1",
                     "base_cache": str(base_path), "base_cache_sha256": _sha256(base_path),
                     "response_groups": int(result["group_response_mask"].sum()),
                     "eligible_source_semantics": "nearest readable sign; every source exit plus unassigned",
                     "source_response_interpolated": False})
    out.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return result


def multi_action_labels(rows, current_index, future_index, actions, grid):
    current = rows[current_index]
    cells = grid["nx"] * grid["nz"]
    actions = list(actions)
    exit_ids, sign_ids, sign_positions, sign_targets = _sign_geometry(current, actions)
    action_by_sign = {action["sign_id"]: index for index, action in enumerate(actions)}
    result = {name: np.zeros((cells, len(actions)), dtype=np.float32)
              for name in ["eligible_set", "early_set", "late_set",
                           "eligible_unassigned", "early_unassigned"]}
    result.update({name: np.zeros((cells, len(actions), len(exit_ids)), dtype=np.float32)
                   for name in ["eligible_source", "early_source"]})
    for person in current["persons"]:
        cell = _cell_index(person, grid)
        if cell < 0:
            continue
        nearest = _nearest_readable_sign(person, sign_ids, sign_positions, sign_targets)
        if nearest not in action_by_sign:
            continue
        action_index = action_by_sign[nearest]
        action = actions[action_index]
        target = person.get("target_exit", "")
        can_follow = person.get("guidance_count", 0) < 3 or not target
        eligible = (target != action["new_target"] and can_follow
                    and person.get("cooldown_remaining", 0.0) <= 0.0
                    and person.get("sign_compliant", True)
                    and not person.get("is_queued", False))
        if not eligible:
            continue
        result["eligible_set"][cell, action_index] += 1.0
        if target:
            result["eligible_source"][cell, action_index, exit_ids.index(target)] += 1.0
        else:
            result["eligible_unassigned"][cell, action_index] += 1.0
    for action_index, action in enumerate(actions):
        effective_t = float(action.get("effective_t", action.get("t", 0.0)))
        strata = response_strata(
            rows[:future_index + 1], effective_t, [action["sign_id"]],
            action["old_target"], action["new_target"], any_source=True)
        late_ids = set(strata["late_contact_responded"])
        early_ids = set(strata["responded"]) - late_ids
        for person in current["persons"]:
            cell = _cell_index(person, grid)
            if cell < 0:
                continue
            person_id = int(person["id"])
            early = person_id in early_ids
            result["early_set"][cell, action_index] += float(early)
            result["late_set"][cell, action_index] += float(person_id in late_ids)
            if early:
                target = person.get("target_exit", "")
                if target:
                    result["early_source"][cell, action_index, exit_ids.index(target)] += 1.0
                else:
                    result["early_unassigned"][cell, action_index] += 1.0
    if np.any(result["early_set"] > result["eligible_set"] + 1e-6):
        raise ValueError("multi-action early responders exceed eligible people")
    result["eligible"] = result["eligible_set"].sum(axis=1)
    result["early"] = result["early_set"].sum(axis=1)
    result["late"] = result["late_set"].sum(axis=1)
    return result
