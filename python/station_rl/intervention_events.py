import json
import math
from pathlib import Path

import numpy as np

SNAPSHOT_CELL_FIELDS = {"sign_ids", "sign_targets", "exit_ids", "evacuated_ratio"}
PERSON_COLUMNS = 8


def load_rows(path) -> list[dict]:
    """读取并校验干预记录器 JSONL(轻量牌面快照 + 逐人状态)。"""
    lines = Path(path).read_text().splitlines(keepends=True)
    rows = []
    previous_t = -math.inf
    for i, line in enumerate(lines):
        if not line.strip():
            if i == len(lines) - 1:
                break
            raise ValueError(f"empty row at line {i + 1} in {path}")
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            if i == len(lines) - 1 and not line.endswith(("\n", "\r")):
                break
            raise ValueError(f"invalid JSON at line {i + 1} in {path}") from exc
        if not {"t", "cells", "persons"}.issubset(row):
            raise ValueError(f"missing response fields at line {i + 1} in {path}")
        missing = SNAPSHOT_CELL_FIELDS - set(row["cells"])
        if missing:
            raise ValueError(f"missing snapshot fields {sorted(missing)} at line {i + 1} in {path}")
        for person in row["persons"]:
            if isinstance(person, dict):
                validate_v2_person(person)
            elif len(person) != PERSON_COLUMNS:
                raise ValueError(f"person columns must be {PERSON_COLUMNS} at line {i + 1} in {path}")
        t = float(row["t"])
        if not math.isfinite(t) or t <= previous_t:
            raise ValueError(f"row times must be strictly increasing at line {i + 1} in {path}")
        previous_t = t
        rows.append(row)
    if not rows:
        raise ValueError(f"no valid response rows in {path}")
    return rows


def paired_prefix_equal(a, b, flip_t, ignore_person_keys=None) -> bool:
    ignored = set(ignore_person_keys or ())
    a_prefix = [row for row in a if float(row["t"]) < flip_t]
    b_prefix = [row for row in b if float(row["t"]) < flip_t]

    def physical(rows):
        result = []
        for row in rows:
            persons = [{k: v for k, v in p.items() if k not in ignored} if isinstance(p, dict) else p
                       for p in row["persons"]]
            result.append({"t": row["t"], "cells": row["cells"], "persons": persons})
        return result
    return len(a_prefix) == len(b_prefix) and physical(a_prefix) == physical(b_prefix)


def repro_rows_equal(a, b, flip_t, allowed_sign_indices=None) -> bool:
    if len(a) != len(b):
        return False
    for older, newer in zip(a, b):
        if older["t"] != newer["t"]:
            return False
        if float(older["t"]) == float(flip_t):
            cells_a = {k: v for k, v in older["cells"].items() if k != "sign_targets"}
            cells_b = {k: v for k, v in newer["cells"].items() if k != "sign_targets"}
            if allowed_sign_indices is not None:
                allowed = set(allowed_sign_indices)
                targets_a = older["cells"]["sign_targets"]
                targets_b = newer["cells"]["sign_targets"]
                if any(i not in allowed and targets_a[i] != targets_b[i] for i in range(len(targets_a))):
                    return False
            if cells_a != cells_b or older["persons"] != newer["persons"]:
                return False
        elif older != newer:
            return False
    return True


def action_protocol_matches(static_npz, flip_npz, flip_macro=10, sign_index=None, sign_indices=None) -> bool:
    if sign_indices is None:
        sign_indices = (6,) if sign_index is None else (sign_index,)
    allowed = set(sign_indices)
    with np.load(static_npz, allow_pickle=True) as static, np.load(flip_npz, allow_pickle=True) as flip:
        a, b = static["actions"], flip["actions"]
        static_length = int(static["length"][0]) if "length" in static else a.shape[1]
        flip_length = int(flip["length"][0]) if "length" in flip else b.shape[1]
    if a.ndim != 3 or b.ndim != 3 or a.shape[0] != b.shape[0] or a.shape[2] != b.shape[2]:
        return False
    if static_length <= flip_macro or flip_length <= flip_macro:
        return False
    if not np.array_equal(a[:, :flip_macro], b[:, :flip_macro]):
        return False
    differences = []
    for macro in range(flip_macro, max(static_length, flip_length)):
        a_action = a[:, min(macro, static_length - 1)]
        b_action = b[:, min(macro, flip_length - 1)]
        differences.extend(np.argwhere(a_action != b_action))
    return bool(len(differences) and np.all(np.isin(np.asarray(differences)[:, 1], list(allowed))))


def assert_valid_pair(repro_identical, prefix_equal, seed) -> None:
    if not repro_identical or not prefix_equal:
        raise ValueError(f"seed {seed}: invalid pair (repro={repro_identical}, prefix={prefix_equal})")


def sampling_interval(t, flip_t) -> float:
    event_times = flip_t if isinstance(flip_t, (list, tuple)) else [flip_t]
    intervals = []
    for event_t in event_times:
        elapsed = float(t) - float(event_t)
        if elapsed < 0.0:
            intervals.append(0.5)
        elif elapsed < 10.0:
            intervals.append(0.2)
        elif elapsed < 30.0:
            intervals.append(0.5)
        else:
            intervals.append(1.0)
    return min(intervals)


def fixed_arm_spec(changed_indices) -> str:
    actions = ["n"] * 11
    for index in changed_indices:
        actions[index] = "0"
    return "fork@static_nearest>fixed@" + "+".join(actions) + ">10"


ARM_SPECS = {
    "static_c6": {"cooldown": 6.0, "indices": (), "policy": "static_nearest"},
    "static_c0": {"cooldown": 0.0, "indices": (), "policy": "static_nearest"},
    "single_c0": {"cooldown": 0.0, "indices": (6,)},
    "multi_c0": {"cooldown": 0.0, "indices": (2, 3, 6)},
}
SIGN_BY_INDEX = {2: "sign_13", 3: "sign_16", 6: "sign_19"}
V2_PERSON_FIELDS = {
    "id", "x", "z", "vx", "vz", "target_exit", "sign_state", "guidance_count",
    "nav_target_x", "nav_target_z", "path_dir_x", "path_dir_z",
    "readable_sign_ids", "sign_distance", "sign_los", "cooldown_remaining",
    "sign_compliant", "target_is_fallback", "is_queued", "last_sign_read_sim_time",
    "last_read_sign_id", "last_destination_change_sim_time",
}


def validate_v2_person(person) -> None:
    missing = V2_PERSON_FIELDS - set(person)
    if missing:
        raise ValueError(f"missing v2 person fields: {sorted(missing)}")


def action_events_for_arm(arm, flip_t) -> list[dict]:
    indices = ARM_SPECS[arm]["indices"]
    return [
        {"t": float(flip_t), "sign_id": SIGN_BY_INDEX[index],
         "old_target": "exit_s0", "new_target": "exit_e1"}
        for index in indices
    ]


def exit_oscillations(rows, window_s=6.0) -> int:
    history = {}
    count = 0
    for row in rows:
        t = float(row["t"])
        for person in row["persons"]:
            pid = person_value(person, "id")
            target = person_value(person, "target_exit")
            previous = history.get(pid, [])
            if len(previous) >= 2 and previous[-1][1] != target and previous[-2][1] == target and t - previous[-2][0] <= window_s:
                count += 1
            previous.append((t, target))
            history[pid] = previous[-2:]
    return count


def build_matrix_report(per_seed, source_files, horizons) -> dict:
    required = {"static_c6", "static_c0", "single_c0", "multi_c0"}
    arms = sorted({item["arm"] for item in per_seed})
    if any(not item["repro_identical"] or not item["prefix_equal"] for item in per_seed):
        raise ValueError("invalid pair must not enter matrix statistics")
    arm_summaries = {}
    for arm in sorted({item["arm"] for item in per_seed}):
        rows = [item for item in per_seed if item["arm"] == arm]
        arm_summaries[arm] = {
            "per_seed": rows,
            "responder_mean": float(np.mean([len(item["strata"]["responded"]) for item in rows])),
            "no_contact_mean": float(np.mean([len(item["strata"]["no_contact"]) for item in rows])),
            "oscillation_mean": float(np.mean([item["oscillations"] for item in rows])),
            "mechanism_pass": all(len(item["strata"]["responded"]) > 0 for item in rows),
        }
    mechanism_pass = required.issubset(arms) and all(
        len(item["strata"]["responded"]) > 0
        for item in per_seed if item["arm"] in {"single_c0", "multi_c0"}
    )
    return {
        "mechanism_pass": mechanism_pass,
        "arms": arms,
        "arm_summaries": arm_summaries,
        "source_files": [str(path) for path in source_files],
        "horizons_s": [float(value) for value in horizons],
    }


def assert_actual_action_events(rows, events, flip_t) -> None:
    if not rows or any(row.get("action_events") != events for row in rows):
        raise ValueError("missing or inconsistent action_events metadata")
    if any(float(event["t"]) != float(flip_t) for event in events):
        raise ValueError("action event timestamp does not match flip_t")
    before = [row for row in rows if float(row["t"]) < flip_t]
    after = [row for row in rows if float(row["t"]) > flip_t]
    if not before or not after:
        raise ValueError("cannot verify sign transition without pre/post rows")
    old_cells = before[-1]["cells"]
    new_cells = after[0]["cells"]
    if old_cells["sign_ids"] != new_cells["sign_ids"] or old_cells["exit_ids"] != new_cells["exit_ids"]:
        raise ValueError("sign/exit order changed during intervention")
    expected = {event["sign_id"]: event for event in events}
    for index, sign_id in enumerate(old_cells["sign_ids"]):
        old_target = old_cells["sign_targets"][index]
        new_target = new_cells["sign_targets"][index]
        if sign_id not in expected:
            if old_target != new_target:
                raise ValueError(f"undeclared sign changed: {sign_id}")
            continue
        event = expected[sign_id]
        exit_ids = list(old_cells["exit_ids"])
        if old_target != exit_ids.index(event["old_target"]) or new_target != exit_ids.index(event["new_target"]):
            raise ValueError(f"declared sign transition missing: {sign_id}")


PERSON_COLUMNS = {
    "id": 0, "x": 1, "z": 2, "vx": 3, "vz": 4,
    "target_exit": 5, "sign_state": 6, "guidance_count": 7,
}


def person_value(person, key):
    if isinstance(person, dict):
        return person[key]
    return person[PERSON_COLUMNS[key]]


def response_strata(rows, flip_t, changed_sign_ids, from_exit, to_exit, any_source=False) -> dict:
    changed = set(changed_sign_ids)
    initial = {}
    contact_at_flip = set()
    latest_contact = {}
    response_time = {}
    for row in rows:
        t = float(row["t"])
        for person in row["persons"]:
            pid = person_value(person, "id")
            target = person_value(person, "target_exit")
            contact = bool(changed.intersection(person.get("readable_sign_ids", [])))
            if t <= flip_t:
                initial[pid] = target
                contact_at_flip.discard(pid)
                if contact:
                    contact_at_flip.add(pid)
                    latest_contact[pid] = (t, person)
                continue
            if pid not in initial:
                continue
            if contact:
                latest_contact[pid] = (t, person)
            previous = initial[pid] if any_source else from_exit
            if (any_source or initial[pid] == from_exit) and pid not in response_time and target != previous:
                read_changed = person.get("last_read_sign_id", "") in changed
                contacted = pid in latest_contact or pid in contact_at_flip
                read_t = float(person.get("last_sign_read_sim_time", -1.0))
                change_t = float(person.get("last_destination_change_sim_time", -1.0))
                valid_event_evidence = (
                    flip_t - 1e-6 <= read_t <= t + 1e-6
                    and flip_t - 1e-6 <= change_t <= t + 1e-6
                    and not person.get("target_is_fallback", True)
                )
                response_time[pid] = t if (target == to_exit and read_changed and contacted
                                           and valid_event_evidence) else None
    responded = sorted(pid for pid, t in response_time.items() if t is not None)
    contacted = set(latest_contact) | contact_at_flip
    result = {
        "responded": responded,
        "late_contact_responded": [pid for pid in responded if pid not in contact_at_flip],
        "cooldown_blocked": [], "guidance_blocked": [], "noncompliant": [], "queued": [],
        "no_contact": [], "same_target": [], "other_unresponded": [],
    }
    for pid in sorted(initial):
        if pid in responded:
            continue
        if initial[pid] == to_exit:
            if pid in contacted:
                result["same_target"].append(pid)
            continue
        if not any_source and initial[pid] != from_exit:
            continue
        if pid not in contacted:
            result["no_contact"].append(pid)
            continue
        person = latest_contact[pid][1]
        if person.get("cooldown_remaining", 0.0) > 0.0:
            result["cooldown_blocked"].append(pid)
        if person.get("guidance_count", 0) >= 3:
            result["guidance_blocked"].append(pid)
        if not person.get("sign_compliant", True):
            result["noncompliant"].append(pid)
        if person.get("is_queued", False):
            result["queued"].append(pid)
        if not any(result[key] and result[key][-1] == pid for key in ("cooldown_blocked", "guidance_blocked", "noncompliant", "queued")):
            result["other_unresponded"].append(pid)
    return result
