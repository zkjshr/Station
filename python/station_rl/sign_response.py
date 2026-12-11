import json
import math
from pathlib import Path

import numpy as np

FLIP_T = 20.0
FLIP_SIGN_ID = "sign_19"
FLIP_FROM_EXIT = "exit_s0"
FLIP_TO_EXIT = "exit_e1"
FLIP_ARM = "fork@static_nearest>fixed@n+n+n+n+n+n+0+n+n+n+n>10"
REQUIRED_CELL_FIELDS = {
    "grid", "exit_ids", "sign_ids", "density", "speed", "vx", "vz",
    "intent", "walkable", "connect", "exits", "signs", "sign_targets",
}
PERSON_COLUMNS = 8


def load_rows(path) -> list[dict]:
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
        missing = REQUIRED_CELL_FIELDS - set(row["cells"])
        if missing:
            raise ValueError(f"missing cell fields {sorted(missing)} at line {i + 1} in {path}")
        from station_rl.intervention_events import validate_v2_person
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
            persons = [{key: value for key, value in person.items() if key not in ignored} if isinstance(person, dict) else person for person in row["persons"]]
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
            cells_a = {key: value for key, value in older["cells"].items() if key != "sign_targets"}
            cells_b = {key: value for key, value in newer["cells"].items() if key != "sign_targets"}
            if allowed_sign_indices is not None:
                allowed = set(allowed_sign_indices)
                targets_a = older["cells"]["sign_targets"]
                targets_b = newer["cells"]["sign_targets"]
                if any(index not in allowed and targets_a[index] != targets_b[index] for index in range(len(targets_a))):
                    return False
            if cells_a != cells_b or older["persons"] != newer["persons"]:
                return False
        elif older != newer:
            return False
    return True


def destination_latencies(rows, flip_t, from_exit, to_exit) -> list[float]:
    initial = {}
    responded = {}
    for row in rows:
        t = float(row["t"])
        from station_rl.intervention_events import person_value
        for person in row["persons"]:
            pid, target = int(person_value(person, "id")), person_value(person, "target_exit")
            if t <= flip_t:
                initial[pid] = target
                continue
            if pid in responded or initial.get(pid) != from_exit:
                continue
            if target != from_exit:
                responded[pid] = t - flip_t if target == to_exit else None
    return sorted(value for value in responded.values() if value is not None)


def total_variation(a, b) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"intent shapes differ: {a.shape} vs {b.shape}")
    return 0.5 * np.abs(a - b).sum(axis=-1)


def _pair_errors(older, newer):
    a, b = older["cells"], newer["cells"]
    if list(a["exit_ids"]) != list(b["exit_ids"]):
        raise ValueError("exit_ids order changed between response rows")
    mask = np.asarray(a["walkable"], dtype=float) > 0.0
    if not mask.any():
        raise ValueError("no walkable cells in response row")
    ne = len(a["exit_ids"])
    valid_exits = np.array([bool(exit_id) for exit_id in a["exit_ids"]])
    if not valid_exits.any():
        raise ValueError("no valid exits in response row")
    intent_a = np.asarray(a["intent"], dtype=float).reshape(-1, ne)[mask][:, valid_exits]
    intent_b = np.asarray(b["intent"], dtype=float).reshape(-1, ne)[mask][:, valid_exits]
    return {
        "intent_tv": float(total_variation(intent_a, intent_b).mean()),
        "speed_mae": float(np.abs(np.asarray(a["speed"])[mask] - np.asarray(b["speed"])[mask]).mean()),
        "vx_mae": float(np.abs(np.asarray(a["vx"])[mask] - np.asarray(b["vx"])[mask]).mean()),
        "vz_mae": float(np.abs(np.asarray(a["vz"])[mask] - np.asarray(b["vz"])[mask]).mean()),
        "density_mae": float(np.abs(np.asarray(a["density"])[mask] - np.asarray(b["density"])[mask]).mean()),
    }


def persistence_errors(rows, horizons) -> dict:
    result = {}
    for horizon in horizons:
        horizon = float(horizon)
        if horizon <= 0:
            raise ValueError("persistence horizons must be positive")
        errors = []
        for i, older in enumerate(rows):
            for newer in rows[i + 1:]:
                dt = float(newer["t"]) - float(older["t"])
                if math.isclose(dt, horizon, rel_tol=0.0, abs_tol=1e-6):
                    errors.append(_pair_errors(older, newer))
                elif dt > horizon + 1e-6:
                    break
        if not errors:
            raise ValueError(f"no row pairs for horizon {horizon}")
        result[horizon] = {key: float(np.mean([error[key] for error in errors])) for key in errors[0]}
    return result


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


def build_mechanism_report(per_seed, source_files, sample_s, horizons, flip_t) -> dict:
    if not per_seed:
        raise ValueError("mechanism report requires at least one seed")
    latencies = [value for seed in per_seed for value in seed["latencies_s"]]
    mechanism_pass = all(
        seed["repro_identical"] and seed["prefix_equal"] and seed["responders"] > 0
        and seed["intent_onset_s"] is not None and seed["motion_onset_s"] is not None
        and seed["intent_onset_s"] <= seed["motion_onset_s"]
        for seed in per_seed
    )
    return {
        "mechanism_pass": mechanism_pass,
        "sample_s": float(sample_s),
        "horizons_s": [float(value) for value in horizons],
        "flip_t": float(flip_t),
        "source_files": [str(path) for path in source_files],
        "per_seed": per_seed,
        "responder_mean": float(np.mean([seed["responders"] for seed in per_seed])),
        "latency_mean_s": float(np.mean(latencies)) if latencies else None,
    }
