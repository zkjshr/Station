from pathlib import Path
import hashlib

import numpy as np

from station_rl.field_response_data import (
    _source_files,
    measured_horizon,
    source_fingerprint,
)
from station_rl.intent_response_data import select_persons, time_index
from station_rl.intervention_events import response_strata
from station_rl.person_response_data import label_person_response
from station_rl.person_transition_data import _response_context
from station_rl.sign_response import load_rows


def _event_time(event):
    return float(event["effective_t"] if "effective_t" in event else event["t"])


def _crosses_future_event(current_t, future_t, events):
    return any(current_t + 1e-6 < _event_time(event) <= future_t + 1e-6 for event in events)


def _sum(records, key):
    return int(sum(row[key] for row in records))


def audit_response_coverage(roots, horizons, offsets, seeds=None, families=None, person_cap=40):
    if isinstance(roots, (str, Path)):
        roots = [roots]
    horizons = tuple(float(value) for value in horizons)
    offsets = tuple(float(value) for value in offsets)
    if not roots or not horizons or not offsets:
        raise ValueError("roots, horizons and offsets must be nonempty")
    if any(not np.isfinite(value) or value <= 0.0 for value in horizons):
        raise ValueError("horizons must be finite and positive")
    if any(not np.isfinite(value) or value < 0.0 for value in offsets):
        raise ValueError("offsets must be finite and nonnegative")
    if int(person_cap) < 0:
        raise ValueError("person_cap must be nonnegative")
    specs = []
    for root in roots:
        specs.extend((Path(root), *spec) for spec in _source_files(root))
    if seeds is not None:
        allowed = {int(value) for value in seeds}
        specs = [spec for spec in specs
                 if int(spec[3].name.split("_")[0].replace("seed", "")) in allowed]
    if families is not None:
        allowed_families = set(families)
        specs = [spec for spec in specs if spec[1] in allowed_families]
    records = []
    audited = {}
    for _, family, arm, path, _ in specs:
        rows = load_rows(path)
        events = rows[0].get("action_events", [])
        if not events:
            continue
        times = np.asarray([row["t"] for row in rows], dtype=float)
        strata = [response_strata(rows, _event_time(event), [event["sign_id"]],
                                  event["old_target"], event["new_target"])
                  for event in events]
        seed = int(path.name.split("_")[0].replace("seed", ""))
        for event_index, event in enumerate(events):
            event_time = _event_time(event)
            for requested_offset in offsets:
                target_time = event_time + requested_offset
                current_index = int(np.searchsorted(times, target_time - 1e-6, side="left"))
                if current_index >= len(times) or abs(float(times[current_index]) - target_time) > 0.11:
                    continue
                current = rows[current_index]
                current_t = float(current["t"])
                selected = (select_persons(current["persons"], cap=int(person_cap), sign_id=event["sign_id"])
                            if person_cap else list(current["persons"]))
                contexts = {int(person["id"]): _response_context(
                    person, current["cells"], events, strata, current_t,
                    condition_on_current=True) for person in selected}
                for requested_horizon in horizons:
                    future_index = time_index(times, current_index, requested_horizon)
                    if future_index is None:
                        continue
                    future_t = float(times[future_index])
                    if _crosses_future_event(current_t, future_t, events):
                        continue
                    future_rows = rows[current_index + 1:future_index + 1]
                    future_by_id = {int(person["id"]): person for person in rows[future_index]["persons"]}
                    row = {
                        "source": str(path), "seed": seed, "family": family, "arm": arm,
                        "event_index": event_index, "sign_id": event["sign_id"],
                        "old_target": event["old_target"], "new_target": event["new_target"],
                        "event_time": event_time, "current_t": current_t,
                        "requested_offset": float(requested_offset),
                        "event_elapsed": current_t - event_time,
                        "requested_horizon": requested_horizon,
                        "actual_horizon": measured_horizon(times, current_index, future_index),
                        "sampled_people": len(selected),
                        "eligible": 0, "direct_known": 0, "direct": 0, "unknown_direct": 0,
                        "no_contact": 0, "evacuated": 0, "destination_switch": 0,
                        "future_active": 0, "velocity_absolute": 0.0,
                        "event_delay_sum": 0.0, "remaining_delay_sum": 0.0,
                        "reason_counts": {}, "response_sign_counts": {},
                        "response_event_index_counts": {},
                    }
                    for person in selected:
                        person_id = int(person["id"])
                        future = future_by_id.get(person_id)
                        context = contexts[person_id]
                        row["eligible"] += int(context["eligible"])
                        row["no_contact"] += int(context["no_contact"])
                        response = label_person_response(person, future_rows, events, current_t)
                        known = bool(response["direct_known"])
                        row["direct_known"] += int(known)
                        row["unknown_direct"] += int(not known)
                        if response["direct"]:
                            row["direct"] += 1
                            row["event_delay_sum"] += float(response["event_response_delay"] or 0.0)
                            row["remaining_delay_sum"] += float(response["remaining_response_delay"] or 0.0)
                            sign = response["response_sign_id"]
                            row["response_sign_counts"][sign] = row["response_sign_counts"].get(sign, 0) + 1
                            source_event = str(response["response_event_index"])
                            row["response_event_index_counts"][source_event] = row["response_event_index_counts"].get(source_event, 0) + 1
                        reason = response["reason"]
                        row["reason_counts"][reason] = row["reason_counts"].get(reason, 0) + 1
                        if future is None:
                            row["evacuated"] += 1
                            continue
                        row["future_active"] += 1
                        row["destination_switch"] += int(bool(future["target_exit"])
                                                           and future["target_exit"] != person["target_exit"])
                        row["velocity_absolute"] += float(np.abs([
                            float(future["vx"]) - float(person["vx"]),
                            float(future["vz"]) - float(person["vz"]),
                        ]).sum())
                    records.append(row)
                    audited[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    if not records:
        raise ValueError("no real response coverage records")
    by_horizon = []
    for horizon in horizons:
        selected = [row for row in records if row["requested_horizon"] == horizon]
        if not selected:
            continue
        people = _sum(selected, "sampled_people")
        direct = _sum(selected, "direct")
        known = _sum(selected, "direct_known")
        by_horizon.append({
            "requested_horizon": horizon, "sampled_people": people,
            "direct": direct, "direct_known": known,
            "unknown_direct": _sum(selected, "unknown_direct"),
            "known_coverage": known / max(people, 1),
            "eligible": _sum(selected, "eligible"),
            "no_contact": _sum(selected, "no_contact"),
            "evacuated": _sum(selected, "evacuated"),
            "destination_switch": _sum(selected, "destination_switch"),
            "event_delay_mean": sum(row["event_delay_sum"] for row in selected) / max(direct, 1),
            "remaining_delay_mean": sum(row["remaining_delay_sum"] for row in selected) / max(direct, 1),
            "persistence_velocity_mae": sum(row["velocity_absolute"] for row in selected)
            / max(_sum(selected, "future_active") * 2, 1),
        })
    return {
        "protocol": "real observed frames only; current event is a conditional action; later events excluded",
        "unit": "event_frame_person_horizon; overlapping event windows are not unique people",
        "horizons": list(horizons), "offsets": list(offsets),
        "person_cap": int(person_cap), "seeds": seeds, "families": families,
        "records": records, "by_horizon": by_horizon,
        "audited_files": [{"path": path, "sha256": digest} for path, digest in sorted(audited.items())],
        "source_fingerprint": source_fingerprint(roots)["sha256"],
    }
