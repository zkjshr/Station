import json
from pathlib import Path

import numpy as np

from station_rl.field_response_data import (
    _sampling_times,
    _source_files,
    crosses_event,
    measured_horizon,
    select_field_frames,
)
from station_rl.intent_response_data import (
    FEATURE_NAMES,
    class_index,
    feature_vector,
    select_persons,
    switch_label,
    time_index,
)
from station_rl.intervention_events import response_strata
from station_rl.sign_perception import sign_perception
from station_rl.sign_response import load_rows


def _event_time(event):
    return float(event["effective_t"] if "effective_t" in event else event["t"])


def _result(direct, known, reason, remaining=None, event_delay=None, sign_id="", event_index=-1):
    return {
        "direct": bool(direct), "direct_known": bool(known), "reason": reason,
        "remaining_response_delay": remaining, "event_response_delay": event_delay,
        "response_sign_id": sign_id, "response_event_index": int(event_index),
    }


def label_person_response(current_person, future_rows, events, current_t):
    current_t = float(current_t)
    person_id = int(current_person["id"])
    relevant = [
        (event_index, event) for event_index, event in enumerate(events)
        if _event_time(event) <= current_t + 1e-6
        and current_person["target_exit"] == event["old_target"]
    ]
    if not relevant:
        return _result(False, True, "no_eligible_event")
    ambiguous = False
    for row in future_rows:
        observed_t = float(row["t"])
        person = next((item for item in row["persons"] if int(item["id"]) == person_id), None)
        if person is None:
            return _result(False, False, "left_observation_before_evidence")
        for event_index, event in relevant:
            effective_t = _event_time(event)
            read_t = float(person.get("last_sign_read_sim_time", -1.0))
            change_t = float(person.get("last_destination_change_sim_time", -1.0))
            matches = (
                person["target_exit"] == event["new_target"]
                and person.get("last_read_sign_id", "") == event["sign_id"]
                and effective_t - 1e-6 <= read_t <= observed_t + 1e-6
                and current_t - 1e-6 <= change_t <= observed_t + 1e-6
                and not person.get("target_is_fallback", True)
            )
            if matches:
                return _result(
                    True, True, "observed_event_response",
                    remaining=max(0.0, change_t - current_t),
                    event_delay=max(0.0, change_t - effective_t), sign_id=event["sign_id"],
                    event_index=event_index)
        if person["target_exit"] != current_person["target_exit"]:
            if person.get("target_is_fallback", False):
                return _result(False, True, "fallback_change")
            read_t = float(person.get("last_sign_read_sim_time", -1.0))
            change_t = float(person.get("last_destination_change_sim_time", -1.0))
            if read_t >= 0.0 and change_t >= 0.0:
                return _result(False, True, "other_or_stale_change")
            ambiguous = True
    if ambiguous:
        return _result(False, False, "incomplete_change_evidence")
    return _result(False, True, "observed_nonresponse")


def _eligible(person, sign_id, candidate_exit):
    return (
        sign_id in person.get("readable_sign_ids", [])
        and person.get("cooldown_remaining", 0.0) <= 0.0
        and person.get("guidance_count", 0) < 3
        and person.get("sign_compliant", True)
        and not person.get("is_queued", False)
        and person["target_exit"] != candidate_exit
    )


def summarise_labels(samples):
    result = {}
    groups = [("overall", np.ones(len(samples["seed"]), dtype=bool))]
    for seed in sorted(set(int(value) for value in samples["seed"])):
        for family_code, family in enumerate(samples["family_names"]):
            mask = (samples["seed"] == seed) & (samples["family"] == family_code)
            if mask.any():
                groups.append((f"seed={seed}|family={family}", mask))
    for name, mask in groups:
        if not mask.any():
            continue
        count = int(mask.sum())
        known = int(samples["direct_known"][mask].sum())
        result[name] = {
            "count": count, "direct_known": known, "unknown_direct": count - known,
            "direct": int(samples["direct"][mask].sum()),
            "eligible": int(samples["eligible"][mask].sum()),
            "no_contact": int(samples["no_contact"][mask].sum()),
            "known_coverage": known / count,
        }
    return result


def build_person_samples(roots, horizons=(0.5, 1.0, 2.0, 4.0, 6.0, 12.0, 30.0),
                         frame_cap=10, person_cap=40, arms=None, seeds=None):
    if isinstance(roots, (str, Path)):
        roots = [roots]
    specs = []
    for root in roots:
        specs.extend((Path(root), *spec) for spec in _source_files(root))
    if arms is not None:
        allowed = set(arms)
        specs = [spec for spec in specs if spec[2] in allowed]
    if seeds is not None:
        allowed = {int(seed) for seed in seeds}
        specs = [spec for spec in specs if int(spec[3].name.split("_")[0].replace("seed", "")) in allowed]
    if not specs:
        raise ValueError("no person source files")
    family_names = sorted({spec[1] for spec in specs})
    arm_names = sorted({spec[2] for spec in specs})
    family_codes = {name: index for index, name in enumerate(family_names)}
    arm_codes = {name: index for index, name in enumerate(arm_names)}
    keys = (
        "X", "destination", "switch", "direct", "direct_known", "remaining_delay",
        "event_delay", "horizon", "requested_horizon", "seed", "family", "arm",
        "eligible", "no_contact", "person_id", "current_target", "event_index", "reason", "source",
    )
    output = {key: [] for key in keys}
    reason_codes = {}
    source_files = []
    for source_index, (root, family, arm, path, config) in enumerate(specs):
        seed = int(path.name.split("_")[0].replace("seed", ""))
        rows = load_rows(path)
        source_files.append(str(path))
        layout = json.loads(Path(config["layout"]).read_text())
        sign_positions = {sign["id"]: sign["pos"] for sign in layout["signs"]}
        times = np.asarray([row["t"] for row in rows], dtype=float)
        events = rows[0].get("action_events", [])
        strata = [
            response_strata(rows, event.get("effective_t", event["t"]), [event["sign_id"]],
                            event["old_target"], event["new_target"])
            for event in events
        ]
        sample_times = _sampling_times(path, rows, config)
        for current_index in select_field_frames(times, sample_times, cap=frame_cap):
            current_row = rows[current_index]
            current_t = float(current_row["t"])
            active_event = -1
            for event_index, event in enumerate(events):
                effective_t = float(event.get("effective_t", event["t"]))
                if effective_t < current_t - 1e-6:
                    active_event = event_index
            if active_event >= 0:
                feature_event = dict(events[active_event])
                feature_event["t"] = float(feature_event.get("effective_t", feature_event["t"]))
            elif events:
                feature_event = dict(events[0])
                feature_event["new_target"] = feature_event["old_target"]
                feature_event["t"] = current_t
            else:
                sign_id = "sign_19"
                target = layout["signs"][0].get("target_exit", "exit_s0")
                for sign in layout["signs"]:
                    if sign["id"] == sign_id:
                        target = sign.get("target_exit", target)
                feature_event = {"t": current_t, "effective_t": current_t, "sign_id": sign_id,
                                 "old_target": target, "new_target": target}
            sign_id = feature_event["sign_id"]
            sign_pos = sign_positions[sign_id]
            perception = sign_perception(
                current_row["persons"], sign_id, sign_pos, feature_event["new_target"])
            selected = select_persons(current_row["persons"], cap=person_cap, sign_id=sign_id)
            no_contact_ids = set(strata[active_event]["no_contact"]) if active_event >= 0 else set()
            for horizon in horizons:
                future_index = time_index(times, current_index, horizon)
                if future_index is None or crosses_event(current_t, float(times[future_index]), events):
                    continue
                actual_horizon = measured_horizon(times, current_index, future_index)
                future_rows = rows[current_index + 1:future_index + 1]
                future_map = {int(person["id"]): person for person in rows[future_index]["persons"]}
                for person in selected:
                    person_id = int(person["id"])
                    future_person = future_map.get(person_id)
                    target = (future_person["target_exit"] if future_person is not None else "__evac__")
                    label = label_person_response(person, future_rows, events, current_t)
                    reason = label["reason"]
                    if reason not in reason_codes:
                        reason_codes[reason] = len(reason_codes)
                    output["X"].append(feature_vector(
                        person, sign_id, sign_pos, feature_event, current_t,
                        actual_horizon, perception))
                    output["destination"].append(class_index(target))
                    output["switch"].append(float(switch_label(person["target_exit"], target)))
                    output["direct"].append(float(label["direct"]))
                    output["direct_known"].append(bool(label["direct_known"]))
                    output["remaining_delay"].append(float(label["remaining_response_delay"] or 0.0))
                    output["event_delay"].append(float(label["event_response_delay"] or 0.0))
                    output["horizon"].append(actual_horizon)
                    output["requested_horizon"].append(float(horizon))
                    output["seed"].append(seed)
                    output["family"].append(family_codes[family])
                    output["arm"].append(arm_codes[arm])
                    output["eligible"].append(_eligible(person, sign_id, feature_event["new_target"]))
                    output["no_contact"].append(person_id in no_contact_ids)
                    output["person_id"].append(person_id)
                    output["current_target"].append(class_index(person["target_exit"]))
                    output["event_index"].append(active_event)
                    output["reason"].append(reason_codes[reason])
                    output["source"].append(source_index)
    result = {
        "X": np.asarray(output["X"], dtype=np.float32),
        "destination": np.asarray(output["destination"], dtype=np.int64),
        "current_target": np.asarray(output["current_target"], dtype=np.int64),
        "feature_names": list(FEATURE_NAMES), "family_names": family_names,
        "arm_names": arm_names, "source_files": source_files,
        "reason_names": sorted(reason_codes, key=reason_codes.get), "label_schema": 1,
    }
    for key in keys:
        if key in {"X", "destination", "current_target"}:
            continue
        if key in {"switch", "direct", "remaining_delay", "event_delay", "horizon", "requested_horizon"}:
            result[key] = np.asarray(output[key], dtype=np.float32)
        elif key in {"direct_known", "eligible", "no_contact"}:
            result[key] = np.asarray(output[key], dtype=bool)
        else:
            result[key] = np.asarray(output[key], dtype=np.int32)
    return result
