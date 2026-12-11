import numpy as np

from station_rl.field_response_data import transition_masks


def persistence_predictions(data):
    current = data["current"]
    return {
        "destination": current[:, :4].copy(), "speed": current[:, 4].copy(),
        "vx": current[:, 5].copy(), "vz": current[:, 6].copy(),
        "density": current[:, 7].copy(),
    }


def _macro_f1(actual, predicted):
    if not len(actual):
        return 0.0
    scores = []
    for label in sorted(set(actual.tolist()) | set(predicted.tolist())):
        tp = float(((predicted == label) & (actual == label)).sum())
        fp = float(((predicted == label) & (actual != label)).sum())
        fn = float(((predicted != label) & (actual == label)).sum())
        scores.append(2.0 * tp / max(2.0 * tp + fp + fn, 1e-12))
    return float(np.mean(scores))


def _binary_f1(actual, predicted):
    tp = float((actual & predicted).sum())
    fp = float((~actual & predicted).sum())
    fn = float((actual & ~predicted).sum())
    return 2.0 * tp / max(2.0 * tp + fp + fn, 1e-12)


def _person_total(data, mask, key):
    if key not in data:
        return None
    total = 0
    for group in np.unique(data["group"][mask]):
        indices = np.flatnonzero(mask & (data["group"] == group))
        total += int(data[key][indices[0]])
    return total


def _metrics(data, prediction, mask):
    future = data["future"]
    current = data["current"]
    future_count = future[:, -1] * data["walkable_area"]
    area = data["walkable_area"]
    masks = transition_masks(current, future, area)
    destination_mask = masks["destination"] & mask
    motion_mask = masks["density"] & mask
    actual = future[destination_mask, :4].argmax(axis=1)
    predicted = prediction["destination"][destination_mask].argmax(axis=1)
    current_valid = current[:, :4].sum(axis=1) > 0.5
    switch_mask = destination_mask & current_valid
    actual_switch = (
        future[switch_mask, :4].argmax(axis=1)
        != current[switch_mask, :4].argmax(axis=1))
    predicted_switch = (
        prediction["destination"][switch_mask].argmax(axis=1)
        != current[switch_mask, :4].argmax(axis=1))
    predicted_totals = prediction["density"] * area
    actual_totals = future[:, -1] * area
    groups = np.unique(data["group"][mask]) if mask.any() else []
    conservation = []
    for group in groups:
        selected = mask & (data["group"] == group)
        conservation.append(abs(float(predicted_totals[selected].sum() - actual_totals[selected].sum())))
    return {
        "macro_f1": _macro_f1(actual, predicted),
        "switch_f1": _binary_f1(actual_switch, predicted_switch),
        "speed_mae": float(np.abs(prediction["speed"][motion_mask] - future[motion_mask, 4]).mean()) if motion_mask.any() else 0.0,
        "vx_mae": float(np.abs(prediction["vx"][motion_mask] - future[motion_mask, 5]).mean()) if motion_mask.any() else 0.0,
        "vz_mae": float(np.abs(prediction["vz"][motion_mask] - future[motion_mask, 6]).mean()) if motion_mask.any() else 0.0,
        "density_mae": float(np.abs(prediction["density"][motion_mask] - future[motion_mask, -1]).mean()) if motion_mask.any() else 0.0,
        "conservation_mae": float(np.mean(conservation)) if conservation else 0.0,
        "count": int(destination_mask.sum()),
        "density_count": int(motion_mask.sum()), "conservation_count": int(len(groups)),
        "responded_person_count": _person_total(data, mask, "responded_person_count"),
        "no_contact_person_count": _person_total(data, mask, "no_contact_person_count"),
    }


def evaluate_predictions(data, prediction):
    future_count = data["future"][:, -1] * data["walkable_area"]
    occupied = (future_count > 1e-6) & (data["future"][:, :4].sum(axis=1) > 0.5)
    all_cells = np.ones(len(future_count), dtype=bool)
    result = {"overall": _metrics(data, prediction, all_cells)}
    requested = data.get("requested_horizon", data["horizon"])
    for horizon in sorted(set(float(value) for value in requested)):
        result[f"h={horizon:g}"] = _metrics(data, prediction, requested == horizon)
    for key, names in (("family", data["family_names"]), ("arm", data["arm_names"])):
        for code, name in enumerate(names):
            mask = data[key] == code
            if (occupied & mask).any():
                result[f"{key}={name}"] = _metrics(data, prediction, mask)
    if "is_intervention" in data:
        is_intervention = data["is_intervention"]
    else:
        is_intervention = np.asarray([
            not str(data["arm_names"][int(code)]).startswith("static")
            for code in data["arm"]
        ])
    for name, mask in (("intervention", is_intervention), ("static", ~is_intervention)):
        if (occupied & mask).any():
            result[name] = _metrics(data, prediction, mask)
    for code, name in enumerate(data["family_names"]):
        mask = (data["family"] == code) & is_intervention
        if (occupied & mask).any():
            result[f"family_intervention={name}"] = _metrics(data, prediction, mask)
    if "event_index" in data:
        for event_index in sorted(set(int(value) for value in data["event_index"][is_intervention])):
            mask = is_intervention & (data["event_index"] == event_index)
            if (occupied & mask).any():
                result[f"event={event_index}"] = _metrics(data, prediction, mask)
    strata = {
        "responder_present_cell": data["responded"] > 0.5,
        "not_responded": data["responded"] <= 0.5,
        "no_contact_present_cell": data["no_contact"] & (data["responded"] <= 0.5),
    }
    for name, stratum in strata.items():
        mask = stratum & is_intervention
        if (occupied & mask).any():
            row = _metrics(data, prediction, mask)
            support_key = ("responded_person_count" if name == "responder_present_cell"
                           else "no_contact_person_count" if name == "no_contact_present_cell"
                           else None)
            row["person_count"] = row[support_key] if support_key else None
            result[name] = row
    return result


def mechanism_verdict(metrics, persistence):
    overall_gain = metrics["overall"]["macro_f1"] - persistence["overall"]["macro_f1"]
    required = ("intervention", "responder_present_cell", "not_responded", "no_contact_present_cell")
    not_evaluable = [
        name for name in required
        if name not in metrics or name not in persistence or metrics[name]["count"] <= 0
    ]
    for name in ("responder_present_cell", "no_contact_present_cell"):
        if name in metrics and not metrics[name].get("responded_person_count" if name == "responder_present_cell" else "no_contact_person_count"):
            not_evaluable.append(name)
    response_cell_ok = metrics.get("responder_present_cell", {}).get("switch_f1", 0.0) > 0.0
    strata_ok = {
        name: name in metrics and name in persistence
        and metrics[name]["macro_f1"] >= 0.95 * persistence[name]["macro_f1"]
        for name in ("not_responded", "no_contact_present_cell")
    }
    intervention_ok = (
        "intervention" in metrics and "intervention" in persistence
        and metrics["intervention"]["macro_f1"] >= persistence["intervention"]["macro_f1"])
    family_keys = [key for key in metrics if key.startswith("family_intervention=")]
    if not family_keys:
        not_evaluable.append("family_intervention")
    family_ok = bool(family_keys) and all(
        key in persistence and metrics[key]["macro_f1"] >= 0.95 * persistence[key]["macro_f1"]
        for key in family_keys)
    event_keys = [key for key in metrics if key.startswith("event=")]
    if not event_keys:
        not_evaluable.append("event_index")
    event_ok = bool(event_keys) and all(
        key in persistence and metrics[key]["macro_f1"] >= 0.95 * persistence[key]["macro_f1"]
        for key in event_keys)
    speed_ok = metrics["overall"]["speed_mae"] < persistence["overall"]["speed_mae"]
    density_ok = metrics["overall"]["density_mae"] < persistence["overall"]["density_mae"]
    passed = bool(
        not not_evaluable and overall_gain > 0.0 and response_cell_ok
        and all(strata_ok.values()) and intervention_ok and family_ok and event_ok
        and speed_ok and density_ok)
    return {
        "pass": passed, "not_evaluable": sorted(set(not_evaluable)),
        "macro_f1_gain": float(overall_gain),
        "response_cell_ok": bool(response_cell_ok),
        "nonresponded_ok": bool(strata_ok["not_responded"]),
        "no_contact_cell_ok": bool(strata_ok["no_contact_present_cell"]),
        "intervention_ok": bool(intervention_ok), "family_ok": bool(family_ok),
        "event_ok": bool(event_ok), "speed_ok": bool(speed_ok), "density_ok": bool(density_ok),
        "person_causal_claim": False,
    }
