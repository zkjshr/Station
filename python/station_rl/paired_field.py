from pathlib import PurePosixPath

import numpy as np


def _group_values(data, group, keys):
    indices = np.flatnonzero(data["group"] == group)
    if not len(indices):
        raise ValueError(f"empty group: {group}")
    return indices, {key: data[key][indices[0]] for key in keys}


def _static_source(path):
    path = PurePosixPath(path)
    if path.parent.name in {"single_c0", "multi_c0"}:
        return path.parent.parent / "static_c0" / path.name
    if path.parent.name == "intervention":
        return path.parent.with_name("static") / path.name
    if path.parent.name in {"static", "static_c0"}:
        return path
    return None


def _records(data):
    required = {"source_files", "source", "group", "seed", "current_t",
                "requested_horizon", "horizon"}
    missing = required - set(data)
    if missing:
        raise ValueError(f"pair fields missing: {sorted(missing)}")
    records = {}
    for group in np.unique(data["group"]):
        _, values = _group_values(
            data, group, ("source", "seed", "current_t", "requested_horizon", "horizon",
                          "event_index", "family"))
        source = int(values["source"])
        records[int(group)] = {
            "group": int(group), "source": source,
            "source_file": str(data["source_files"][source]), "seed": int(values["seed"]),
            "current_t": round(float(values["current_t"]), 4),
            "requested_horizon": round(float(values["requested_horizon"]), 4),
            "horizon": round(float(values["horizon"]), 4),
            "event_index": int(values["event_index"]),
            "family": str(data["family_names"][int(values["family"])]),
        }
    return records


def build_pair_index(data, strict=False):
    records = _records(data)
    source_paths = [str(value) for value in data["source_files"]]
    source_by_path = {path: index for index, path in enumerate(source_paths)}
    static_by_key = {}
    for group, record in records.items():
        path = record["source_file"]
        if _static_source(path) == PurePosixPath(path):
            key = (record["source"], record["seed"], record["current_t"],
                   record["requested_horizon"], record["horizon"])
            static_by_key[key] = group
    result = {}
    for group, record in records.items():
        static_path = _static_source(record["source_file"])
        if static_path is None or static_path == PurePosixPath(record["source_file"]):
            continue
        static_source = source_by_path.get(str(static_path))
        if static_source is None:
            raise ValueError(f"missing static source: {static_path}")
        key = (static_source, record["seed"], record["current_t"],
               record["requested_horizon"], record["horizon"])
        if key not in static_by_key:
            if strict:
                raise ValueError(f"missing static group or horizon mismatch: {key}")
            continue
        result[group] = static_by_key[key]
    return result


def _aligned_cells(data, group):
    indices = np.flatnonzero(data["group"] == group)
    indices = indices[np.argsort(data["cell_index"][indices])]
    if len(np.unique(data["cell_index"][indices])) != len(indices):
        raise ValueError(f"duplicate cell_index in group {group}")
    return indices


def _mean(rows, key, none_if_empty=False):
    if not rows and none_if_empty:
        return None
    return float(np.mean([row[key] for row in rows])) if rows else 0.0


def _aggregate(rows, candidates):
    matched = len(rows)
    candidate_count = len(candidates)
    zero_rows = [row for row in rows if row["zero_effect"]]
    return {
        "destination_mae": _mean(rows, "destination_mae"),
        "destination_tv": _mean(rows, "destination_tv"),
        "speed_mae": _mean(rows, "speed_mae"), "vx_mae": _mean(rows, "vx_mae"),
        "vz_mae": _mean(rows, "vz_mae"), "density_mae": _mean(rows, "density_mae"),
        "true_effect_tv": _mean(rows, "true_effect_tv"),
        "zero_effect_pairs": len(zero_rows),
        "zero_effect_predicted_tv": _mean(zero_rows, "predicted_effect_tv", none_if_empty=True),
        "pair_count": matched, "candidate_intervention_groups": candidate_count,
        "unmatched_intervention_groups": candidate_count - matched,
        "pair_coverage": matched / candidate_count if candidate_count else 0.0,
        "schedule_effect": "cumulative",
    }


def paired_metrics(data, prediction):
    records = _records(data)
    pairs = build_pair_index(data)
    candidates = [
        record for record in records.values()
        if _static_source(record["source_file"]) is not None
        and _static_source(record["source_file"]) != PurePosixPath(record["source_file"])
    ]
    rows = []
    for intervention_group, static_group in pairs.items():
        ii = _aligned_cells(data, intervention_group)
        si = _aligned_cells(data, static_group)
        if not np.array_equal(data["cell_index"][ii], data["cell_index"][si]):
            raise ValueError("paired cells are not aligned")
        n_exits = data["future"].shape[1] - 4
        true_delta = data["future"][ii] - data["future"][si]
        pred_delta = {
            "destination": prediction["destination"][ii] - prediction["destination"][si],
            "speed": prediction["speed"][ii] - prediction["speed"][si],
            "vx": prediction["vx"][ii] - prediction["vx"][si],
            "vz": prediction["vz"][ii] - prediction["vz"][si],
            "density": prediction["density"][ii] - prediction["density"][si],
        }
        destination_error = pred_delta["destination"] - true_delta[:, :n_exits]
        speed_error = pred_delta["speed"] - true_delta[:, n_exits]
        vx_error = pred_delta["vx"] - true_delta[:, n_exits + 1]
        vz_error = pred_delta["vz"] - true_delta[:, n_exits + 2]
        density_error = pred_delta["density"] - true_delta[:, n_exits + 3]
        zero_effect = bool(np.all(np.abs(true_delta) <= 1e-6))
        rows.append({
            "intervention_group": int(intervention_group), "static_group": int(static_group),
            "destination_mae": float(np.abs(destination_error).mean()),
            "destination_tv": float(0.5 * np.abs(destination_error).sum(axis=1).mean()),
            "speed_mae": float(np.abs(speed_error).mean()),
            "vx_mae": float(np.abs(vx_error).mean()), "vz_mae": float(np.abs(vz_error).mean()),
            "density_mae": float(np.abs(density_error).mean()),
            "zero_effect": zero_effect,
            "true_effect_tv": float(0.5 * np.abs(true_delta[:, :n_exits]).sum(axis=1).mean()),
            "predicted_effect_tv": float(0.5 * np.abs(pred_delta["destination"]).sum(axis=1).mean()),
            "event_index": records[intervention_group]["event_index"],
            "family": records[intervention_group]["family"],
            "requested_horizon": records[intervention_group]["requested_horizon"],
        })
    matched_groups = set(pairs)
    unmatched = []
    for record in candidates:
        if record["group"] not in matched_groups:
            unmatched.append({**record, "reason": "no_exact_static_observation"})

    def selected(key, value):
        selected_candidates = [row for row in candidates if row[key] == value]
        selected_rows = [row for row in rows if row[key] == value]
        return _aggregate(selected_rows, selected_candidates)

    result = {"overall": _aggregate(rows, candidates)}
    result["active"] = _aggregate(
        [row for row in rows if row["event_index"] >= 0],
        [row for row in candidates if row["event_index"] >= 0])
    for horizon in sorted({row["requested_horizon"] for row in candidates}):
        result[f"h={horizon:g}"] = selected("requested_horizon", horizon)
    for family in sorted({row["family"] for row in candidates}):
        result[f"family={family}"] = selected("family", family)
    for event_index in sorted({row["event_index"] for row in candidates}):
        result[f"event={event_index}"] = selected("event_index", event_index)
    result["unmatched_manifest"] = unmatched
    return result


def paired_verdict(model, persistence):
    not_evaluable = [name for name in ("overall", "active")
                     if name not in model or name not in persistence
                     or model[name]["pair_count"] <= 0]
    if "overall" in model and model["overall"]["zero_effect_pairs"] <= 0:
        not_evaluable.append("zero_effect")
    if not_evaluable:
        return {"pass": False, "not_evaluable": sorted(set(not_evaluable))}
    gains = {
        key: float(persistence["overall"][key] - model["overall"][key])
        for key in ("destination_mae", "speed_mae", "density_mae")
    }
    active_gains = {
        key: float(persistence["active"][key] - model["active"][key])
        for key in ("destination_mae", "speed_mae", "density_mae")
    }
    return {
        "pass": all(value > 0.0 for value in (*gains.values(), *active_gains.values())),
        "not_evaluable": [], "gains": gains, "active_gains": active_gains,
        "schedule_effect": "cumulative", "person_causal_claim": False,
    }
