import numpy as np
import torch

from station_rl.field_response_data import transition_masks
from station_rl.person_response_eval import evaluate_person
from station_rl.person_to_grid import project_people_to_grid
from station_rl.person_transition_data import switch_from_destination


def predict_transition(model, data, mean, std, device="cpu", batch_size=2048):
    device = torch.device(device)
    model = model.to(device)
    model.eval()
    count = len(data["base"])
    result = {
        "destination": np.empty((count, data["exits"].shape[1] + 2), dtype=np.float32),
        "direct": np.empty(count, dtype=np.float32),
        "velocity": np.empty((count, 2), dtype=np.float32),
        "active_weight": np.empty(count, dtype=np.float32),
    }
    with torch.no_grad():
        for start in range(0, count, batch_size):
            indices = np.arange(start, min(start + batch_size, count))
            output = model(
                torch.from_numpy((data["base"][indices] - mean["base"]) / std["base"]).float().to(device),
                torch.from_numpy((data["signs"][indices] - mean["signs"]) / std["signs"]).float().to(device),
                torch.from_numpy((data["exits"][indices] - mean["exits"]) / std["exits"]).float().to(device),
                torch.from_numpy(data["current_velocity"][indices]).float().to(device),
                sign_mask=(torch.from_numpy(data["sign_mask"][indices]).bool().to(device)
                           if "sign_mask" in data else None),
                exit_mask=(torch.from_numpy(data["exit_mask"][indices]).bool().to(device)
                           if "exit_mask" in data else None))
            result["destination"][indices] = torch.softmax(output["destination_logits"], dim=1).cpu().numpy()
            result["direct"][indices] = torch.sigmoid(output["response_logit"]).cpu().numpy()
            result["velocity"][indices] = output["velocity"].cpu().numpy()
            if "remaining_delay" in output:
                if "remaining_delay" not in result:
                    result["remaining_delay"] = np.empty(count, dtype=np.float32)
                result["remaining_delay"][indices] = output["remaining_delay"].cpu().numpy()
    result["active_weight"] = 1.0 - result["destination"][:, -1]
    current = data["current_target"]
    stay_index = np.where(current >= 0, current, data["exits"].shape[1])
    stay = result["destination"][np.arange(count), stay_index]
    result["switch"] = np.clip(1.0 - stay - result["destination"][:, -1], 0.0, 1.0)
    raw_position = data["current_position"] + result["velocity"] * data["horizon"][:, None]
    group = data["group"]
    lower_x = data["grid_ox"][group] + 0.45
    upper_x = data["grid_ox"][group] + data["grid_nx"][group] * data["grid_cell"][group] - 0.45
    lower_z = data["grid_oz"][group] + 0.45
    upper_z = data["grid_oz"][group] + data["grid_nz"][group] * data["grid_cell"][group] - 0.45
    if np.any(lower_x > upper_x) or np.any(lower_z > upper_z):
        raise ValueError("grid is too small for the physical boundary margin")
    result["position"] = np.column_stack([
        np.clip(raw_position[:, 0], lower_x, upper_x),
        np.clip(raw_position[:, 1], lower_z, upper_z),
    ]).astype(np.float32)
    result["boundary_clamped"] = np.any(result["position"] != raw_position, axis=1)
    result["boundary_clamp_distance"] = np.linalg.norm(raw_position - result["position"], axis=1)
    return result


def _velocity_metrics(data, prediction, mask):
    mask = mask & data["future_active"]
    if not mask.any():
        return {"count": 0, "model_mae": 0.0, "persistence_mae": 0.0, "ratio": None}
    actual = data["future_velocity"][mask]
    model = np.abs(prediction["velocity"][mask] - actual).mean()
    baseline = np.abs(data["current_velocity"][mask] - actual).mean()
    return {"count": int(mask.sum()), "model_mae": float(model),
            "persistence_mae": float(baseline), "ratio": float(model / max(baseline, 1e-12))}


def _current_destination_scores(data, direct):
    count = len(data["base"])
    exits = data["exits"].shape[1]
    destination = np.zeros((count, exits + 2), dtype=np.float32)
    current = data["current_target"]
    valid = current >= 0
    destination[np.flatnonzero(valid), current[valid]] = 1.0
    destination[~valid, exits] = 1.0
    return {"destination": destination, "direct": direct.astype(np.float32),
            "switch": np.zeros(count, dtype=np.float32),
            "remaining_delay": np.zeros(count, dtype=np.float32)}


def _event_phase(data, index):
    if "event_count" in data:
        static = int(data["event_count"][index]) == 0
    else:
        static = str(data["arm_names"][data["arm"][index]]) in {"static", "static_c0"}
    if static:
        return "static"
    return "post" if int(data["event_index"][index]) >= 0 else "pre"


def _density_records(data, prediction, model, mean, std, device="cpu"):
    records = []
    for group in np.unique(data["group"]):
        indices = np.flatnonzero(data["group"] == group)
        current = data[f"group_current_{group}"]
        future = data[f"group_future_{group}"]
        area = data[f"group_area_{group}"]
        grid = {"nx": int(data["grid_nx"][group]), "nz": int(data["grid_nz"][group]),
                "cell": float(data["grid_cell"][group]),
                "ox": float(data["grid_ox"][group]), "oz": float(data["grid_oz"][group])}
        walkable = area / (float(grid["cell"]) ** 2)
        observed_mask = transition_masks(current, future, area)["density"]
        full_data = {
            "base": data[f"group_eval_base_{group}"], "signs": data[f"group_eval_signs_{group}"],
            "exits": data[f"group_eval_exits_{group}"],
            "current_velocity": data[f"group_eval_velocity_{group}"],
            "current_position": data[f"group_eval_position_{group}"],
            "current_target": data[f"group_eval_target_{group}"],
            "group": np.zeros(len(data[f"group_eval_position_{group}"]), dtype=np.int32),
            "horizon": np.full(len(data[f"group_eval_position_{group}"]),
                               float(data["horizon"][indices[0]]), dtype=np.float32),
        }
        for key in ("grid_nx", "grid_nz", "grid_cell", "grid_ox", "grid_oz"):
            full_data[key] = np.full(len(full_data["base"]), data[key][group])
        full_prediction = predict_transition(model, full_data, mean, std, device, batch_size=4096)
        projected = project_people_to_grid(
            torch.from_numpy(full_prediction["position"]).float(), grid,
            torch.from_numpy(walkable).float(), method="straight_through",
            person_weights=torch.from_numpy(full_prediction["active_weight"]).float())
        difference = projected["density"].numpy() - future[:, -1]
        predicted_count = projected["count"].numpy()
        mask = (observed_mask | (predicted_count > 1e-6)) & (area > 0.0)
        predicted_only = (predicted_count > 1e-6) & (area > 0.0) & (
            (current[:, -1] + future[:, -1]) <= 1e-6)
        indices_grid = np.arange(len(walkable))
        centers = np.column_stack([
            float(grid["ox"]) + (indices_grid % int(grid["nx"]) + 0.5) * float(grid["cell"]),
            float(grid["oz"]) + (indices_grid // int(grid["nx"]) + 0.5) * float(grid["cell"]),
        ])
        exits = data[f"group_exits_{group}"]
        distance = (np.linalg.norm(centers[:, None, :] - exits[None, :, :], axis=2).min(axis=1)
                    if len(exits) else np.full(len(walkable), np.inf))
        row = {"group": int(group), "family": int(data["family"][indices[0]]),
               "seed": int(data["seed"][indices[0]]),
               "requested_horizon": float(data["requested_horizon"][indices[0]]),
               "event_index": int(data["event_index"][indices[0]]),
               "arm": int(data["arm"][indices[0]]),
               "current_t": float(data["current_t"][indices[0]]),
               "phase": _event_phase(data, int(indices[0])),
               "boundary_clamped": int(full_prediction["boundary_clamped"].sum()),
               "max_clamp_distance_m": float(full_prediction["boundary_clamp_distance"].max())
               if len(full_prediction["position"]) else 0.0}
        baseline_difference = current[:, -1] - future[:, -1]
        for name, selected in (("all", mask), ("near_exit", mask & (distance <= 10.0)),
                               ("far_from_exit", mask & (distance > 10.0))):
            only_predicted = selected & predicted_only
            common = area > 0.0
            if name == "near_exit":
                common &= distance <= 10.0
            elif name == "far_from_exit":
                common &= distance > 10.0
            row[name] = {"absolute": float(np.abs(difference[selected]).sum()),
                         "bias": float(difference[selected].sum()), "count": int(selected.sum()),
                         "evaluation_people": len(full_prediction["position"]),
                         "persistence_absolute": float(np.abs(baseline_difference[selected]).sum()),
                         "persistence_bias": float(baseline_difference[selected].sum()),
                         "predicted_only_count": int(only_predicted.sum()),
                         "predicted_only_absolute": float(np.abs(difference[only_predicted]).sum()),
                         "persistence_predicted_only_absolute": float(
                             np.abs(baseline_difference[only_predicted]).sum()),
                         "common_count": int(common.sum()),
                         "common_absolute": float(np.abs(difference[common]).sum()),
                         "common_bias": float(difference[common].sum()),
                         "persistence_common_absolute": float(np.abs(baseline_difference[common]).sum()),
                         "persistence_common_bias": float(baseline_difference[common].sum()),
                         "common_predicted_only_count": int((common & predicted_only).sum()),
                         "common_predicted_only_absolute": float(
                             np.abs(difference[common & predicted_only]).sum())}
        records.append(row)
    return records


def _aggregate_density(records, selected, persistence=False):
    output = {}
    absolute_key = "persistence_absolute" if persistence else "absolute"
    bias_key = "persistence_bias" if persistence else "bias"
    for name in ("all", "near_exit", "far_from_exit"):
        count = sum(row[name]["count"] for row in records if selected(row))
        absolute = sum(row[name][absolute_key] for row in records if selected(row))
        bias = sum(row[name][bias_key] for row in records if selected(row))
        predicted_key = "persistence_predicted_only_absolute" if persistence else "predicted_only_absolute"
        predicted_only_count = (0 if persistence else
                                sum(row[name]["predicted_only_count"] for row in records if selected(row)))
        predicted_only_absolute = sum(row[name][predicted_key] for row in records if selected(row))
        common_count = sum(row[name]["common_count"] for row in records if selected(row))
        common_key = "persistence_common_absolute" if persistence else "common_absolute"
        common_bias_key = "persistence_common_bias" if persistence else "common_bias"
        common_absolute = sum(row[name][common_key] for row in records if selected(row))
        common_baseline = sum(row[name]["persistence_common_absolute"] for row in records if selected(row))
        common_bias = sum(row[name][common_bias_key] for row in records if selected(row))
        common_only_count = (0 if persistence else
                             sum(row[name]["common_predicted_only_count"] for row in records if selected(row)))
        common_only_absolute = sum(row[name]["persistence_predicted_only_absolute" if persistence else "common_predicted_only_absolute"]
                                   for row in records if selected(row))
        output[name] = {"density_mae": absolute / max(count, 1),
                        "density_bias": bias / max(count, 1), "count": count,
                        "predicted_only_count": predicted_only_count,
                        "predicted_only_absolute": predicted_only_absolute,
                        "predicted_only_density_mae": predicted_only_absolute / max(count, 1),
                        "all_walkable": {
                            "count": common_count,
                            "density_mae": common_absolute / max(common_count, 1),
                            "persistence_density_mae": common_baseline / max(common_count, 1),
                            "density_bias": common_bias / max(common_count, 1),
                            "ratio": common_absolute / max(common_baseline, 1e-12),
                            "predicted_only_count": common_only_count,
                            "predicted_only_absolute": common_only_absolute}}
    return output


def _aggregate_boundary(records, selected):
    chosen = [row for row in records if selected(row)]
    return {"clamped_people": sum(row["boundary_clamped"] for row in chosen),
            "evaluation_people": sum(row["all"]["evaluation_people"] for row in chosen),
            "max_clamp_distance_m": max((row["max_clamp_distance_m"] for row in chosen), default=0.0)}


def _short_post_density_gate(density):
    short = {}
    for horizon in (.5, 1.0, 2.0):
        key = f"h={horizon:g}"
        phase_key = f"post|{key}"
        model = density["model"]["by_phase_horizon"].get(phase_key, {}).get("all", {})
        baseline = density["persistence"]["by_phase_horizon"].get(phase_key, {}).get("all", {})
        count = int(model.get("count", 0))
        evaluated = count > 0 and int(baseline.get("count", 0)) == count
        ratio = model["density_mae"] / max(baseline["density_mae"], 1e-12) if evaluated else None
        common_model = model.get("all_walkable", {})
        common_baseline = baseline.get("all_walkable", {})
        common_count = int(common_model.get("count", 0))
        common_evaluated = common_count > 0 and int(common_baseline.get("count", 0)) == common_count
        common_ratio = (common_model["density_mae"] / max(common_baseline["density_mae"], 1e-12)
                        if common_evaluated else None)
        short[key] = {"model_density_mae": model.get("density_mae"),
                      "persistence_density_mae": baseline.get("density_mae"),
                      "ratio": ratio, "count": count, "evaluated": evaluated,
                      "all_walkable": {"model_density_mae": common_model.get("density_mae"),
                                       "persistence_density_mae": common_baseline.get("density_mae"),
                                       "ratio": common_ratio, "count": common_count,
                                       "evaluated": common_evaluated,
                                       "pass": bool(common_evaluated and common_ratio <= 1.05)},
                      "pass": bool(evaluated and ratio <= 1.05 and common_evaluated and common_ratio <= 1.05)}
    return short, all(short.get(key, {}).get("pass", False) for key in ("h=0.5", "h=1", "h=2"))


def _person_layer_gates(person, persistence, eligible, always_no):
    layers = {}
    for name, row in person.items():
        if not name.startswith(("h=", "family=", "seed=", "direction=", "action-", "post-", "event_elapsed=")):
            continue
        direct_evaluated = row["direct_count"] > 0 and row["direct_positives"] > 0
        direct_ok = None
        if direct_evaluated:
            direct_ok = bool(row["known_coverage"] >= .8
                             and row["direct_f1"] > eligible[name]["direct_f1"]
                             and row["direct_f1"] > always_no[name]["direct_f1"])
        no_contact_evaluated = row["no_contact_count"] > 0
        eligible_f1 = eligible[name]["direct_f1"]
        ceiling_tie = bool(direct_evaluated and row["direct_f1"] == eligible_f1
                           and (eligible_f1 == 1.0
                                or (eligible_f1 == 0.0 and always_no[name]["direct_f1"] == 0.0)))
        layers[name] = {
            "count": row["count"], "destination_ok": bool(
                row["destination_macro_f1"] > persistence[name]["destination_macro_f1"]),
            "direct_evaluated": direct_evaluated, "direct_ok": direct_ok,
            "ceiling_tie": ceiling_tie,
            "direct_positives": row["direct_positives"],
            "no_contact_evaluated": no_contact_evaluated,
            "no_contact_ok": bool(row["no_contact_fpr"] <= .25) if no_contact_evaluated else None,
        }
    destination_ok = bool(layers) and all(row["destination_ok"] for row in layers.values())
    evaluated_direct = [row for row in layers.values() if row["direct_evaluated"]]
    direct_ok = bool(evaluated_direct) and all(row["direct_ok"] for row in evaluated_direct)
    evaluated_no_contact = [row for row in layers.values() if row["no_contact_evaluated"]]
    no_contact_ok = all(row["no_contact_ok"] for row in evaluated_no_contact)
    return layers, bool(destination_ok), bool(direct_ok), bool(no_contact_ok)


def _short_velocity_gate(velocity):
    short = {}
    for horizon in (.5, 1.0, 2.0):
        key = f"h={horizon:g}"
        if key not in velocity:
            continue
        row = velocity[key]
        short[key] = {"model_mae": row["model_mae"],
                      "persistence_mae": row["persistence_mae"],
                      "ratio": row["ratio"], "pass": row["ratio"] <= 1.05}
    return short, all(short.get(key, {}).get("pass", False) for key in ("h=0.5", "h=1", "h=2"))


def evaluate_transition(model, data, mean, std, device="cpu"):
    if "switch" not in data:
        data = dict(data)
        data["switch"] = switch_from_destination(
            data["destination"], data["current_target"], data["exits"].shape[1])
    if "remaining_delay" not in data or "event_delay" not in data:
        raise ValueError("response delay targets are missing; rebuild the transition cache")
    prediction = predict_transition(model, data, mean, std, device)
    scores = {"destination": prediction["destination"], "direct": prediction["direct"],
              "switch": prediction["switch"],
              "remaining_delay": prediction.get(
                  "remaining_delay", np.zeros(len(data["base"]), dtype=np.float32))}
    all_rows = np.ones(len(data["base"]), dtype=bool)
    velocity = {"overall": _velocity_metrics(data, prediction, all_rows)}
    horizons = sorted(set(float(value) for value in data["requested_horizon"]))
    for horizon in horizons:
        velocity[f"h={horizon:g}"] = _velocity_metrics(
            data, prediction, data["requested_horizon"] == horizon)
    for code, family in enumerate(data["family_names"]):
        mask = data["family"] == code
        velocity[f"family={family}"] = _velocity_metrics(data, prediction, mask)
        for horizon in horizons:
            velocity[f"family={family}|h={horizon:g}"] = _velocity_metrics(
                data, prediction, mask & (data["requested_horizon"] == horizon))
    for seed in sorted(set(int(value) for value in data["seed"])):
        mask = data["seed"] == seed
        velocity[f"seed={seed}"] = _velocity_metrics(data, prediction, mask)
        for horizon in horizons:
            velocity[f"seed={seed}|h={horizon:g}"] = _velocity_metrics(
                data, prediction, mask & (data["requested_horizon"] == horizon))
    for code, direction in enumerate(data.get("direction_names", [])):
        mask = data["direction"] == code
        velocity[f"direction={direction}"] = _velocity_metrics(data, prediction, mask)
        for horizon in horizons:
            velocity[f"direction={direction}|h={horizon:g}"] = _velocity_metrics(
                data, prediction, mask & (data["requested_horizon"] == horizon))
    for label, mask in (("direct", data["direct_known"] & (data["direct"] > 0.5)),
                        ("non_direct", data["direct_known"] & (data["direct"] <= 0.5))):
        velocity[f"response={label}"] = _velocity_metrics(data, prediction, mask)
        for horizon in horizons:
            velocity[f"response={label}|h={horizon:g}"] = _velocity_metrics(
                data, prediction, mask & (data["requested_horizon"] == horizon))
    person = evaluate_person(data, scores)
    persistence = evaluate_person(data, _current_destination_scores(data, np.zeros(len(data["base"]), dtype=bool)))
    eligible = evaluate_person(data, _current_destination_scores(data, data["eligible"]))
    always_no = evaluate_person(data, _current_destination_scores(data, np.zeros(len(data["base"]), dtype=bool)))
    density_records = _density_records(data, prediction, model, mean, std, device)
    full_boundary = {"margin_m": .45, "scope": "all_current_people_per_group",
                     "unit": "person_group_predictions",
                     "overall": _aggregate_boundary(density_records, lambda row: True),
                     "by_horizon": {}, "by_seed": {}}
    for horizon in sorted(set(row["requested_horizon"] for row in density_records)):
        full_boundary["by_horizon"][f"h={horizon:g}"] = _aggregate_boundary(
            density_records, lambda row, horizon=horizon: row["requested_horizon"] == horizon)
    for seed in sorted(set(row["seed"] for row in density_records)):
        full_boundary["by_seed"][str(seed)] = _aggregate_boundary(
            density_records, lambda row, seed=seed: row["seed"] == seed)
    density = {"model": {}, "persistence": {}}
    for is_persistence in (False, True):
        target = density["persistence"] if is_persistence else density["model"]
        target["overall"] = _aggregate_density(density_records, lambda row: True, is_persistence)
        target["by_horizon"] = {}
        target["by_family"] = {}
        target["by_seed"] = {}
        target["by_phase"] = {}
        target["by_phase_horizon"] = {}
        for phase in ("static", "pre", "post"):
            target["by_phase"][phase] = _aggregate_density(
                density_records, lambda row, phase=phase: row["phase"] == phase, is_persistence)
            for horizon in sorted(set(row["requested_horizon"] for row in density_records)):
                target["by_phase_horizon"][f"{phase}|h={horizon:g}"] = _aggregate_density(
                    density_records,
                    lambda row, phase=phase, horizon=horizon: (
                        row["phase"] == phase and row["requested_horizon"] == horizon),
                    is_persistence)
        for horizon in sorted(set(row["requested_horizon"] for row in density_records)):
            target["by_horizon"][f"h={horizon:g}"] = _aggregate_density(
                density_records, lambda row, horizon=horizon: row["requested_horizon"] == horizon, is_persistence)
        for code, family in enumerate(data["family_names"]):
            target["by_family"][str(family)] = _aggregate_density(
                density_records, lambda row, code=code: row["family"] == code, is_persistence)
        for seed in sorted(set(row["seed"] for row in density_records)):
            target["by_seed"][str(seed)] = _aggregate_density(
                density_records, lambda row, seed=seed: row["seed"] == seed, is_persistence)
    short_density = {}
    for horizon in (.5, 1.0, 2.0):
        key = f"h={horizon:g}"
        if key in density["model"]["by_horizon"]:
            actual = density["model"]["by_horizon"][key]["all"]["density_mae"]
            baseline = density["persistence"]["by_horizon"][key]["all"]["density_mae"]
            common = density["model"]["by_horizon"][key]["all"]["all_walkable"]
            short_density[key] = {"model_density_mae": actual, "persistence_density_mae": baseline,
                                  "ratio": actual / max(baseline, 1e-12),
                                  "all_walkable": {**common, "pass": common["ratio"] <= 1.05},
                                  "pass": bool(actual <= 1.05 * baseline and common["ratio"] <= 1.05)}
    response = person["overall"]
    short_velocity, velocity_ok = _short_velocity_gate(velocity)
    short_post_density, post_density_ok = _short_post_density_gate(density)
    person_layers, destination_ok, direct_ok, layered_no_contact_ok = _person_layer_gates(
        person, persistence, eligible, always_no)
    short_ok = (all(key in short_density and short_density[key]["pass"]
                    for key in ("h=0.5", "h=1", "h=2")) and post_density_ok)
    no_contact_ok = bool(response["no_contact_fpr"] <= .25 and layered_no_contact_ok)
    verdict = {
        "pass": bool(direct_ok and destination_ok and response["known_coverage"] >= .8
                     and no_contact_ok and velocity_ok and short_ok),
        "direct_f1_ok": bool(direct_ok), "destination_ok": bool(destination_ok),
        "no_contact_ok": no_contact_ok,
        "velocity_ok": bool(velocity_ok),
        "short_velocity": short_velocity,
        "short_density_ok": bool(short_ok),
        "short_density": short_density,
        "short_post_density_ok": bool(post_density_ok),
        "short_post_density": short_post_density,
        "person_layers": person_layers,
        "no_contact_fpr_limit": .25,
        "multistep_rollout_evaluated": False,
        "capacity_constrained_exit_evaluated": False,
        "response_delay_modelled": "remaining_delay" in prediction,
    }
    return {"person": person, "persistence_person": persistence, "eligible": eligible,
            "always_no": always_no, "velocity": velocity, "density": density,
            "verdict": verdict, "prediction_protocol": "active_weight=1-p_evac; no future active or future position used",
            "full_group_boundary_constraint": full_boundary,
            "boundary_constraint": {"margin_m": .45, "scope": "sampled_training_people",
                                    "clamped_people": int(prediction["boundary_clamped"].sum()),
                                    "max_clamp_distance_m": float(prediction["boundary_clamp_distance"].max()) if len(prediction["position"]) else 0.0}}
