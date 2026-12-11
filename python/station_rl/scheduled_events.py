import math

import numpy as np

from station_rl.hotspot_policies import _static_acts


def materialize_events(events, geometry):
    exits, signs = _load_geometry_from_mapping(geometry)
    actions = _static_acts(exits, signs)
    targets = {
        sign["id"]: exits[int(action)]["id"]
        for sign, action in zip(signs, actions)
    }
    result = []
    for event in events:
        t = float(event["t"])
        effective_t = float(math.ceil((t - 1e-9) / 2.0) * 2.0)
        sign_id = event["sign_id"]
        old_target = targets[sign_id]
        new_target = event["target_exit"]
        if old_target == new_target:
            raise ValueError(f"事件没有改变牌向:{sign_id} -> {new_target}")
        result.append({
            "t": t, "effective_t": effective_t, "sign_id": sign_id,
            "old_target": old_target, "new_target": new_target,
        })
        targets[sign_id] = new_target
    return result


def _load_geometry_from_mapping(geometry):
    exits = sorted(geometry["exits"], key=lambda item: item["id"])
    signs = sorted(geometry["signs"], key=lambda item: item["id"])
    return exits, signs


def _single_episode(actions, length):
    array = np.asarray(actions, dtype=np.int64)
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2:
        raise ValueError(f"动作必须是[T,n_signs]:{array.shape}")
    length = int(np.asarray(length).reshape(-1)[0])
    if not 0 < length <= len(array):
        raise ValueError(f"有效长度越界:{length}/{len(array)}")
    return array, length


def validate_scheduled_actions(static_actions, static_length, intervention_actions,
                               intervention_length, events, sign_ids, exit_ids):
    static, static_length = _single_episode(static_actions, static_length)
    intervention, intervention_length = _single_episode(intervention_actions, intervention_length)
    if static.shape[1] != len(sign_ids) or intervention.shape[1] != len(sign_ids):
        raise ValueError("动作列与标志牌顺序不一致")
    sign_indices = {sign_id: index for index, sign_id in enumerate(sign_ids)}
    exit_indices = {exit_id: index for index, exit_id in enumerate(exit_ids)}
    initial = static[0].copy()
    expected = initial.copy()
    by_macro = {}
    for event in events:
        macro = int(round(float(event["effective_t"]) / 2.0))
        by_macro.setdefault(macro, []).append(event)
    max_length = max(static_length, intervention_length)
    for macro in range(max_length):
        static_action = static[min(macro, static_length - 1)]
        if not np.array_equal(static_action, initial):
            raise ValueError(f"static动作不是常量:macro={macro}")
        for event in by_macro.get(macro, []):
            expected[sign_indices[event["sign_id"]]] = exit_indices[event["new_target"]]
        actual = intervention[min(macro, intervention_length - 1)]
        if not np.array_equal(actual, expected):
            changed = np.flatnonzero(actual != expected)
            sign_id = sign_ids[int(changed[0])]
            raise ValueError(
                f"动作与计划不一致:macro={macro},t={2 * macro},sign={sign_id},"
                f"actual={actual.tolist()},expected={expected.tolist()}")
    return events


def validate_observed_schedule(rows, events, initial_targets=None):
    if not rows:
        raise ValueError("没有可验证的观测行")
    first = rows[0]["cells"]
    sign_ids = list(first["sign_ids"])
    exit_ids = list(first["exit_ids"])
    sign_indices = {sign_id: index for index, sign_id in enumerate(sign_ids)}
    exit_indices = {exit_id: index for index, exit_id in enumerate(exit_ids)}
    initial = np.asarray(
        first["sign_targets"] if initial_targets is None else initial_targets,
        dtype=np.int64)
    initialised_signs = set()
    for event in events:
        if any(row.get("action_events") != events for row in rows):
            raise ValueError("观测行的事件元数据不一致")
        sign_id = event["sign_id"]
        if sign_id not in initialised_signs:
            sign_index = sign_indices[sign_id]
            old_target = exit_indices[event["old_target"]]
            if initial_targets is None:
                initial[sign_index] = old_target
            elif initial[sign_index] != old_target:
                raise ValueError(f"事件旧牌向与动作基线不一致:{sign_id}")
            initialised_signs.add(sign_id)
    for event in events:
        effective_t = float(event["effective_t"])
        if not any(float(row["t"]) > effective_t for row in rows):
            raise ValueError(f"没有事件后的观测:{event['sign_id']}@{effective_t}")
    for row in rows:
        if initial_targets is not None and float(row["t"]) <= 0.0:
            continue
        cells = row["cells"]
        if list(cells["sign_ids"]) != sign_ids or list(cells["exit_ids"]) != exit_ids:
            raise ValueError("观测中的标志牌或出口顺序发生变化")
        expected = initial.copy()
        boundary_targets = {}
        t = float(row["t"])
        for event in events:
            effective_t = float(event["effective_t"])
            sign_index = sign_indices[event["sign_id"]]
            if effective_t < t - 1e-6:
                expected[sign_index] = exit_indices[event["new_target"]]
            elif abs(effective_t - t) <= 1e-6:
                boundary_targets[sign_index] = exit_indices[event["new_target"]]
        actual = np.asarray(cells["sign_targets"], dtype=np.int64)
        mismatched = [
            index for index in range(len(sign_ids))
            if actual[index] != expected[index]
            and actual[index] != boundary_targets.get(index, expected[index])
        ]
        if mismatched:
            sign_id = sign_ids[mismatched[0]]
            raise ValueError(
                f"实际牌向与计划不一致:t={t},sign={sign_id},"
                f"actual={actual.tolist()},expected={expected.tolist()}")
    observed_events = []
    for event in events:
        effective_t = float(event["effective_t"])
        sign_index = sign_indices[event["sign_id"]]
        target = exit_indices[event["new_target"]]
        observations = [
            float(row["t"]) for row in rows
            if float(row["t"]) >= effective_t - 1e-6
            and int(row["cells"]["sign_targets"][sign_index]) == target
        ]
        if not observations:
            raise ValueError(f"没有实际改牌观测:{event['sign_id']}@{effective_t}")
        observed_events.append({**event, "observed_t": min(observations)})
    return observed_events


def scheduled_rows_equal(a, b, events):
    if len(a) != len(b):
        return False
    for older, newer in zip(a, b):
        if older["t"] != newer["t"]:
            return False
        if (older.get("persons") != newer.get("persons")
                or older.get("action_events") != newer.get("action_events")):
            return False
        cells_a = older["cells"]
        cells_b = newer["cells"]
        if cells_a.keys() != cells_b.keys():
            return False
        if any(cells_a[key] != cells_b[key]
               for key in cells_a if key not in {"sign_targets", "sign_ids"}):
            return False
        if cells_a.get("sign_ids") != cells_b.get("sign_ids"):
            return False
        targets_a = cells_a["sign_targets"]
        targets_b = cells_b["sign_targets"]
        if len(targets_a) != len(targets_b):
            return False
        allowed = {
            event["sign_id"] for event in events
            if abs(float(event["effective_t"]) - float(older["t"])) <= 1e-6
        }
        allowed_indices = {
            index for index, sign_id in enumerate(cells_a["sign_ids"])
            if sign_id in allowed
        }
        if any(index not in allowed_indices and targets_a[index] != targets_b[index]
               for index in range(len(targets_a))):
            return False
    return True
