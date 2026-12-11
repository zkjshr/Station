import numpy as np

from station_rl.sign_response import load_rows


def exit_state_features(exits):
    rows = np.asarray(exits, dtype=np.float32)
    return np.column_stack([
        rows[:, 2] / 40.0, rows[:, 3], rows[:, 4], rows[:, 5],
    ]).reshape(-1).astype(np.float32)


def exit_evac_delta(current_exits, future_exits, max_pedestrians=500):
    current = np.asarray(current_exits, dtype=np.float32)
    future = np.asarray(future_exits, dtype=np.float32)
    if current.shape != future.shape or current.ndim != 2 or current.shape[1] < 5:
        raise ValueError("exit rows must have matching [x,z,width,queue,evac,...] shape")
    return np.maximum(future[:, 4] - current[:, 4], 0.0).astype(np.float32)


def build_conservation_samples(base, roots):
    del roots
    result = dict(base)
    n = len(base["X"])
    result["exit_features"] = np.zeros((n, 16), dtype=np.float32)
    result["evac_target"] = np.zeros((n, 4), dtype=np.float32)
    result["future_alive"] = np.zeros(n, dtype=np.float32)
    source_files = [str(value) for value in base["source_files"]]
    groups = np.unique(base["group"])
    for source_index, path in enumerate(source_files):
        source_groups = [group for group in groups
                         if int(base["source"][np.flatnonzero(base["group"] == group)[0]]) == source_index]
        if not source_groups:
            continue
        rows = load_rows(path)
        times = np.asarray([row["t"] for row in rows], dtype=float)
        for group in source_groups:
            indices = np.flatnonzero(base["group"] == group)
            current_t = float(base["current_t"][indices[0]])
            horizon = float(base["horizon"][indices[0]])
            current_index = int(np.argmin(np.abs(times - current_t)))
            if abs(float(times[current_index]) - current_t) > 1e-3:
                raise ValueError(f"current observation not found: {path}@{current_t}")
            target_t = current_t + horizon
            future_index = int(np.argmin(np.abs(times - target_t)))
            if future_index <= current_index or abs(float(times[future_index]) - target_t) > 0.11:
                raise ValueError(f"future observation not found: {path}@{target_t}")
            current_cells = rows[current_index]["cells"]
            future_cells = rows[future_index]["cells"]
            if list(current_cells["exit_ids"]) != list(future_cells["exit_ids"]):
                raise ValueError("exit order changed")
            result["exit_features"][indices] = exit_state_features(current_cells["exits"])
            result["evac_target"][indices] = exit_evac_delta(
                current_cells["exits"], future_cells["exits"])
            result["future_alive"][indices] = float(
                (np.asarray(future_cells["density"]) * 25.0
                 * np.asarray(future_cells["walkable"])).sum())
    return result
