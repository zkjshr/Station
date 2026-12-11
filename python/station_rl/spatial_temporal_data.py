import numpy as np

from station_rl.field_response_data import normalise_cells
from station_rl.sign_response import load_rows


def grid_topology(cells):
    grid = cells["grid"]
    nx, nz = int(grid["nx"]), int(grid["nz"])
    n = nx * nz
    connect = np.asarray(cells["connect"], dtype=np.float32).reshape(n, 2)
    indices = np.arange(n)
    east, north = connect[:, 0], connect[:, 1]
    neighbor_indices = np.column_stack([
        indices + 1, indices - 1, indices + nx, indices - nx,
    ])
    weights = np.column_stack([
        east, np.roll(east, 1), north, np.roll(north, nx),
    ]).astype(np.float32)
    invalid = (
        ((indices % nx) == 0)[:, None] & (np.arange(4)[None, :] == 1)
        | ((indices % nx) == nx - 1)[:, None] & (np.arange(4)[None, :] == 0)
        | ((indices // nx) == 0)[:, None] & (np.arange(4)[None, :] == 3)
        | ((indices // nx) == nz - 1)[:, None] & (np.arange(4)[None, :] == 2)
    )
    weights[invalid] = 0.0
    neighbor_indices = np.clip(neighbor_indices, 0, n - 1)
    cell = np.full(n, float(grid["cell"]), dtype=np.float32)
    return neighbor_indices.astype(np.int64), weights, cell


def neighbor_state(cells):
    state = normalise_cells(cells)
    neighbor_indices, weights, _ = grid_topology(cells)
    neighbors = state[neighbor_indices]
    numerator = (neighbors * weights[:, :, None]).sum(axis=1)
    denominator = weights.sum(axis=1, keepdims=True)
    result = np.zeros_like(state)
    np.divide(numerator, denominator, out=result, where=denominator > 0.0)
    return result.astype(np.float32)


def history_grid(rows, current_index):
    grid = rows[current_index]["cells"]["grid"]
    n_cells = int(grid["nx"]) * int(grid["nz"])
    current_t = float(rows[current_index]["t"])
    result = np.zeros((n_cells, 2, 10), dtype=np.float32)
    for offset, history_index in enumerate((current_index - 2, current_index - 1)):
        if history_index < 0:
            result[:, offset, :8] = normalise_cells(rows[current_index]["cells"])
            continue
        result[:, offset, :8] = normalise_cells(rows[history_index]["cells"])
        result[:, offset, 8] = current_t - float(rows[history_index]["t"])
        result[:, offset, 9] = 1.0
    return result


def history_state(rows, current_index, cell_index=0):
    return history_grid(rows, current_index)[cell_index]


def build_spatial_temporal_delta(base, roots):
    del roots
    n = len(base["X"])
    neighbor = np.zeros((n, 8), dtype=np.float16)
    history = np.zeros((n, 2, 10), dtype=np.float16)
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
            current_index = int(np.argmin(np.abs(times - current_t)))
            if abs(float(times[current_index]) - current_t) > 1e-3:
                raise ValueError(f"history current observation not found: {path}@{current_t}")
            neighbor[indices] = neighbor_state(rows[current_index]["cells"])
            history[indices] = history_grid(rows, current_index)
    return {"neighbor_features": neighbor, "history_features": history}
