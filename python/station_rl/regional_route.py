import heapq

import numpy as np


def _cell_centers(grid):
    nx, nz = int(grid["nx"]), int(grid["nz"])
    indices = np.arange(nx * nz)
    return np.column_stack([
        float(grid["ox"]) + (indices % nx + 0.5) * float(grid["cell"]),
        float(grid["oz"]) + (indices // nx + 0.5) * float(grid["cell"]),
    ])


def compute_route_directions(grid, connect, exit_positions):
    connect = np.asarray(connect, dtype=np.float64).reshape(-1, 2)
    exit_positions = np.asarray(exit_positions, dtype=np.float64)[:, :2]
    nx, nz = int(grid["nx"]), int(grid["nz"])
    centers = _cell_centers(grid)
    adjacency = [[] for _ in range(len(centers))]
    for index, (east, north) in enumerate(connect):
        x, z = index % nx, index // nx
        for weight, dx, dz in [(east, 1, 0), (north, 0, 1)]:
            if weight <= 0.0:
                continue
            nx_neighbor, nz_neighbor = x + dx, z + dz
            if nx_neighbor >= nx or nz_neighbor >= nz:
                continue
            neighbor = nz_neighbor * nx + nx_neighbor
            cost = 1.0 / max(float(weight), 1e-8)
            adjacency[index].append((neighbor, cost))
            adjacency[neighbor].append((index, cost))
    result = np.zeros((len(centers), len(exit_positions), 2), dtype=np.float32)
    for exit_index, exit_position in enumerate(exit_positions):
        target = int(np.argmin(np.linalg.norm(centers - exit_position, axis=1)))
        distances = np.full(len(centers), np.inf)
        previous = np.full(len(centers), -1, dtype=np.int32)
        distances[target] = 0.0
        queue = [(0.0, target)]
        while queue:
            distance, index = heapq.heappop(queue)
            if distance > distances[index] + 1e-12:
                continue
            for neighbor, cost in adjacency[index]:
                candidate = distance + cost
                if candidate < distances[neighbor] - 1e-12:
                    distances[neighbor] = candidate
                    previous[neighbor] = index
                    heapq.heappush(queue, (candidate, neighbor))
        for index in range(len(centers)):
            if index == target:
                vector = exit_position - centers[index]
                norm = np.linalg.norm(vector)
                if norm > 1e-8:
                    result[index, exit_index] = vector / norm
                continue
            if not np.isfinite(distances[index]):
                continue
            next_index = int(previous[index])
            vector = centers[next_index] - centers[index]
            norm = np.linalg.norm(vector)
            if norm > 1e-8:
                result[index, exit_index] = vector / norm
    return result
import hashlib
import json
from pathlib import Path

import numpy as np


def augment_route_cache(base_path, out):
    base_path, out = Path(base_path), Path(out)
    if out.exists():
        raise FileExistsError(out)
    with np.load(base_path, allow_pickle=False) as raw:
        data = {key: raw[key] for key in raw.files}
    result = dict(data)
    cache = {}
    for group in range(len(data["group_current_t"])):
        grid = {"nx": int(data["group_grid_nx"][group]), "nz": int(data["group_grid_nz"][group]),
                "cell": float(data["group_grid_cell"][group]),
                "ox": float(data["group_grid_ox"][group]), "oz": float(data["group_grid_oz"][group])}
        connect = data[f"group_connect_{group}"]
        exits = data[f"group_exits_{group}"]
        key = (grid["nx"], grid["nz"], grid["cell"], grid["ox"], grid["oz"],
               connect.tobytes(), exits.tobytes())
        if key not in cache:
            cache[key] = compute_route_directions(grid, connect, exits)
        result[f"group_route_directions_{group}"] = cache[key]
    input_keys = list(map(str, data["input_keys"]))
    input_keys.append("group_route_directions_*")
    result["input_keys"] = np.asarray(list(dict.fromkeys(input_keys)))
    for key, value in data.items():
        if key != "input_keys":
            assert np.array_equal(result[key], value), key
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **result)
    metadata_path = base_path.with_suffix(".meta.json")
    metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    metadata.update({"schema": "regional_field_nav_route_v1",
                     "base_cache": str(base_path),
                     "base_cache_sha256": hashlib.sha256(base_path.read_bytes()).hexdigest(),
                     "route_semantics": "grid shortest-path next-hop per cell and exit"})
    out.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return result
