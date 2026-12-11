"""固定站厅几何的可审计出生分布变体与机制指标。"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np

SPAWN_DOMAIN = [-26.06753, -53.13462, 26.06753, 53.13458]
SCENARIOS = ("uniform", "single_peak", "dual_peak")


def _components(scenario):
    background = {"kind": "rect", "rect": list(SPAWN_DOMAIN)}
    if scenario == "uniform":
        return [dict(background, weight=1.0)]
    if scenario == "single_peak":
        return [
            {"kind": "circle", "center": [-10.0, -35.0], "radius": 10.0,
             "weight": 0.75},
            dict(background, weight=0.25),
        ]
    if scenario == "dual_peak":
        return [
            {"kind": "circle", "center": [-10.0, -35.0], "radius": 9.0,
             "weight": 0.55},
            {"kind": "circle", "center": [10.0, 30.0], "radius": 9.0,
             "weight": 0.30},
            dict(background, weight=0.15),
        ]
    raise ValueError(f"未知 spawn scenario: {scenario}")


def validate_components(components, bounds=None):
    if not isinstance(components, list) or not components:
        raise ValueError("spawn components 必须是非空列表")
    total = 0.0
    for component in components:
        kind = component.get("kind")
        if kind not in ("circle", "rect"):
            raise ValueError(f"未知 spawn component kind: {kind}")
        weight = float(component.get("weight", 0.0))
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("spawn component 权重必须为正")
        total += weight
        if kind == "circle":
            center = component.get("center", [])
            radius = float(component.get("radius", 0.0))
            if len(center) != 2 or not all(math.isfinite(float(v)) for v in center) \
                    or not math.isfinite(radius) or radius <= 0:
                raise ValueError("circle center/radius 非法")
            extent = [center[0] - radius, center[1] - radius,
                      center[0] + radius, center[1] + radius]
        else:
            rect = component.get("rect", [])
            if len(rect) != 4 or not all(math.isfinite(float(v)) for v in rect) \
                    or rect[2] <= rect[0] or rect[3] <= rect[1]:
                raise ValueError("rect 必须为 [x0,z0,x1,z1] 且面积为正")
            extent = rect
        if bounds is not None and (extent[0] < bounds[0] or extent[1] < bounds[1]
                                   or extent[2] > bounds[2] or extent[3] > bounds[3]):
            raise ValueError("spawn component 超出 floor bounds")
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"spawn component 权重和必须为1，得到 {total}")


def build_spawn_layout(base: dict, scenario: str) -> dict:
    components = _components(scenario)
    validate_components(components, SPAWN_DOMAIN)
    layout = copy.deepcopy(base)
    for key in ("hotspot_region", "hotspot_fraction", "hotspot_radius", "background_zone"):
        layout.pop(key, None)
    layout["name"] = f"{base.get('name', 'station')}_{scenario}"
    layout["spawn_override"] = {
        "zones": [{"rect": list(SPAWN_DOMAIN), "weight": 1.0}],
        "components": components,
    }
    return layout


def write_spawn_layouts(base_path: str, out_dir: str) -> dict[str, str]:
    base = json.loads(Path(base_path).read_text())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for scenario in SCENARIOS:
        path = out / f"{scenario}.json"
        path.write_text(json.dumps(build_spawn_layout(base, scenario),
                                   ensure_ascii=False, indent=1))
        paths[scenario] = str(path.resolve())
    return paths


def initial_distribution_metrics(cells_raster_frame: np.ndarray) -> dict:
    frame = np.asarray(cells_raster_frame, dtype=np.float64)
    if frame.ndim != 3 or frame.shape[0] < 5:
        raise ValueError("cells raster frame 必须为 [C,nz,nx] 且含密度/walkable通道")
    density = frame[0] * 5.0
    walkable = frame[4]
    counts = density * 25.0 * walkable
    valid = walkable >= 0.8
    if not np.any(valid):
        raise ValueError("没有可通行栅格")
    people = counts[valid]
    total = float(counts.sum())
    if not math.isfinite(total) or total <= 0:
        raise ValueError(f"total people 必须为正且有限，得到 {total}")
    valid_total = float(people.sum())
    if not math.isfinite(valid_total) or valid_total <= 0:
        raise ValueError("可通行栅格内没有有效人群")
    ordered = np.sort(people)[::-1]
    shares = {}
    for fraction in (0.05, 0.10, 0.20):
        n = max(1, int(math.ceil(len(people) * fraction)))
        shares[f"top{int(fraction * 100)}_share"] = float(ordered[:n].sum() / total)
    probabilities = people / valid_total
    hhi = float((probabilities ** 2).sum())
    rows = []
    for row in np.array_split(counts, 3, axis=0):
        rows.append([float(cell.sum()) for cell in np.array_split(row, 3, axis=1)])
    mean_density = float(density[valid].mean())
    return {
        "total_people": total,
        "valid_total_people": valid_total,
        "valid_cells": int(valid.sum()),
        "occupied_cells": int(np.count_nonzero(people > 0.5)),
        "mean_density": mean_density,
        "area_weighted_density": float(valid_total / (25.0 * walkable[valid].sum())),
        "peak_density": float(density[valid].max()),
        **shares,
        "population_hhi": hhi,
        "effective_cells": float(1.0 / hhi) if hhi > 0 else 0.0,
        "density_cv": float(density[valid].std() / mean_density) if mean_density > 0 else 0.0,
        "grid_3x3_people": rows,
    }
