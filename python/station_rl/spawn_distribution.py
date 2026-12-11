"""固定站厅几何的可审计出生分布变体(hot_block 单热点块 / uniform / single_peak)。"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

SPAWN_DOMAIN = [-26.06753, -53.13462, 26.06753, 53.13458]
HOT_ZONE_RECT = [-27.68078, -52.64535, 27.68078, 52.64535]
FLOOR_BOUNDS = [-42.0, -67.5, 42.0, 67.5]
SCENARIOS = ("uniform", "single_peak", "hot_block")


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
    if scenario == "hot_block":
        return [
            {"kind": "hot_block", "rows": 5, "cols": 3,
             "block_rows": 2, "block_cols": 2, "weight": 0.6},
            dict(background, weight=0.4),
        ]
    raise ValueError(f"未知 spawn scenario: {scenario}")


def validate_components(components, bounds=None):
    if not isinstance(components, list) or not components:
        raise ValueError("spawn components 必须是非空列表")
    total = 0.0
    for component in components:
        kind = component.get("kind")
        if kind not in ("circle", "rect", "hot_block"):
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
        elif kind == "hot_block":
            rows = int(component.get("rows", 5))
            cols = int(component.get("cols", 3))
            brow = int(component.get("block_rows", 2))
            bcol = int(component.get("block_cols", 2))
            if min(rows, cols, brow, bcol) < 1 or brow > rows or bcol > cols:
                raise ValueError("hot_block rows/cols/block_rows/block_cols 非法")
            rect = component.get("rect", HOT_ZONE_RECT)
            if len(rect) != 4 or rect[2] <= rect[0] or rect[3] <= rect[1]:
                raise ValueError("hot_block rect 必须为 [x0,z0,x1,z1] 且面积为正")
            extent = rect
        else:
            rect = component.get("rect", [])
            if len(rect) != 4 or not all(math.isfinite(float(v)) for v in rect) \
                    or rect[2] <= rect[0] or rect[3] <= rect[1]:
                raise ValueError("rect 必须为 [x0,z0,x1,z1] 且面积为正")
            extent = rect
        if kind == "hot_block":
            limit = HOT_ZONE_RECT
            if extent[0] < limit[0] - 1e-3 or extent[1] < limit[1] - 1e-3 \
                    or extent[2] > limit[2] + 1e-3 or extent[3] > limit[3] + 1e-3:
                raise ValueError("hot_block 超出 HotZone bounds")
        elif bounds is not None and (extent[0] < bounds[0] - 1e-3 or extent[1] < bounds[1] - 1e-3
                                     or extent[2] > bounds[2] + 1e-3 or extent[3] > bounds[3] + 1e-3):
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
