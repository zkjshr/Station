#!/usr/bin/env python3
"""Convert canonical BIM evacuation graph JSON to Godot StationBuilder layout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _bbox(points: list[list[float]]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in points]
    zs = [p[1] for p in points]
    return min(xs), min(zs), max(xs), max(zs)


def _as_rect(polygon: list[list[float]]) -> list[float]:
    x0, z0, x1, z1 = _bbox(polygon)
    if len(polygon) != 4:
        raise ValueError(f"G2 currently supports axis-aligned rectangular polygons, got {polygon!r}")
    corners = {(round(x, 6), round(z, 6)) for x, z in polygon}
    expected = {(round(x0, 6), round(z0, 6)), (round(x1, 6), round(z0, 6)), (round(x1, 6), round(z1, 6)), (round(x0, 6), round(z1, 6))}
    if corners != expected:
        raise ValueError(f"polygon is not axis-aligned rectangle: {polygon!r}")
    return [x0, z0, x1 - x0, z1 - z0]


def convert(graph: dict[str, Any]) -> dict[str, Any]:
    spaces = graph.get("spaces", [])
    if not spaces:
        raise ValueError("BIM graph has no spaces; cannot derive floor bounds")
    points = [pt for space in spaces for pt in space.get("polygon", [])]
    x0, z0, x1, z1 = _bbox(points)
    size_x = x1 - x0
    size_z = z1 - z0
    if size_x <= 0 or size_z <= 0:
        raise ValueError(f"invalid floor bounds from spaces: {[x0, z0, x1, z1]}")

    walls: list[dict[str, Any]] = []
    for obstacle in graph.get("obstacles", []):
        geometry = obstacle.get("geometry", {})
        if "segment" in geometry:
            seg = geometry["segment"]
            walls.append({
                "from": [float(seg["from"][0]), float(seg["from"][1])],
                "to": [float(seg["to"][0]), float(seg["to"][1])],
                "thickness": float(seg.get("thickness_m", 0.4)),
            })
        elif "polygon" in geometry:
            poly = geometry["polygon"]["points"]
            for a, b in zip(poly, poly[1:] + poly[:1]):
                walls.append({"from": [float(a[0]), float(a[1])], "to": [float(b[0]), float(b[1])], "thickness": 0.3})
        else:
            raise ValueError(f"obstacle {obstacle.get('id')} has neither segment nor polygon geometry")

    exits = [{
        "id": e["id"],
        "pos": [float(e["pos"][0]), float(e["pos"][1])],
        "width": float(e.get("effective_width_m", 1.0)),
    } for e in graph.get("exits", [])]

    signs = [{
        "id": s["id"],
        "pos": [float(s["pos"][0]), float(s["pos"][1])],
        "yaw_deg": float(s.get("yaw_deg", 0.0)),
        "target_exit": s.get("default_exit_id"),
    } for s in graph.get("signs", [])]

    layout_spaces = [{
        "id": s["id"],
        "name": s.get("name", s["id"]),
        "polygon": s["polygon"],
    } for s in spaces]

    spawn_zones = []
    for zone in graph.get("spawn_zones", []):
        rect = _as_rect(zone["polygon"])
        spawn_zones.append({"rect": rect, "weight": float(zone.get("weight", 1.0))})

    demand = graph.get("demand", {})
    return {
        "name": graph.get("provenance", {}).get("source_ifc", "bim_generated_layout"),
        "spawn_mode": demand.get("spawn_mode", "burst"),
        "floor": {"size": [float(size_x), float(size_z)]},
        "wall_height": 4.0,
        "wall_thickness": 0.4,
        "walls": walls,
        "exits": exits,
        "signs": signs,
        "spaces": layout_spaces,
        "spawn_zones": spawn_zones,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bim_graph")
    parser.add_argument("layout_out")
    args = parser.parse_args()
    graph = json.loads(Path(args.bim_graph).read_text(encoding="utf-8"))
    layout = convert(graph)
    out = Path(args.layout_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(layout, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
