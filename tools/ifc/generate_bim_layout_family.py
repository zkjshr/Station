#!/usr/bin/env python3
"""Generate a deterministic family of IFC-like BIM evacuation layouts.

The layouts are canonical BIM graphs first, then converted to Godot layouts. They
are synthetic and source-tagged as `derived`; no proprietary IFC is used. The
purpose is to expand BIM-conditioned WM training data without modifying the
legacy station scene or the world-model algorithm.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from bim_graph_to_layout import convert
from validate_bim_graph import validate

SCHEMA_VERSION = "0.1.0"


def _polygon(sx: float, sz: float) -> list[list[float]]:
    hx, hz = sx / 2.0, sz / 2.0
    return [[-hx, -hz], [hx, -hz], [hx, hz], [-hx, hz]]


def _rect_zone(x0: float, z0: float, x1: float, z1: float) -> list[list[float]]:
    return [[x0, z0], [x1, z0], [x1, z1], [x0, z1]]


def _segment(x0: float, z0: float, x1: float, z1: float, thickness: float = 0.8) -> dict[str, Any]:
    return {"segment": {"from": [x0, z0], "to": [x1, z1], "thickness_m": thickness}}


def _box_obstacle(oid: str, x0: float, z0: float, x1: float, z1: float,
                  height: float = 3.0, kind: str = "furniture") -> dict[str, Any]:
    return {"id": oid, "ifc_guid": None, "obstacle_type": kind,
            "geometry": {"polygon": {"points": _rect_zone(x0, z0, x1, z1)}},
            "height_m": height, "source": "derived"}


def _wall_obstacle(oid: str, x0: float, z0: float, x1: float, z1: float,
                   thickness: float = 0.8, height: float = 4.0) -> dict[str, Any]:
    return {"id": oid, "ifc_guid": None, "obstacle_type": "barrier",
            "geometry": _segment(x0, z0, x1, z1, thickness),
            "height_m": height, "source": "derived"}


def make_graph(layout_id: str, cfg: dict[str, Any]) -> dict[str, Any]:
    sx, sz = float(cfg["size_x"]), float(cfg["size_z"])
    exits = [{"id": e["id"], "ifc_guid": None, "opening_id": None,
              "pos": [float(e["x"]), float(e["z"])],
              "effective_width_m": float(e.get("width", 1.8)),
              "capacity_factor_pm": 1.3,
              "service_space_ids": [f"space_{layout_id}"],
              "source": "derived"} for e in cfg["exits"]]
    signs = [{"id": f"sign_{layout_id}_{i}", "ifc_guid": None,
              "pos": [float(s[0]), float(s[1])], "yaw_deg": float(s[2]),
              "visibility_range_m": 30.0, "visibility_half_angle_deg": 60.0,
              "candidate_exit_ids": [e["id"] for e in cfg["exits"]],
              "default_exit_id": str(s[3]), "adjustable": True,
              "movable": False, "source": "derived"}
             for i, s in enumerate(cfg["signs"])]
    obstacles = []
    for i, o in enumerate(cfg.get("walls", [])):
        obstacles.append(_wall_obstacle(f"wall_{layout_id}_{i}", *o))
    for i, o in enumerate(cfg.get("boxes", [])):
        obstacles.append(_box_obstacle(f"box_{layout_id}_{i}", *o))
    spawns = []
    for i, z in enumerate(cfg["spawns"]):
        spawns.append({"id": f"spawn_{layout_id}_{i}", "polygon": _rect_zone(*z),
                       "weight": 1.0, "initial_density_pm2": 0.15,
                       "preferred_exit_ids": [e["id"] for e in cfg["exits"]],
                       "source": "derived"})
    return {
        "schema_version": SCHEMA_VERSION,
        "provenance": {"source_ifc": f"synthetic_bim_family_{layout_id}",
                       "sidecar_path": None,
                       "generated_at": "2026-08-26T20:40:00+08:00",
                       "pipeline_version": "g8-bim-layout-family-0.1.0",
                       "id_strategy": "stable_semantic_id",
                       "notes": "Synthetic IFC-like BIM layout generated for BIM+WM experiments."},
        "coordinate_units": {"length_unit": "metre", "horizontal_plane": "xz", "up_axis": "y"},
        "storeys": [{"id": f"storey_{layout_id}", "ifc_guid": None,
                     "name": f"Storey {layout_id}", "elevation_m": 0.0,
                     "source": "derived"}],
        "spaces": [{"id": f"space_{layout_id}", "ifc_guid": None,
                    "name": cfg.get("name", layout_id), "space_type": "concourse",
                    "storey_id": f"storey_{layout_id}", "polygon": _polygon(sx, sz),
                    "area_m2": sx * sz, "is_spawn": True, "is_hotspot": True,
                    "source": "derived"}],
        "obstacles": obstacles, "openings": [], "exits": exits, "signs": signs,
        "sign_candidates": [], "spawn_zones": spawns,
        "demand": {"max_pedestrians": int(cfg.get("max_pedestrians", 180)),
                   "initial_count": int(cfg.get("initial_count", 140)),
                   "spawn_mode": "burst", "compliance_rate": 0.6,
                   "seed": int(cfg.get("seed", 900))},
        "simulation_defaults": {"episode_duration_s": 120, "env_step_s": 2,
                                "macro_step_s": 6, "cell_size_m": 5,
                                "specific_flow_pm": 1.3},
        "vertical_connectors": []}


FAMILY: dict[str, dict[str, Any]] = {
    "train_000_linear": {
        "name": "Linear Concourse", "size_x": 60, "size_z": 36,
        "exits": [{"id": "exit_west", "x": -29, "z": 0, "width": 1.8},
                  {"id": "exit_east", "x": 29, "z": 0, "width": 2.2},
                  {"id": "exit_north", "x": 0, "z": 17, "width": 1.5}],
        "signs": [(-20, -10, 0, "exit_north"), (-6, -10, 0, "exit_north"),
                  (8, -10, 0, "exit_east"), (20, -10, 0, "exit_east"),
                  (-10, 10, 180, "exit_west"), (10, 10, 180, "exit_north")],
        "walls": [(-12, -2, 12, -2, 0.8)],
        "spawns": [(-26, -14, 0, -6), (0, -14, 26, -6)], "max_pedestrians": 180},
    "train_001_wide": {
        "name": "Wide Concourse", "size_x": 80, "size_z": 40,
        "exits": [{"id": "exit_west", "x": -39, "z": 0, "width": 2.0},
                  {"id": "exit_east", "x": 39, "z": 0, "width": 2.0},
                  {"id": "exit_north_w", "x": -20, "z": 19, "width": 1.6},
                  {"id": "exit_north_e", "x": 20, "z": 19, "width": 1.6}],
        "signs": [(-28, -12, 0, "exit_north_w"), (-10, -12, 0, "exit_north_w"),
                  (10, -12, 0, "exit_north_e"), (28, -12, 0, "exit_north_e"),
                  (-22, 10, 180, "exit_west"), (0, 10, 180, "exit_east"),
                  (22, 10, 180, "exit_east"), (-8, 0, 90, "exit_west")],
        "boxes": [(-5, 2, 5, 10)],
        "spawns": [(-36, -16, -4, -6), (4, -16, 36, -6)], "max_pedestrians": 220},
    "train_002_compact": {
        "name": "Compact Hall", "size_x": 50, "size_z": 30,
        "exits": [{"id": "exit_west", "x": -24, "z": 0, "width": 1.6},
                  {"id": "exit_east", "x": 24, "z": 0, "width": 1.8},
                  {"id": "exit_south", "x": 0, "z": -14, "width": 1.4}],
        "signs": [(-14, -8, 0, "exit_south"), (0, -8, 0, "exit_south"),
                  (14, -8, 0, "exit_east"), (-12, 8, 180, "exit_west"),
                  (0, 8, 180, "exit_south"), (12, 8, 180, "exit_east")],
        "walls": [(-8, 0, 0, 8, 0.7), (8, -8, 16, 0, 0.7)],
        "spawns": [(-22, -12, 0, -2), (0, -12, 22, -2)], "max_pedestrians": 160},
    "train_003_offset": {
        "name": "Offset Barrier Hall", "size_x": 66, "size_z": 38,
        "exits": [{"id": "exit_west", "x": -32, "z": 0, "width": 1.8},
                  {"id": "exit_east", "x": 32, "z": 0, "width": 1.8},
                  {"id": "exit_north", "x": 8, "z": 18, "width": 1.5}],
        "signs": [(-22, -11, 0, "exit_west"), (-8, -11, 0, "exit_north"),
                  (8, -11, 0, "exit_north"), (22, -11, 0, "exit_east"),
                  (-12, 10, 180, "exit_west"), (16, 10, 180, "exit_north")],
        "walls": [(-18, 2, -2, 2, 0.8), (6, -6, 24, -6, 0.8)],
        "spawns": [(-30, -15, 0, -5), (0, -15, 30, -5)], "max_pedestrians": 190},
    "train_004_four_exit": {
        "name": "Four Exit Hall", "size_x": 70, "size_z": 44,
        "exits": [{"id": "exit_west", "x": -34, "z": 0, "width": 1.8},
                  {"id": "exit_east", "x": 34, "z": 0, "width": 1.8},
                  {"id": "exit_north", "x": 0, "z": 21, "width": 1.7},
                  {"id": "exit_south", "x": 0, "z": -21, "width": 1.7}],
        "signs": [(-22, -14, 0, "exit_south"), (22, -14, 0, "exit_east"),
                  (-22, 14, 180, "exit_west"), (22, 14, 180, "exit_north"),
                  (-8, 0, 90, "exit_north"), (8, 0, -90, "exit_south"),
                  (0, -8, 0, "exit_south"), (0, 8, 180, "exit_north")],
        "boxes": [(-6, -5, 6, 5)],
        "spawns": [(-30, -18, -6, -8), (6, -18, 30, -8), (-30, 8, -6, 18), (6, 8, 30, 18)],
        "max_pedestrians": 230},
    "train_005_narrow": {
        "name": "Narrow Transfer Corridor", "size_x": 84, "size_z": 28,
        "exits": [{"id": "exit_west", "x": -41, "z": 0, "width": 1.7},
                  {"id": "exit_east", "x": 41, "z": 0, "width": 1.7},
                  {"id": "exit_north", "x": 0, "z": 13, "width": 1.4}],
        "signs": [(-30, -7, 0, "exit_west"), (-12, -7, 0, "exit_north"),
                  (12, -7, 0, "exit_north"), (30, -7, 0, "exit_east"),
                  (-18, 7, 180, "exit_west"), (18, 7, 180, "exit_east")],
        "walls": [(-24, 0, -8, 0, 0.7), (8, 0, 24, 0, 0.7)],
        "spawns": [(-38, -10, 0, -3), (0, -10, 38, -3)], "max_pedestrians": 180},
    "train_006_square": {
        "name": "Square Concourse", "size_x": 56, "size_z": 56,
        "exits": [{"id": "exit_west", "x": -27, "z": 0, "width": 1.8},
                  {"id": "exit_east", "x": 27, "z": 0, "width": 1.8},
                  {"id": "exit_north", "x": 0, "z": 27, "width": 1.8},
                  {"id": "exit_south", "x": 0, "z": -27, "width": 1.8}],
        "signs": [(-18, -18, 0, "exit_south"), (18, -18, 0, "exit_east"),
                  (-18, 18, 180, "exit_west"), (18, 18, 180, "exit_north"),
                  (-8, 0, 90, "exit_north"), (8, 0, -90, "exit_south")],
        "boxes": [(-6, -6, 6, 6)],
        "spawns": [(-24, -24, -8, -8), (8, -24, 24, -8), (-24, 8, -8, 24), (8, 8, 24, 24)],
        "max_pedestrians": 210},
    "train_007_transfer": {
        "name": "Transfer Hall", "size_x": 64, "size_z": 48,
        "exits": [{"id": "exit_west", "x": -31, "z": 8, "width": 1.8},
                  {"id": "exit_east", "x": 31, "z": -8, "width": 2.0},
                  {"id": "exit_north", "x": 0, "z": 23, "width": 1.5}],
        "signs": [(-22, -15, 0, "exit_west"), (-6, -15, 0, "exit_north"),
                  (10, -15, 0, "exit_east"), (24, -15, 0, "exit_east"),
                  (-16, 12, 180, "exit_north"), (0, 12, 180, "exit_north"),
                  (18, 12, 180, "exit_east")],
        "walls": [(-18, -4, -4, 8, 0.8), (6, -10, 22, 4, 0.8)],
        "boxes": [(-4, 12, 8, 20)],
        "spawns": [(-28, -20, 0, -8), (0, -20, 28, -8)], "max_pedestrians": 200},
    "heldout_000_large_five_exit": {
        "name": "Heldout Large Five Exit", "size_x": 90, "size_z": 50,
        "exits": [{"id": "exit_west", "x": -44, "z": 0, "width": 2.0},
                  {"id": "exit_east", "x": 44, "z": 0, "width": 2.0},
                  {"id": "exit_north_w", "x": -22, "z": 24, "width": 1.6},
                  {"id": "exit_north_e", "x": 22, "z": 24, "width": 1.6},
                  {"id": "exit_south", "x": 0, "z": -24, "width": 1.8}],
        "signs": [(-32, -16, 0, "exit_south"), (-12, -16, 0, "exit_north_w"),
                  (12, -16, 0, "exit_north_e"), (32, -16, 0, "exit_east"),
                  (-28, 12, 180, "exit_west"), (0, 12, 180, "exit_north_e"),
                  (28, 12, 180, "exit_east"), (-10, 0, 90, "exit_north_w"),
                  (10, 0, -90, "exit_south"), (0, -6, 0, "exit_south")],
        "walls": [(-24, -4, -6, 10, 0.9), (8, -10, 28, 6, 0.9)],
        "boxes": [(-8, 12, 8, 20)],
        "spawns": [(-40, -20, -8, -8), (8, -20, 40, -8), (-40, -4, -12, 18), (12, -4, 40, 18)],
        "max_pedestrians": 260},
    "heldout_001_cross": {
        "name": "Heldout Cross Hall", "size_x": 72, "size_z": 36,
        "exits": [{"id": "exit_west", "x": -35, "z": 0, "width": 1.8},
                  {"id": "exit_east", "x": 35, "z": 0, "width": 1.8},
                  {"id": "exit_north", "x": 0, "z": 17, "width": 1.6},
                  {"id": "exit_south", "x": 0, "z": -17, "width": 1.6}],
        "signs": [(-24, -10, 0, "exit_south"), (-8, -10, 0, "exit_south"),
                  (8, -10, 0, "exit_east"), (24, -10, 0, "exit_east"),
                  (-24, 10, 180, "exit_west"), (-8, 10, 180, "exit_north"),
                  (8, 10, 180, "exit_north"), (24, 10, 180, "exit_east")],
        "walls": [(-18, -2, -4, -2, 0.8), (4, 2, 18, 2, 0.8)],
        "spawns": [(-32, -14, 0, -4), (0, -14, 32, -4)], "max_pedestrians": 200},
}


def generate(out_root: Path) -> dict[str, Any]:
    manifest = {"generated_at": "2026-08-26T20:40:00+08:00",
                "scene": "stages/bim/bim_hub.tscn", "layouts": []}
    for layout_id, cfg in FAMILY.items():
        split = "heldout" if layout_id.startswith("heldout_") else "train"
        d = out_root / layout_id
        d.mkdir(parents=True, exist_ok=True)
        graph = make_graph(layout_id, cfg)
        errors = validate(graph)
        if errors:
            raise ValueError(f"{layout_id} validation failed: {errors}")
        graph_path = d / "bim_evac_graph.json"
        layout_path = d / "godot_layout.json"
        graph_path.write_text(json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8")
        layout_path.write_text(json.dumps(convert(graph), indent=2, ensure_ascii=False), encoding="utf-8")
        manifest["layouts"].append({"id": layout_id, "split": split,
                                    "name": cfg["name"],
                                    "bim_graph": str(graph_path),
                                    "godot_layout": str(layout_path),
                                    "n_exits": len(cfg["exits"]),
                                    "n_signs": len(cfg["signs"]),
                                    "n_spawn_zones": len(cfg["spawns"]),
                                    "size_m": [cfg["size_x"], cfg["size_z"]]})
    (out_root / "family_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/bim_layout_family")
    args = ap.parse_args()
    out_root = Path(args.out)
    manifest = generate(out_root)
    print(f"wrote {len(manifest['layouts'])} layouts to {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
