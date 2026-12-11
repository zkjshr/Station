#!/usr/bin/env python3
"""Generate deterministic canonical BIM evacuation graph variants for WM training."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bim_graph_to_layout  # noqa: E402
from validate_bim_graph import validate  # noqa: E402


def _scale_point(p: list[float], sx: float, sz: float) -> list[float]:
    return [float(p[0]) * sx, float(p[1]) * sz]


def _bbox(points: list[list[float]]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in points]; zs = [p[1] for p in points]
    return min(xs), min(zs), max(xs), max(zs)


def _scale_graph(graph: dict[str, Any], sx: float, sz: float) -> None:
    for space in graph.get("spaces", []):
        space["polygon"] = [_scale_point(p, sx, sz) for p in space["polygon"]]
        space["area_m2"] = abs(float(space.get("area_m2", 0.0)) * sx * sz)
    for obstacle in graph.get("obstacles", []):
        geom = obstacle["geometry"]
        if "segment" in geom:
            geom["segment"]["from"] = _scale_point(geom["segment"]["from"], sx, sz)
            geom["segment"]["to"] = _scale_point(geom["segment"]["to"], sx, sz)
        if "polygon" in geom:
            geom["polygon"]["points"] = [_scale_point(p, sx, sz) for p in geom["polygon"]["points"]]
    for key in ("openings", "exits", "signs", "sign_candidates"):
        for item in graph.get(key, []):
            if "pos" in item:
                item["pos"] = _scale_point(item["pos"], sx, sz)
    for zone in graph.get("spawn_zones", []):
        zone["polygon"] = [_scale_point(p, sx, sz) for p in zone["polygon"]]


def _ensure_candidate_exits(sign: dict[str, Any], exit_ids: list[str]) -> None:
    candidates = sign.get("candidate_exit_ids") or exit_ids
    sign["candidate_exit_ids"] = [eid for eid in candidates if eid in exit_ids] or exit_ids[:]
    if sign.get("default_exit_id") not in sign["candidate_exit_ids"]:
        sign["default_exit_id"] = sign["candidate_exit_ids"][0]


def _add_exit(graph: dict[str, Any], rng: random.Random, cfg: dict, index: int) -> None:
    spaces = graph.get("spaces", [])
    if not spaces:
        return
    x0, z0, x1, z1 = _bbox(spaces[0]["polygon"])
    side = rng.choice(("north", "south", "east", "west"))
    if side == "north":
        pos = [rng.uniform(x0 + 5, x1 - 5), z1]
    elif side == "south":
        pos = [rng.uniform(x0 + 5, x1 - 5), z0]
    elif side == "east":
        pos = [x1, rng.uniform(z0 + 5, z1 - 5)]
    else:
        pos = [x0, rng.uniform(z0 + 5, z1 - 5)]
    exit_id = f"exit_variant_{index}"
    graph.setdefault("exits", []).append({
        "id": exit_id, "ifc_guid": None, "opening_id": None, "pos": pos,
        "effective_width_m": rng.choice(cfg["exit_widths_m"]), "capacity_factor_pm": 1.3,
        "service_space_ids": [spaces[0]["id"]], "source": "derived",
    })


def _add_obstacle(graph: dict[str, Any], rng: random.Random, cfg: dict, index: int) -> None:
    spaces = graph.get("spaces", [])
    if not spaces:
        return
    x0, z0, x1, z1 = _bbox(spaces[0]["polygon"])
    w = rng.uniform(*cfg["obstacle_size_range_m"])
    h = rng.uniform(*cfg["obstacle_size_range_m"])
    cx = rng.uniform(x0 + w, x1 - w)
    cz = rng.uniform(z0 + h, z1 - h)
    graph.setdefault("obstacles", []).append({
        "id": f"obstacle_variant_{index}", "ifc_guid": None, "obstacle_type": "barrier",
        "geometry": {"polygon": {"points": [[cx-w/2, cz-h/2], [cx+w/2, cz-h/2], [cx+w/2, cz+h/2], [cx-w/2, cz+h/2]]}},
        "height_m": 4.0, "source": "derived",
    })


def _perturb(graph: dict[str, Any], rng: random.Random, cfg: dict, variant_index: int) -> None:
    sx = rng.uniform(*cfg["floor_scale_range"])
    sz = rng.uniform(*cfg["floor_scale_range"])
    _scale_graph(graph, sx, sz)

    target_exits = rng.randint(*cfg["exit_count_range"])
    while len(graph.get("exits", [])) < target_exits:
        _add_exit(graph, rng, cfg, len(graph.get("exits", [])))
    for exit_row in graph.get("exits", []):
        if rng.random() < 0.5:
            exit_row["effective_width_m"] = rng.choice(cfg["exit_widths_m"])

    target_obstacles = rng.randint(*cfg["obstacle_count_range"])
    while len(graph.get("obstacles", [])) < target_obstacles:
        _add_obstacle(graph, rng, cfg, len(graph.get("obstacles", [])))

    exit_ids = [e["id"] for e in graph.get("exits", [])]
    target_signs = rng.randint(*cfg["sign_count_range"])
    spaces = graph.get("spaces", [])
    x0, z0, x1, z1 = _bbox(spaces[0]["polygon"]) if spaces else (-10, -10, 10, 10)
    while len(graph.get("signs", [])) < target_signs:
        graph.setdefault("signs", []).append({
            "id": f"sign_variant_{len(graph['signs'])}", "ifc_guid": None,
            "pos": [rng.uniform(x0+3, x1-3), rng.uniform(z0+3, z1-3)], "yaw_deg": rng.choice([0, 90, 180, 270]),
            "visibility_range_m": 25.0, "visibility_half_angle_deg": 60.0,
            "candidate_exit_ids": exit_ids[:], "default_exit_id": rng.choice(exit_ids),
            "adjustable": True, "movable": False, "source": "derived",
        })
    for sign in graph.get("signs", []):
        _ensure_candidate_exits(sign, exit_ids)

    for zone in graph.get("spawn_zones", []):
        poly = zone["polygon"]
        jitter = cfg["spawn_jitter_m"]
        dx = rng.uniform(-jitter, jitter)
        dz = rng.uniform(-jitter, jitter)
        zone["polygon"] = [[x + dx, z + dz] for x, z in poly]
        zone["initial_density_pm2"] = round(rng.uniform(*cfg["initial_density_range"]), 4)
    graph["demand"]["seed"] = variant_index


def make_variant(base: dict, seed: int, index: int, cfg: dict) -> dict:
    graph = copy.deepcopy(base)
    rng = random.Random(seed * 1_000_003 + index)
    graph["provenance"] = copy.deepcopy(base.get("provenance", {}))
    graph["provenance"]["pipeline_version"] = "bim-variant-generator-0.1.0"
    graph["provenance"]["base_seed"] = str(seed)
    graph["provenance"]["variant_index"] = index
    _perturb(graph, rng, cfg, index)
    return graph


def write_variant(out_dir: Path, name: str, graph: dict) -> dict[str, Any]:
    variant_dir = out_dir / name
    variant_dir.mkdir(parents=True, exist_ok=True)
    graph_path = variant_dir / "bim_evac_graph.json"
    layout_path = variant_dir / "godot_layout.json"
    audit_path = variant_dir / "validation.json"
    graph_path.write_text(json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8")
    errors = validate(graph)
    layout_error = None
    try:
        layout = bim_graph_to_layout.convert(graph)
        layout_path.write_text(json.dumps(layout, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        layout_error = str(exc)
        errors.append(layout_error)
    result = {"name": name, "graph": str(graph_path), "layout": str(layout_path), "errors": errors}
    audit_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="inp", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument("--config", default=str(Path(__file__).parent / "configs/bim_variant_defaults.json"))
    args = parser.parse_args()
    base = json.loads(Path(args.inp).read_text(encoding="utf-8"))
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for i in range(args.n):
        graph = make_variant(base, args.seed, i, cfg)
        results.append(write_variant(out, f"variant_{i:03d}", graph))
    success = [r for r in results if not r["errors"]]
    manifest = {
        "base": args.inp, "seed": args.seed, "n_requested": args.n, "n_success": len(success),
        "variants": results,
    }
    (out / "generation_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"generated {len(success)}/{args.n} valid variants in {out}")
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
