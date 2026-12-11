#!/usr/bin/env python3
"""Validate the canonical BIM evacuation graph used by the BIM-to-WM pipeline."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "0.1.0"


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _is_point(x: Any) -> bool:
    return isinstance(x, list) and len(x) == 2 and all(_is_number(v) for v in x)


def _is_polygon(x: Any) -> bool:
    return isinstance(x, list) and len(x) >= 3 and all(_is_point(p) for p in x)


def _collect_ids(doc: dict) -> dict[str, list[str]]:
    ids: dict[str, list[str]] = {}
    for key in ("storeys", "spaces", "obstacles", "openings", "exits", "signs", "sign_candidates", "spawn_zones", "vertical_connectors"):
        for i, item in enumerate(doc.get(key, [])):
            if isinstance(item, dict) and "id" in item:
                ids.setdefault(item["id"], []).append(f"{key}[{i}]")
    return ids


def validate(doc: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(doc, dict):
        return ["root must be a JSON object"]

    if doc.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must equal {SCHEMA_VERSION!r}")

    units = doc.get("coordinate_units")
    if not isinstance(units, dict):
        errors.append("coordinate_units must be an object")
    else:
        if units.get("length_unit") != "metre":
            errors.append("coordinate_units.length_unit must be 'metre'")
        if units.get("horizontal_plane") != "xz":
            errors.append("coordinate_units.horizontal_plane must be 'xz'")

    ids = _collect_ids(doc)
    for object_id, locations in ids.items():
        if len(locations) > 1:
            errors.append(f"duplicate id {object_id!r} appears at {', '.join(locations)}")

    def require_fields(obj: dict, fields: list[str], where: str) -> None:
        for field in fields:
            if field not in obj:
                errors.append(f"{where} missing required field {field!r}")

    for i, space in enumerate(doc.get("spaces", [])):
        where = f"spaces[{i}]"
        if not isinstance(space, dict):
            errors.append(f"{where} must be an object")
            continue
        require_fields(space, ["id", "name", "space_type", "storey_id", "polygon", "area_m2", "source"], where)
        if "polygon" in space and not _is_polygon(space["polygon"]):
            errors.append(f"{where}.polygon must contain at least three [x,z] points")
        if "area_m2" in space and not (_is_number(space["area_m2"]) and space["area_m2"] >= 0):
            errors.append(f"{where}.area_m2 must be a non-negative number")
        if space.get("storey_id") and space["storey_id"] not in ids:
            errors.append(f"{where}.storey_id references unknown id {space['storey_id']!r}")

    for i, obstacle in enumerate(doc.get("obstacles", [])):
        where = f"obstacles[{i}]"
        if not isinstance(obstacle, dict):
            errors.append(f"{where} must be an object")
            continue
        require_fields(obstacle, ["id", "obstacle_type", "geometry", "height_m", "source"], where)
        if _is_number(obstacle.get("height_m")) and obstacle["height_m"] <= 0:
            errors.append(f"{where}.height_m must be positive")
        geom = obstacle.get("geometry", {})
        if isinstance(geom, dict):
            if "segment" in geom:
                seg = geom["segment"]
                if not (isinstance(seg, dict) and _is_point(seg.get("from")) and _is_point(seg.get("to"))
                        and _is_number(seg.get("thickness_m")) and seg["thickness_m"] > 0):
                    errors.append(f"{where}.geometry.segment needs from, to and positive thickness_m")
            elif "polygon" in geom:
                poly = geom["polygon"]
                if not (isinstance(poly, dict) and _is_polygon(poly.get("points"))):
                    errors.append(f"{where}.geometry.polygon.points must be a polygon")
            else:
                errors.append(f"{where}.geometry must contain 'segment' or 'polygon'")

    for i, exit_row in enumerate(doc.get("exits", [])):
        where = f"exits[{i}]"
        if not isinstance(exit_row, dict):
            errors.append(f"{where} must be an object")
            continue
        require_fields(exit_row, ["id", "pos", "effective_width_m", "capacity_factor_pm", "source"], where)
        if "pos" in exit_row and not _is_point(exit_row["pos"]):
            errors.append(f"{where}.pos must be [x,z]")
        width = exit_row.get("effective_width_m")
        if not (_is_number(width) and width > 0):
            errors.append(f"{where}.effective_width_m must be a positive number")
        cap = exit_row.get("capacity_factor_pm")
        if not (_is_number(cap) and cap > 0):
            errors.append(f"{where}.capacity_factor_pm must be a positive number")
        for sid in exit_row.get("service_space_ids", []):
            if sid not in ids:
                errors.append(f"{where}.service_space_ids references unknown id {sid!r}")

    exit_ids = {e.get("id") for e in doc.get("exits", []) if isinstance(e, dict)}
    for i, sign in enumerate(doc.get("signs", [])):
        where = f"signs[{i}]"
        if not isinstance(sign, dict):
            errors.append(f"{where} must be an object")
            continue
        require_fields(sign, ["id", "pos", "yaw_deg", "visibility_range_m", "candidate_exit_ids", "default_exit_id", "adjustable", "movable", "source"], where)
        if "pos" in sign and not _is_point(sign["pos"]):
            errors.append(f"{where}.pos must be [x,z]")
        if not (_is_number(sign.get("visibility_range_m")) and sign["visibility_range_m"] > 0):
            errors.append(f"{where}.visibility_range_m must be positive")
        candidates = sign.get("candidate_exit_ids")
        if not isinstance(candidates, list) or not candidates:
            errors.append(f"{where}.candidate_exit_ids must be a non-empty array")
        elif any(sid not in exit_ids for sid in candidates):
            errors.append(f"{where}.candidate_exit_ids contains a non-existent exit id")
        default = sign.get("default_exit_id")
        if default is not None and default not in exit_ids:
            errors.append(f"{where}.default_exit_id references non-existent exit {default!r}")
        if default is not None and isinstance(candidates, list) and default not in candidates:
            errors.append(f"{where}.default_exit_id must be one of candidate_exit_ids")

    for i, zone in enumerate(doc.get("spawn_zones", [])):
        where = f"spawn_zones[{i}]"
        if not isinstance(zone, dict):
            errors.append(f"{where} must be an object")
            continue
        require_fields(zone, ["id", "polygon", "weight", "initial_density_pm2", "preferred_exit_ids", "source"], where)
        if not _is_polygon(zone.get("polygon")):
            errors.append(f"{where}.polygon must be a polygon")
        if not (_is_number(zone.get("weight")) and zone["weight"] >= 0):
            errors.append(f"{where}.weight must be non-negative")
        if not (_is_number(zone.get("initial_density_pm2")) and zone["initial_density_pm2"] >= 0):
            errors.append(f"{where}.initial_density_pm2 must be non-negative")
        for sid in zone.get("preferred_exit_ids", []):
            if sid not in exit_ids:
                errors.append(f"{where}.preferred_exit_ids references unknown exit {sid!r}")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="One or more bim_evac_graph JSON files")
    args = parser.parse_args()
    failed = False
    for raw_path in args.paths:
        path = Path(raw_path)
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"FAIL {path}: cannot read JSON: {exc}")
            failed = True
            continue
        errors = validate(doc)
        if errors:
            failed = True
            print(f"FAIL {path}: {len(errors)} validation error(s)")
            for err in errors:
                print(f"  - {err}")
        else:
            print(f"PASS {path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
