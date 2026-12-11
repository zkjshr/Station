#!/usr/bin/env python3
"""Extract a canonical BIM evacuation graph from IFC plus optional sidecar enrichment.

The output conforms to tools/ifc/schema/bim_evac_graph.schema.json. Geometry parsing
is intentionally minimal in G1: IFC supplies stable entities/containment, and the
sidecar supplies evacuation-specific coordinates and semantics that are commonly
absent from project models.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import ifcopenshell
import ifcopenshell.util.element

SCHEMA_VERSION = "0.1.0"
PIPELINE_VERSION = "g1-ifc-extract-0.1.0"
_IFC_OBSTACLE_CLASSES = ("IfcWall", "IfcColumn", "IfcFurniture", "IfcProxy")


def _coerce(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _read_json(path: str | None) -> dict:
    if not path:
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _container_guid(model: ifcopenshell.file, element) -> str | None:
    container = ifcopenshell.util.element.get_container(element)
    if container is not None:
        return container.GlobalId
    for rel in model.by_type("IfcRelContainedInSpatialStructure"):
        if element in (rel.RelatedElements or ()):
            return rel.RelatingStructure.GlobalId if rel.RelatingStructure else None
    return None


def _psets(element) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pset in (ifcopenshell.util.element.get_psets(element) or {}).values():
        for key, value in pset.items():
            out[key] = _coerce(value)
    return out


def _index_sidecar(enrichment: dict[str, Any], audit: dict[str, Any]) -> tuple[dict[str, dict[str, dict[str, Any]]], set[tuple[str, str]]]:
    by_section_guid: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    used: set[tuple[str, str]] = set()
    for section in ("spaces", "obstacles", "openings", "exits", "signs", "sign_candidates", "spawn_zones"):
        for row in enrichment.get(section, []) or []:
            guid = row.get("ifc_guid")
            if not guid:
                continue
            if guid in by_section_guid[section]:
                audit["errors"].append(f"sidecar section {section} has duplicate ifc_guid {guid!r}")
            by_section_guid[section][guid] = row
    return by_section_guid, used


def _row(sidecar: dict[str, dict[str, dict[str, Any]]], section: str, guid: str | None, used: set[tuple[str, str]]) -> dict[str, Any]:
    if guid and guid in sidecar.get(section, {}):
        used.add((section, guid))
        return dict(sidecar[section][guid])
    return {}


def _source(row: dict[str, Any], default: str = "sidecar") -> str:
    return row.get("source", default)


def _units(model: ifcopenshell.file) -> dict[str, str]:
    for unit in model.by_type("IfcSIUnit") or []:
        if unit.UnitType == "LENGTHUNIT" and getattr(unit, "Name", None) == "METRE":
            return {"length_unit": "metre", "horizontal_plane": "xz", "up_axis": "y"}
    return {"length_unit": "unknown", "horizontal_plane": "xz", "up_axis": "y"}


def _polygon_area(points: list[list[float]]) -> float:
    return abs(sum(x1 * z2 - z1 * x2 for (x1, z1), (x2, z2) in zip(points, points[1:] + points[:1]))) / 2.0


def extract_bim_graph(ifc_path: str, enrichment: dict[str, Any] | None = None, audit: dict[str, Any] | None = None) -> dict[str, Any]:
    enrichment = enrichment or {}
    audit = audit if audit is not None else {"errors": [], "warnings": []}
    audit.setdefault("errors", [])
    audit.setdefault("warnings", [])
    model = ifcopenshell.open(ifc_path)
    sidecar_by_section, used_sidecar = _index_sidecar(enrichment, audit)

    units = _units(model)
    if units["length_unit"] != "metre":
        audit["errors"].append("IFC length unit is not METRE; pipeline currently requires metre coordinates")

    storey_by_guid = {s.GlobalId: s for s in model.by_type("IfcBuildingStorey")}
    if not storey_by_guid:
        audit["errors"].append("IFC has no IfcBuildingStorey")
    storeys = [
        {"id": f"storey_{s.Name or s.GlobalId}".lower().replace(" ", "_"),
         "ifc_guid": s.GlobalId, "name": s.Name or s.GlobalId,
         "elevation_m": float(getattr(s, "Elevation", 0.0) or 0.0)}
        for s in storey_by_guid.values()
    ]
    storey_id_by_guid = {s["ifc_guid"]: s["id"] for s in storeys}

    spaces: list[dict[str, Any]] = []
    for el in model.by_type("IfcSpace") or []:
        row = _row(sidecar_by_section, "spaces", el.GlobalId, used_sidecar)
        polygon = row.get("polygon")
        if not polygon:
            audit["errors"].append(f"IfcSpace {el.GlobalId} has no sidecar polygon")
            continue
        space = {
            "id": row.get("id", f"space_{el.GlobalId}"),
            "ifc_guid": el.GlobalId,
            "name": row.get("name", el.Name or el.GlobalId),
            "space_type": row.get("space_type", "space"),
            "storey_id": storey_id_by_guid.get(_container_guid(model, el), row.get("storey_id")),
            "polygon": polygon,
            "area_m2": float(row.get("area_m2", _polygon_area(polygon))),
            "is_spawn": bool(row.get("is_spawn", False)),
            "is_hotspot": bool(row.get("is_hotspot", False)),
            "source": _source(row, "sidecar"),
        }
        spaces.append(space)
    if not spaces:
        audit["errors"].append("no IfcSpace could be converted; at least one enriched space is required")

    obstacles: list[dict[str, Any]] = []
    for cls in _IFC_OBSTACLE_CLASSES:
        for el in model.by_type(cls) or []:
            row = _row(sidecar_by_section, "obstacles", el.GlobalId, used_sidecar)
            if not row:
                continue
            geometry = row.get("geometry")
            if not geometry:
                audit["errors"].append(f"obstacle {el.GlobalId} has no geometry in sidecar")
                continue
            obstacles.append({
                "id": row.get("id", f"obstacle_{el.GlobalId}"),
                "ifc_guid": el.GlobalId,
                "obstacle_type": row.get("obstacle_type", cls.replace("Ifc", "").lower()),
                "geometry": geometry,
                "height_m": float(row.get("height_m", 4.0)),
                "source": _source(row, "sidecar"),
            })
    # 向后兼容扩展(2026-08-27, G12):sidecar 里**无 ifc_guid** 的 obstacle 行
    # 直接进图。真实 IFC 常缺疏散语义需要的墙实体(如 PCERT 样例无前/后墙、
    # 无 IfcDoor),人工补的围墙没有可挂靠的 GUID。带 GUID 的行仍走上面的
    # 实体匹配路径,行为不变。
    for row in enrichment.get("obstacles", []) or []:
        if row.get("ifc_guid"):
            continue
        geometry = row.get("geometry")
        if not geometry:
            audit["errors"].append(f"sidecar-only obstacle {row.get('id')} has no geometry")
            continue
        if not row.get("id"):
            audit["errors"].append("sidecar-only obstacle has no id")
            continue
        obstacles.append({
            "id": row["id"],
            "ifc_guid": None,
            "obstacle_type": row.get("obstacle_type", "wall"),
            "geometry": geometry,
            "height_m": float(row.get("height_m", 4.0)),
            "source": _source(row, "sidecar"),
        })

    openings: list[dict[str, Any]] = []
    opening_id_by_guid: dict[str, str] = {}
    for el in model.by_type("IfcDoor") or []:
        row = _row(sidecar_by_section, "openings", el.GlobalId, used_sidecar)
        if not row:
            audit["warnings"].append(f"IfcDoor {el.GlobalId} is not enriched as an evacuation opening")
            continue
        props = _psets(el)
        width = row.get("width_m", props.get("EffectiveWidth"))
        if width is None:
            audit["errors"].append(f"opening {el.GlobalId} has no width_m / Pset EffectiveWidth")
            width = 0.0
        opening = {
            "id": row.get("id", f"opening_{el.GlobalId}"),
            "ifc_guid": el.GlobalId,
            "opening_type": row.get("opening_type", "door"),
            "pos": row["pos"],
            "width_m": float(width),
            "connects_space_ids": row.get("connects_space_ids", []),
            "source": _source(row, "sidecar"),
        }
        openings.append(opening)
        opening_id_by_guid[el.GlobalId] = opening["id"]

    exits = list(enrichment.get("exits", []) or [])
    for exit_row in exits:
        opening_guid = exit_row.get("opening_ifc_guid") or exit_row.get("opening_guid")
        if opening_guid:
            if opening_guid not in opening_id_by_guid:
                audit["errors"].append(f"exit {exit_row.get('id')} references unknown opening {opening_guid!r}")
            else:
                exit_row["opening_id"] = opening_id_by_guid[opening_guid]
                used_sidecar.add(opening_guid)
        exit_row.setdefault("ifc_guid", None)
        exit_row.setdefault("service_space_ids", [])
        exit_row.setdefault("capacity_factor_pm", 1.3)
        exit_row.setdefault("source", "sidecar")
        if not exit_row.get("effective_width_m") or float(exit_row["effective_width_m"]) <= 0:
            audit["errors"].append(f"exit {exit_row.get('id')} has invalid effective_width_m")

    signs = []
    for sign in enrichment.get("signs", []) or []:
        sign = dict(sign)
        guid = sign.get("ifc_guid")
        if guid:
            try:
                known = model.by_guid(guid) is not None
            except RuntimeError:
                known = False
            if not known:
                audit["errors"].append(f"sign references unknown ifc_guid {guid!r}")
            used_sidecar.add(("signs", guid))
        sign.setdefault("ifc_guid", None)
        signs.append(sign)

        sign.setdefault("visibility_half_angle_deg", 60.0)
        sign.setdefault("source", "sidecar")
        if not sign.get("candidate_exit_ids"):
            audit["errors"].append(f"sign {sign.get('id')} has no candidate_exit_ids")
        if sign.get("default_exit_id") and sign["default_exit_id"] not in {e.get("id") for e in exits}:
            audit["errors"].append(f"sign {sign.get('id')} default_exit_id does not exist")

    sign_candidates = list(enrichment.get("sign_candidates", []) or [])
    spawn_zones = list(enrichment.get("spawn_zones", []) or [])
    for zone in spawn_zones:
        zone.setdefault("source", "sidecar")
        if not zone.get("polygon"):
            audit["errors"].append(f"spawn zone {zone.get('id')} has no polygon")

    all_ids = [x.get("id") for seq in (storeys, spaces, obstacles, openings, exits, signs, sign_candidates, spawn_zones) for x in seq]
    duplicate_ids = sorted({x for x in all_ids if all_ids.count(x) > 1})
    for duplicate in duplicate_ids:
        audit["errors"].append(f"duplicate canonical id {duplicate!r}")
    for section, rows in sidecar_by_section.items():
        for guid in rows:
            if (section, guid) not in used_sidecar and section in {"spaces", "obstacles", "openings", "signs"}:
                audit["warnings"].append(f"unused sidecar {section} ifc_guid {guid!r}")

    graph = {
        "schema_version": SCHEMA_VERSION,
        "provenance": {
            "source_ifc": os.path.abspath(ifc_path),
            "sidecar_path": os.path.abspath(enrichment["__path__"]) if "__path__" in enrichment else None,
            "generated_at": dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds"),
            "pipeline_version": PIPELINE_VERSION,
            "id_strategy": "mixed",
        },
        "coordinate_units": units,
        "storeys": storeys,
        "spaces": spaces,
        "obstacles": obstacles,
        "openings": openings,
        "exits": exits,
        "signs": signs,
        "sign_candidates": sign_candidates,
        "spawn_zones": spawn_zones,
        "demand": enrichment.get("demand", {}),
        "simulation_defaults": enrichment.get("simulation_defaults", {}),
        "vertical_connectors": enrichment.get("vertical_connectors", []),
    }
    audit["counts"] = {key: len(graph[key]) for key in ("storeys", "spaces", "obstacles", "openings", "exits", "signs", "sign_candidates", "spawn_zones")}
    return graph


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ifc_path")
    parser.add_argument("out_path")
    parser.add_argument("--enrichment", help="Sidecar JSON with evacuation semantics")
    parser.add_argument("--audit", help="Path to write audit JSON")
    args = parser.parse_args()

    enrichment = _read_json(args.enrichment)
    if args.enrichment:
        enrichment["__path__"] = args.enrichment
    audit: dict[str, Any] = {"source_ifc": os.path.abspath(args.ifc_path), "sidecar_path": os.path.abspath(args.enrichment) if args.enrichment else None, "errors": [], "warnings": []}
    graph = extract_bim_graph(args.ifc_path, enrichment, audit)

    # Import validator without requiring package installation.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from validate_bim_graph import validate
    audit["errors"].extend(validate(graph))

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.audit:
        Path(args.audit).write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"wrote {out_path} ({audit['counts']})")
    if audit["warnings"]:
        print(f"warnings: {len(audit['warnings'])}")
        for warning in audit["warnings"]:
            print(f"  WARN {warning}")
    if audit["errors"]:
        print(f"errors: {len(audit['errors'])}")
        for error in audit["errors"]:
            print(f"  ERROR {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
