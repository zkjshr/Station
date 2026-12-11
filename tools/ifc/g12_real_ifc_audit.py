#!/usr/bin/env python3
# tools/ifc/g12_real_ifc_audit.py
"""G12 S1:真实 IFC 的全量审计(只读,不改任何管线行为)。

产出(import_ifc.py 的 audit 只记错误,本工具补齐 goal 要求的全景):
  - 楼层/空间/门/窗/墙计数
  - 实体类型覆盖率 top-N 与未识别占比(未识别 = 不在 import_ifc 消费的语义类里)
  - 单位与坐标系(长度单位、项目原点/北偏)
  - 几何表示类型分布(IfcExtrudedAreaSolid 等)
  - 与合成 sample.ifc 的对照(哪些字段真实 IFC 天然缺)

用法: python3 tools/ifc/g12_real_ifc_audit.py <real.ifc> <out.json> [--vs <sample.ifc>]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import ifcopenshell


# import_ifc.py 实际消费的语义类(决定"识别/未识别"的口径)
CONSUMED = {
    "IfcBuildingStorey", "IfcSpace", "IfcDoor",
    "IfcWall", "IfcWallStandardCase", "IfcColumn", "IfcSlab", "IfcBeam",
    "IfcStair", "IfcRamp", "IfcCurtainWall", "IfcWindow",
    "IfcFurniture", "IfcDistributionElement",
}
# 计数关心的疏散相关类
COUNT_CLASSES = ["IfcBuildingStorey", "IfcSpace", "IfcDoor", "IfcWindow",
                 "IfcWall", "IfcWallStandardCase", "IfcSlab", "IfcColumn",
                 "IfcStair", "IfcRamp", "IfcOpeningElement", "IfcFurniture"]


def audit(ifc_path: str) -> dict:
    model = ifcopenshell.open(ifc_path)
    out = {"source_ifc": ifc_path, "schema": model.schema}

    # 1) 关键类计数
    counts = {}
    for cls in COUNT_CLASSES:
        counts[cls] = len(model.by_type(cls) or [])
    out["counts"] = counts

    # 2) 实体类型覆盖率
    total = 0
    type_counter: Counter[str] = Counter()
    for el in model:
        total += 1
        type_counter[el.is_a()] += 1
    recognized = sum(type_counter[c] for c in CONSUMED if c in type_counter)
    out["entity_total"] = total
    out["entity_top20"] = type_counter.most_common(20)
    out["consumed_classes_present"] = {c: type_counter.get(c, 0) for c in sorted(CONSUMED)}
    out["unconsumed_entities"] = total - recognized
    out["unconsumed_ratio"] = (total - recognized) / total if total else None

    # 3) 单位与坐标系(IfcSIUnit / IfcConversionBasedUnit 分开扫;
    #    IfcUnit 是抽象基类,by_type("IfcUnit") 恒空)
    units = {}
    for cls in ("IfcSIUnit", "IfcConversionBasedUnit"):
        for u in model.by_type(cls) or []:
            key = getattr(u, "UnitType", cls)
            val = getattr(u, "Name", None)
            prefix = getattr(u, "Prefix", None)
            units.setdefault(str(key), []).append(
                (str(prefix) if prefix else "") + str(val))
    out["units"] = units
    for ctx in model.by_type("IfcGeometricRepresentationContext") or []:
        out.setdefault("geometric_contexts", []).append(
            {"type": ctx.ContextType,
             "dim": getattr(ctx, "Dimension", None)
                  or getattr(ctx, "CoordinateSpaceDimension", None),
             "precision": getattr(ctx, "Precision", None)})
    # 4) 几何表示类型分布(遍历所有 Product 的 Representation)
    rep_counter: Counter[str] = Counter()
    no_geom = 0
    for p in model.by_type("IfcProduct") or []:
        rep = getattr(p, "Representation", None)
        if not rep or not rep.Representations:
            no_geom += 1
            continue
        for r in rep.Representations:
            rep_counter[r.RepresentationType or "?"] += 1
            for item in r.Items:
                rep_counter["item:" + item.is_a()] += 1
    out["products_without_geometry"] = no_geom
    out["representation_type_distribution"] = rep_counter.most_common(30)

    # 5) 空间/门明细(供 sidecar 编写):GUID、名称、所属楼层、包围盒(若有几何)
    spaces = []
    for el in model.by_type("IfcSpace") or []:
        spaces.append({"guid": el.GlobalId, "name": el.Name,
                       "long_name": getattr(el, "LongName", None),
                       "has_geometry": bool(getattr(el, "Representation", None))})
    out["spaces"] = spaces
    doors = []
    for el in model.by_type("IfcDoor") or []:
        doors.append({"guid": el.GlobalId, "name": el.Name})
    out["doors"] = doors
    storeys = [{"guid": s.GlobalId, "name": s.Name,
                "elevation_m": float(getattr(s, "Elevation", 0.0) or 0.0)}
               for s in model.by_type("IfcBuildingStorey") or []]
    out["storeys"] = storeys

    # 6) 场地包围盒:全链放置矩阵换算到全局坐标(ifcopenshell.util),
    #    单级 RelativePlacement 是局部坐标,直接读会假性发散
    from ifcopenshell.util.placement import get_local_placement
    import numpy as np
    xs, ys, zs = [], [], []
    for p in model.by_type("IfcProduct") or []:
        pl = getattr(p, "ObjectPlacement", None)
        if pl is None:
            continue
        m4 = get_local_placement(pl)
        xs.append(float(m4[0, 3])); ys.append(float(m4[1, 3])); zs.append(float(m4[2, 3]))
    if xs:
        out["placement_bbox_global"] = {"x": [min(xs), max(xs)], "y": [min(ys), max(ys)],
                                        "z": [min(zs), max(zs)]}
    return out


def compare_with_synthetic(sample_path: str) -> dict:
    """合成 sample.ifc 的同口径审计 + 差异表。"""
    syn = audit(sample_path)
    return {"synthetic": {"counts": syn["counts"], "schema": syn["schema"],
                          "entity_total": syn["entity_total"]}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ifc_path")
    ap.add_argument("out_path")
    ap.add_argument("--vs", default="", help="合成基准 ifc(对照表)")
    args = ap.parse_args()
    rep = audit(args.ifc_path)
    if args.vs:
        rep["vs_synthetic"] = compare_with_synthetic(args.vs)
    with open(args.out_path, "w") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False)
    print(f"wrote {args.out_path}")
    print(json.dumps({"schema": rep["schema"], "counts": rep["counts"],
                      "entity_total": rep["entity_total"],
                      "unconsumed_ratio": rep["unconsumed_ratio"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
