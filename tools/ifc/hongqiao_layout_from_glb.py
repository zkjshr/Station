#!/usr/bin/env python3
"""布局 JSON v2:代理几何直接从 GLB mesh 派生(单一数据源,坐标永同源)。

架构(2026-10-14 用户裁决):不再走 Rhino 提取链(dump/raster),墙=
GLB 顶点 AABB + tscn 实例坐标(已烘焙为布局系);座椅用 GLB 连通分量
局部矩形 + 实例坐标。语义层(出口/牌/出生/可通行结构)沿用既有裁决。
输出覆盖 stages/rhino/hongqiao_layout.json。
"""
import json
import math
import os
import re
import struct

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GLB_DIR = os.path.join(ROOT, "stages", "rhino", "hongqiao_glb")
TSCN = os.path.join(ROOT, "stages", "station", "station_hongqiao.tscn")
SEATS = os.path.join(ROOT, "stages", "rhino", "hongqiao_seats_detailed.json")
ATTRS = os.path.join(ROOT, "stages", "rhino", "hongqiao_attributes.json")
OUT = os.path.join(ROOT, "stages", "rhino", "hongqiao_layout.json")

EXIT_LAYER = "出入口"
SKIP_LAYERS = {"F1"}
PALETTE = {"柱子": "#808080", "候车座椅": "#3d6fae", "检票口": "#f2c744",
           "检票闸机": "#e8963a", "建筑构件": "#c040b0", "楼梯": "#8a5a3a",
           "商铺": "#8e6bb3", "卫生间": "#4a90c4", "售票处": "#2e8b7a",
           "候车区显示屏": "#1f1f23", "大屏": "#1f1f23", "出入口": "#d73027"}


def glb_aabb(path):
    """GLB 顶点局部 AABB(glTF y-up 局部系)。"""
    raw = open(path, "rb").read()
    ln, _ = struct.unpack("<II", raw[12:20])
    js = json.loads(raw[20:20 + ln])
    node = js["nodes"][0]
    prim = js["meshes"][node["mesh"]]["primitives"][0]
    acc = js["accessors"][prim["attributes"]["POSITION"]]
    return acc["min"], acc["max"]


def rect_subtract(rc, holes, tol=0.25):
    pieces = [list(rc)]
    for hx0, hy0, hx1, hy1 in holes:
        nxt = []
        for x0, y0, x1, y1 in pieces:
            if hx0 >= x1 - tol or hx1 <= x0 + tol or hy0 >= y1 - tol or hy1 <= y0 + tol:
                nxt.append([x0, y0, x1, y1])
                continue
            if hx0 > x0 + tol:
                nxt.append([x0, y0, hx0, y1])
            if hx1 < x1 - tol:
                nxt.append([hx1, y0, x1, y1])
            mx0, mx1 = max(x0, hx0), min(x1, hx1)
            if hy0 > y0 + tol:
                nxt.append([mx0, y0, mx1, hy0])
            if hy1 < y1 - tol:
                nxt.append([mx0, hy1, mx1, y1])
        pieces = nxt
    return pieces


def rect_to_wall(rc, h):
    x0, y0, x1, y1 = rc
    if (x1 - x0) >= (y1 - y0):
        return {"from": [x0, (y0 + y1) / 2], "to": [x1, (y0 + y1) / 2],
                "thickness": round(max(y1 - y0, 0.1), 3), "height": round(h, 2)}
    return {"from": [(x0 + x1) / 2, y0], "to": [(x0 + x1) / 2, y1],
            "thickness": round(max(x1 - x0, 0.1), 3), "height": round(h, 2)}


def main():
    tscn = open(TSCN, encoding="utf-8").read()
    pat = re.compile(r'\[node name="(hq_\d+)_([^"]+)" parent="DetailRoot"[^\]]*\]\n'
                     r'transform = Transform3D\(1, 0, 0, 0, 1, 0, 0, 0, 1, '
                     r'([-\d.e]+), ([-\d.e]+), ([-\d.e]+)\)')
    insts = []
    for m in pat.finditer(tscn):
        insts.append({"obj": m.group(1), "layer": m.group(2),
                      "pos": [float(m.group(3)), float(m.group(4)), float(m.group(5))]})
    print("instances:", len(insts))

    attrs = {a["obj"]: a.get("user_text", {}) for a in
             json.load(open(ATTRS, encoding="utf-8"))["objects"]}

    def is_walkable(obj):
        ut = attrs.get(obj, {})
        t = ut.get("AI_Name", "") + ut.get("AI_Description", "")
        return ("通道" in t) or ("走廊" in t)

    seats_local = {}
    for sr in json.load(open(SEATS, encoding="utf-8")):
        seats_local.setdefault(sr["obj"], []).append(sr["rect_mm"])

    # F1 地板:F1 实例自身的 AABB(联合 AABB 会被楼梯伸出部分撑大,
    # 出生带越出视觉地板 8 m——用户目击"比例不对"的一环)
    walls = []
    zone_rects = []
    exits = []
    gx0 = gy0 = 1e18
    gx1 = gy1 = -1e18
    inst_aabbs = {}
    for it in insts:
        pmin, pmax = glb_aabb(os.path.join(GLB_DIR, it["obj"] + ".glb"))
        px, py, pz = it["pos"]
        bb = {"x0": px + pmin[0], "y0": py + pmin[1], "z0": pz + pmin[2],
              "x1": px + pmax[0], "y1": py + pmax[1], "z1": pz + pmax[2]}
        inst_aabbs[it["obj"]] = bb
        gx0 = min(gx0, bb["x0"]); gy0 = min(gy0, bb["z0"])
        gx1 = max(gx1, bb["x1"]); gy1 = max(gy1, bb["z1"])
        if it["layer"] == EXIT_LAYER:
            zone_rects.append([bb["x0"] - 0.5, bb["z0"] - 0.5, bb["x1"] + 0.5, bb["z1"] + 0.5])
    f1bb = inst_aabbs[next(i["obj"] for i in insts if i["layer"] == "F1")]
    floor_w = f1bb["x1"] - f1bb["x0"]
    floor_h = f1bb["z1"] - f1bb["z0"]

    # 出口:门线取 zone 外缘(场地边界侧)
    for n, it in enumerate([i for i in insts if i["layer"] == EXIT_LAYER]):
        bb = inst_aabbs[it["obj"]]
        zx0, zz0, zx1, zz1 = bb["x0"], bb["z0"], bb["x1"], bb["z1"]
        hw, hh = floor_w / 2, floor_h / 2
        d = [abs(zx1 - hw), abs(zx0 + hw), abs(zz1 - hh), abs(zz0 + hh)]
        side = d.index(min(d))
        zone = [round(zx0, 2), round(zz0, 2), round(zx1, 2), round(zz1, 2)]
        if side == 0:
            exits.append({"id": "exit_e%d" % n, "pos": [round(zx1, 2), round((zz0 + zz1) / 2, 2)],
                          "width": round(zz1 - zz0, 2), "axis": "z", "zone": zone})
        elif side == 1:
            exits.append({"id": "exit_w%d" % n, "pos": [round(zx0, 2), round((zz0 + zz1) / 2, 2)],
                          "width": round(zz1 - zz0, 2), "axis": "z", "zone": zone})
        elif side == 2:
            exits.append({"id": "exit_n%d" % n, "pos": [round((zx0 + zx1) / 2, 2), round(zz1, 2)],
                          "width": round(zx1 - zx0, 2), "axis": "x", "zone": zone})
        else:
            exits.append({"id": "exit_s%d" % n, "pos": [round((zx0 + zx1) / 2, 2), round(zz0, 2)],
                          "width": round(zx1 - zx0, 2), "axis": "x", "zone": zone})

    # 墙
    for it in insts:
        lay = it["layer"]
        if lay in SKIP_LAYERS or lay == EXIT_LAYER:
            continue
        if is_walkable(it["obj"]):
            continue
        color = PALETTE.get(lay, "#888888")
        bb = inst_aabbs[it["obj"]]
        h = bb["y1"] - bb["y0"]
        if lay == "候车座椅":
            for r in seats_local.get(it["obj"], []):
                rc = [(r[0] / 1000) + it["pos"][0], (r[1] / 1000) + it["pos"][2],
                      (r[2] / 1000) + it["pos"][0], (r[3] / 1000) + it["pos"][2]]
                w = rect_to_wall(rc, 0.9)
                w["color"] = color
                walls.append(w)
            continue
        rc = [bb["x0"], bb["z0"], bb["x1"], bb["z1"]]
        pieces = rect_subtract(rc, zone_rects) if lay == "建筑构件" else [rc]
        for pc in pieces:
            w = rect_to_wall(pc, h)
            w["color"] = color
            walls.append(w)

    # 牌:每门内 8m
    signs = []
    for e in exits:
        px, pz = e["pos"]
        dd = math.hypot(px, pz) or 1.0
        dx, dz = -px / dd, -pz / dd
        signs.append({"id": "sign_" + e["id"].replace("exit_", ""),
                      "pos": [round(px + dx * 8, 2), round(pz + dz * 8, 2)],
                      "yaw_deg": round(math.degrees(math.atan2(dx, dz)), 1),
                      "target_exit": e["id"]})

    # 出生带:4m 栅格自由区分解
    C4 = 4.0
    gw4 = int(floor_w / C4) + 1
    gh4 = int(floor_h / C4) + 1
    ox, oz = gx0, gy0
    occ4 = [[False] * gw4 for _ in range(gh4)]
    def occ_at(x, z):
        for w in walls:
            if abs(w["from"][0] - w["to"][0]) < 1e-6:
                x0, x1 = w["from"][0] - w["thickness"] / 2, w["from"][0] + w["thickness"] / 2
                z0, z1 = sorted((w["from"][1], w["to"][1]))
            else:
                z0, z1 = w["from"][1] - w["thickness"] / 2, w["from"][1] + w["thickness"] / 2
                x0, x1 = sorted((w["from"][0], w["to"][0]))
            if x0 - 0.5 <= x <= x1 + 0.5 and z0 - 0.5 <= z <= z1 + 0.5:
                return True
        return False
    for j in range(gh4):
        for i in range(gw4):
            occ4[j][i] = occ_at(ox + (i + 0.5) * C4, oz + (j + 0.5) * C4)
    runs = []
    for j in range(gh4):
        run = []
        for i in range(gw4):
            if not occ4[j][i]:
                run.append(i)
                continue
            if len(run) >= 2:
                runs.append((run[0], run[-1], j))
            run = []
        if len(run) >= 2:
            runs.append((run[0], run[-1], j))
    merged = []
    for z in runs:
        if merged and merged[-1][2] + 1 == z[2] and merged[-1][0] == z[0] and merged[-1][1] == z[1]:
            merged[-1][3] = z[2]
        else:
            merged.append([z[0], z[1], z[2], z[2]])
    spawn = []
    for i0, i1, j0, j1 in merged:
        x0 = ox + i0 * C4 + 0.5
        z0 = oz + j0 * C4 + 0.5
        w = (i1 - i0 + 1) * C4 - 1
        h = (j1 - j0 + 1) * C4 - 1
        if w < 7 or h < 3:      # 细墙(1800 凳)打散行间对齐:单行 3m 高也收
            continue
        spawn.append({"rect": [round(x0, 1), round(z0, 1), round(w, 1), round(h, 1)],
                      "weight": round(w * h, 1)})
    spawn.sort(key=lambda z: -z["weight"])
    spawn = spawn[:60]

    layout = {
        "name": "station_hongqiao",
        "spawn_mode": "burst",
        "floor": {"size": [round(floor_w, 2), round(floor_h, 2)]},
        "wall_height": 12.0,
        "wall_thickness": 0.4,
        "walls": walls,
        "exits": exits,
        "signs": signs,
        "spaces": [],
        "spawn_zones": spawn,
        "provenance": {
            "source": "Hongqiao.3dm via GLB meshes (single source of truth)",
            "extracted": "tools-ifc/hongqiao_layout_from_glb.py",
            "semantics": "墙=GLB 顶点 AABB+实例坐标(坐标永同源);座椅=GLB 连通"
                         "分量矩形;出入口=出口(zone 外缘门线);通道/走廊按 AI_Name "
                         "可通行;F1=地板(全足印联合 AABB)",
            "signs": "每门内 8m 自动生成",
        },
    }
    json.dump(layout, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("walls:", len(walls), "exits:", len(exits), "spawn:", len(spawn),
          "floor %.0fx%.0f" % (floor_w, floor_h), "->", OUT)


if __name__ == "__main__":
    main()
