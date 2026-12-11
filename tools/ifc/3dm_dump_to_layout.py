#!/usr/bin/env python3
"""Model.3dm 提取数据 -> Godot 布局 JSON(station_builder 可直接消费)。

语义(用户 2026-10-07 裁决):
- Check = 检票口,按障碍(实心块,不可通行);
- 出口区域 4 对象 = 真实出口,overlap 即进入排队等待吸收;墙缺口仅示意;
- WALL - Copy = 墙体(回字形环,L 形已按 x 板条分解为矩形腿);
- Seat / FacilityRoom = 障碍块;FLOOR - Copy = 场地。
- 本模型无标识牌图层 -> signs 空(牌需后续 sidecar/生成器补)。

坐标:Rhino mm -> m,场地中心平移到原点。输出 stages/rhino/model_3dm_layout.json。
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "stages", "rhino", "model_3dm_dump3.json")
OUT = os.path.join(ROOT, "stages", "rhino", "model_3dm_layout.json")

# 需要复检的 L 形分解结果直接取 dump3 重新分解,保证单源
def poly_area(pg):
    s = 0
    for i in range(len(pg)):
        x1, y1 = pg[i]
        x2, y2 = pg[(i + 1) % len(pg)]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2


def slab_decompose(pg):
    xs = sorted({round(p[0]) for p in pg})
    rects = []
    for i in range(len(xs) - 1):
        x0, x1 = xs[i], xs[i + 1]
        if x1 - x0 < 1:
            continue
        ys = []
        for j in range(len(pg)):
            ax, ay = pg[j]
            bx, by = pg[(j + 1) % len(pg)]
            lo, hi = sorted((ax, bx))
            if lo <= x0 + 0.5 and x1 - 0.5 <= hi:
                if abs(ax - bx) < 1:
                    ys += [ay, by]
                else:
                    ys += [ay]
        if not ys:
            continue
        rects.append([x0, min(ys), x1, max(ys)])
    return rects


def rect_to_wall(rc, thickness_min=0.3):
    """矩形 -> {from,to,thickness}:长轴为中心线,短轴为厚度(米,场地坐标系)。"""
    x0, y0, x1, y1 = rc
    w, h = x1 - x0, y1 - y0
    if w >= h:
        return {"from": [x0, (y0 + y1) / 2], "to": [x1, (y0 + y1) / 2],
                "thickness": max(h, thickness_min)}
    return {"from": [(x0 + x1) / 2, y0], "to": [(x0 + x1) / 2, y1],
            "thickness": max(w, thickness_min)}


def rect_subtract(rc, holes, tol=0.25):
    """矩形减去若干矩形(轴对齐):返回剩余矩形列表(切条法)。
    用途:出口区域穿过墙环,墙必须在门线处让开,否则出口被封死。"""
    pieces = [list(rc)]
    for hx0, hy0, hx1, hy1 in holes:
        nxt = []
        for x0, y0, x1, y1 in pieces:
            if hx0 >= x1 - tol or hx1 <= x0 + tol or hy0 >= y1 - tol or hy1 <= y0 + tol:
                nxt.append([x0, y0, x1, y1])          # 不相交,原样保留
                continue
            if hx0 > x0 + tol:
                nxt.append([x0, y0, hx0, y1])          # 左条
            if hx1 < x1 - tol:
                nxt.append([hx1, y0, x1, y1])          # 右条
            mx0, mx1 = max(x0, hx0), min(x1, hx1)
            if hy0 > y0 + tol:
                nxt.append([mx0, y0, mx1, hy0])        # 下条
            if hy1 < y1 - tol:
                nxt.append([mx0, hy1, mx1, y1])        # 上条
        pieces = nxt
    return pieces


# 按层配色(与 plan_check 核对图一致,便于人眼比对)
LAYER_COLORS = {
    "WALL - Copy": "#c040b0",
    "FacilityRoom": "#4a7fd4",
    "Check": "#f2c744",
    "Seat": "#3a3a3a",
}


def main():
    data = json.load(open(SRC, encoding="utf-8"))
    assert data["unit"] == "mm"
    objs = data["objects"]

    by_layer = {}
    for o in objs:
        by_layer.setdefault(o["layer"], []).append(o)

    floor = by_layer["FLOOR - Copy"][0]
    fpoly = floor["polys"][0]
    fx = [p[0] for p in fpoly]
    fy = [p[1] for p in fpoly]
    cx, cy = (min(fx) + max(fx)) / 2, (min(fy) + max(fy)) / 2
    floor_w = (max(fx) - min(fx)) / 1000
    floor_h = (max(fy) - min(fy)) / 1000

    def to_m(rc):
        return [(rc[0] - cx) / 1000, (rc[1] - cy) / 1000,
                (rc[2] - cx) / 1000, (rc[3] - cy) / 1000]

    walls = []
    # 先收集出口区域矩形(场地坐标):墙环要在门线处让开
    zone_rects = []
    for o in by_layer.get("出口区域", []):
        pg = o["polys"][0]
        xs = [p[0] for p in pg]
        ys = [p[1] for p in pg]
        zone_rects.append([(min(xs) - cx) / 1000, (min(ys) - cy) / 1000,
                           (max(xs) - cx) / 1000, (max(ys) - cy) / 1000])
    for lay in ("WALL - Copy", "FacilityRoom", "Check", "Seat"):
        for o in by_layer.get(lay, []):
            for pg in o["polys"]:
                raw = slab_decompose(pg) if len(pg) > 4 else [
                        [min(p[0] for p in pg), min(p[1] for p in pg),
                         max(p[0] for p in pg), max(p[1] for p in pg)]]
                for rc in raw:
                    tm = to_m(rc)
                    # 出口区穿过墙环(Seat/Check 不与出口区相交,减法无副作用)
                    pieces = rect_subtract(tm, zone_rects) if lay == "WALL - Copy" else [tm]
                    for pc in pieces:
                        w = rect_to_wall(pc)
                        w["thickness"] = round(w["thickness"], 3)
                        if lay in LAYER_COLORS:
                            w["color"] = LAYER_COLORS[lay]
                        walls.append(w)

    # 出口:门线取本区域**外边缘线**(贴墙环内侧面,行人可达、overlap 即排队),
    # axis = 门线方向;zone = 出口区域脚印(可视化半透明色块)。
    # 注意 pos 必须与 zone 同侧——上一版 marker 贴场地最外缘且与 zone 分居
    # 两端,标签/条带脱离区域几何(2026-10-07 用户指正)。
    exits = []
    for o in by_layer.get("出口区域", []):
        pg = o["polys"][0]
        xs = [p[0] for p in pg]
        ys = [p[1] for p in pg]
        zx0, zx1 = (min(xs) - cx) / 1000, (max(xs) - cx) / 1000
        zy0, zy1 = (min(ys) - cy) / 1000, (max(ys) - cy) / 1000
        half_w, half_h = floor_w / 2, floor_h / 2
        # 哪个边缘最近,门线就贴哪条边(取该侧 zone 自身的外边缘坐标)
        d = [abs(zx1 - half_w), abs(zx0 + half_w), abs(zy1 - half_h), abs(zy0 + half_h)]
        side = d.index(min(d))
        zone = [round(zx0, 2), round(zy0, 2), round(zx1, 2), round(zy1, 2)]
        if side == 0:
            exits.append({"id": "exit_east", "pos": [round(zx1, 2), round((zy0 + zy1) / 2, 2)],
                          "width": round(zy1 - zy0, 2), "axis": "z", "zone": zone})
        elif side == 1:
            exits.append({"id": "exit_west", "pos": [round(zx0, 2), round((zy0 + zy1) / 2, 2)],
                          "width": round(zy1 - zy0, 2), "axis": "z", "zone": zone})
        elif side == 2:
            exits.append({"id": "exit_north", "pos": [round((zx0 + zx1) / 2, 2), round(zy1, 2)],
                          "width": round(zx1 - zx0, 2), "axis": "x", "zone": zone})
        else:
            exits.append({"id": "exit_south", "pos": [round((zx0 + zx1) / 2, 2), round(zy0, 2)],
                          "width": round(zx1 - zx0, 2), "axis": "x", "zone": zone})

    # 出生区 = 座椅层外包围盒内缩 1m(座椅所在的开敞候车区)
    seat_rects = [to_m([min(p[0] for p in o["polys"][0]), min(p[1] for p in o["polys"][0]),
                        max(p[0] for p in o["polys"][0]), max(p[1] for p in o["polys"][0])])
                  for o in by_layer.get("Seat", [])]
    sx0 = min(r[0] for r in seat_rects) + 1
    sy0 = min(r[1] for r in seat_rects) + 1
    sx1 = max(r[2] for r in seat_rects) - 1
    sy1 = max(r[3] for r in seat_rects) - 1

    layout = {
        "name": "model_3dm_waiting_hall",
        "spawn_mode": "burst",
        "floor": {"size": [round(floor_w, 2), round(floor_h, 2)]},
        "wall_height": 4.0,
        "wall_thickness": 0.4,
        "walls": walls,
        "exits": exits,
        "signs": [],
        "spaces": [{"id": "space_waiting_hall", "name": "Waiting Hall",
                    "polygon": [[-floor_w / 2, -floor_h / 2], [floor_w / 2, -floor_h / 2],
                                [floor_w / 2, floor_h / 2], [-floor_w / 2, floor_h / 2]]}],
        "spawn_zones": [{"rect": [round(sx0, 2), round(sy0, 2),
                                  round(sx1 - sx0, 2), round(sy1 - sy0, 2)],
                         "weight": 1.0}],
        "provenance": {
            "source": "Model.3dm (Rhino 8)",
            "extracted": "tools-ifc/3dm_dump_to_layout.py via rhino-mcp-router",
            "semantics": "Check=检票口按障碍;出口区域4对象=出口(overlap即排队吸收);缺口仅示意",
            "signs": "模型无牌图层,signs 空——RL/WM 用前需 sidecar 或 layout_gen 补牌",
        },
    }
    json.dump(layout, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("walls:", len(walls), "exits:", len(exits), "->", OUT)
    for e in exits:
        print("  ", e)


if __name__ == "__main__":
    main()
