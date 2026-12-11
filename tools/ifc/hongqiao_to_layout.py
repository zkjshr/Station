#!/usr/bin/env python3
"""Hongqiao.3dm 提取数据 -> Godot 布局 JSON(新场景 station_hongqiao 用)。

输入:stages/rhino/hongqiao_dump.json(多边形,175 对象)
     stages/rhino/hongqiao_raster.json(1m 栅格矩形,76 个无多边形对象)
语义(沿用 Model.3dm 裁决口径,自动规则):
- F1 = 楼层板(场地);z-min 高于楼层板 0.6m 的对象 = 吊挂物(大屏),跳过;
- 出入口 = 出口(门线取本区域外边缘线,overlap 即排队吸收);
- 其余全部图层 = 障碍(检票口/检票闸机按障碍、楼梯按障碍、柱子/商铺/设施等);
- 无标识牌图层 -> signs 空。
单位 mm -> m,场地中心平移到原点。输出 stages/rhino/hongqiao_layout.json。
"""
from __future__ import annotations

import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_POLY = os.path.join(ROOT, "stages", "rhino", "hongqiao_dump.json")
SRC_RASTER = os.path.join(ROOT, "stages", "rhino", "hongqiao_raster.json")
OUT = os.path.join(ROOT, "stages", "rhino", "hongqiao_layout.json")

EXIT_LAYER = "出入口"
FLOOR_LAYER = "F1"
SKIP_LAYERS = {FLOOR_LAYER}

# 主图层配色(其余图层自动分配)
LAYER_COLORS = {
    "柱子": "#808080",
    "候车座椅": "#3a3a3a",
    "检票口": "#f2c744",
    "检票闸机": "#e8a13a",
    "建筑构件": "#c040b0",
    "默认": "#8a2a82",
    "楼梯": "#a0522d",
    "商铺": "#9467bd",
    "卫生间": "#4a7fd4",
    "售票处": "#2e8b57",
}
FALLBACK = ["#17becf", "#bcbd22", "#7f7f7f", "#ff7f0e", "#8c564b",
            "#e377c2", "#39619d", "#63a69f"]


def rect_subtract(rc, holes, tol=0.25):
    """矩形减去若干矩形(轴对齐切条):墙体挖出出口开口用。"""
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


def slab_decompose(pg):
    """直角多边形按 x 板条分解为矩形(mm)。"""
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


def largest_free_rect(occ, gw, gh):
    """占用栅格(真=障碍)中找包含中心的最大空矩形(直方图法)。"""
    hist = [0] * gw
    best = (0, 0, 0, 0, 0)  # area, x0, y0, x1, y1
    for y in range(gh):
        for x in range(gw):
            hist[x] = 0 if occ[y][x] else hist[x] + 1
        stack = []
        for x in range(gw + 1):
            h = hist[x] if x < gw else 0
            start = x
            while stack and stack[-1][1] >= h:
                sx, sh = stack.pop()
                area = sh * (x - sx)
                if area > best[0]:
                    best = (area, sx, y - sh + 1, x, y + 1)
                start = sx
            stack.append((start, h))
    _, x0, y0, x1, y1 = best
    return x0, y0, x1, y1


def main():
    poly = json.load(open(SRC_POLY, encoding="utf-8"))
    assert "millimeter" in poly["unit"].lower()

    floor = next(o for o in poly["objects"] if o["layer"] == FLOOR_LAYER)
    fb = floor["bbox"]
    cx, cy = (fb[0] + fb[3]) / 2, (fb[1] + fb[4]) / 2
    floor_w, floor_h = (fb[3] - fb[0]) / 1000, (fb[4] - fb[1]) / 1000
    floor_top = fb[5]          # 楼层板**顶面**: objects 的 z 基准(底面 9593 是板厚)
    raster_objs = json.load(open(SRC_RASTER, encoding="utf-8"))["objects"]
    assert len(raster_objs) == len(poly["objects"])

    def to_m(rc):
        return [(rc[0] - cx) / 1000, (rc[1] - cy) / 1000,
                (rc[2] - cx) / 1000, (rc[3] - cy) / 1000]

    def rect_to_wall(rc):
        x0, y0, x1, y1 = rc
        w, h = x1 - x0, y1 - y0
        if w >= h:
            return {"from": [x0, (y0 + y1) / 2], "to": [x1, (y0 + y1) / 2],
                    "thickness": round(max(h, 0.1), 3)}
        return {"from": [(x0 + x1) / 2, y0], "to": [(x0 + x1) / 2, y1],
                "thickness": round(max(w, 0.1), 3)}

    walls = []
    exits = []
    occ_cells = 2.0          # spawn 占用栅格步长 m
    gw = int(floor_w / occ_cells) + 1
    gh = int(floor_h / occ_cells) + 1
    occ = [[False] * gw for _ in range(gh)]

    def mark_occ(rc):
        x0, y0, x1, y1 = rc
        for iy in range(max(0, int((y0 + floor_h / 2) / occ_cells)),
                        min(gh, int((y1 + floor_h / 2) / occ_cells) + 1)):
            for ix in range(max(0, int((x0 + floor_w / 2) / occ_cells)),
                            min(gw, int((x1 + floor_w / 2) / occ_cells) + 1)):
                occ[iy][ix] = True

    # 物体级 AI 语义(源 3dm User Text):名称/描述含"通道/走廊"的结构是
    # 可通行元素(连接走廊、检票通道),不能当障碍固化——否则西出口与
    # 东侧走廊被封死(用户指认 + AI_Description 证实 2026-10-12)
    attrs_by_obj = {a['obj']: a.get('user_text', {}) for a in json.load(
        open('stages/rhino/hongqiao_attributes.json', encoding='utf-8'))['objects']}
    # 凳矩形是 GLB 局部坐标(以物体几何中心为原点),加回实例世界中心
    # (centers.json = 虹桥原点系 Blender 坐标)才是世界位置——直接用局部
    # 坐标会把 1800 条凳子全堆到场地原点(2026-10-14 用户目击复核)。
    _centers = json.load(open('stages/rhino/hongqiao_glb/centers.json', encoding='utf-8'))
    seat_detail = {}
    for sr in json.load(open('stages/rhino/hongqiao_seats_detailed.json', encoding='utf-8')):
        c = _centers.get(sr['obj'], [0, 0, 0])
        seat_detail.setdefault(sr['obj'], []).append({
            'rect_mm': [sr['rect_mm'][0] + c[0] * 1000, sr['rect_mm'][1] + c[1] * 1000,
                        sr['rect_mm'][2] + c[0] * 1000, sr['rect_mm'][3] + c[1] * 1000]})

    def is_walkable_structure(obj_id):
        ut = attrs_by_obj.get(obj_id, {})
        txt = (ut.get('AI_Name', '') + ut.get('AI_Description', ''))
        return ('通道' in txt) or ('走廊' in txt)

    # 出口(先处理,墙环要让位的需求同 Model.3dm——虹桥环无 L 墙,跳过减法)
    zone_rects = []
    for o in poly["objects"]:
        if o["layer"] != EXIT_LAYER:
            continue
        for pg in o["polys"]:
            xs = [p[0] for p in pg]
            ys = [p[1] for p in pg]
            zone_rects.append([(min(xs) - cx) / 1000 - 0.5, (min(ys) - cy) / 1000 - 0.5,
                               (max(xs) - cx) / 1000 + 0.5, (max(ys) - cy) / 1000 + 0.5])
    for n, zr in enumerate(sorted(zone_rects, key=lambda r: (-r[3], r[0]))):
        zx0, zy0, zx1, zy1 = zr
        half_w, half_h = floor_w / 2, floor_h / 2
        d = [abs(zx1 - half_w), abs(zx0 + half_w), abs(zy1 - half_h), abs(zy0 + half_h)]
        side = d.index(min(d))
        zone = [round(zx0, 2), round(zy0, 2), round(zx1, 2), round(zy1, 2)]
        # 门线取本区域**外边缘**(场地边界侧):行人穿过整个出口缓冲区
        # (zone)抵达最外缘才被吸收——全部停在门线内半圆,可正常入队。
        # (内缘版实测:人群涌过门线落入外半圆,门袋死锁,68 人永挂
        # t=255s 诊断 2026-10-14;外缘版早期失利是墙未开口,现已修复)
        if side == 0:
            exits.append({"id": "exit_e%d" % n, "pos": [round(zx1, 2), round((zy0 + zy1) / 2, 2)],
                          "width": round(zy1 - zy0, 2), "axis": "z", "zone": zone})
        elif side == 1:
            exits.append({"id": "exit_w%d" % n, "pos": [round(zx0, 2), round((zy0 + zy1) / 2, 2)],
                          "width": round(zy1 - zy0, 2), "axis": "z", "zone": zone})
        elif side == 2:
            exits.append({"id": "exit_n%d" % n, "pos": [round((zx0 + zx1) / 2, 2), round(zy1, 2)],
                          "width": round(zx1 - zx0, 2), "axis": "x", "zone": zone})
        else:
            exits.append({"id": "exit_s%d" % n, "pos": [round((zx0 + zx1) / 2, 2), round(zy0, 2)],
                          "width": round(zx1 - zx0, 2), "axis": "x", "zone": zone})

    fallback_i = 0
    layer_color = {}
    for oi, (o, ro) in enumerate(zip(poly["objects"], raster_objs)):
        lay = o["layer"]
        if lay in SKIP_LAYERS:
            continue
        if is_walkable_structure("hq_%03d" % oi):
            continue                              # 通道/走廊:可通行,不作障碍
        if lay == "候车座椅":
            # 座椅重做(2026-10-14 用户裁决):整块实心障碍是 agent 冻结根因,
            # 改用 Blender 连通分量提取的逐凳矩形(1800 条,排间走道留给 navmesh)
            for sr in seat_detail.get("hq_%03d" % oi, []):
                pc = to_m(sr["rect_mm"])
                w = rect_to_wall(pc)
                w["color"] = color
                w["height"] = 0.9
                walls.append(w)
                mark_occ(pc)
            continue
        if o["bbox"][2] > floor_top + 600:
            continue                              # 吊挂物(大屏等)
        if lay not in layer_color:
            layer_color[lay] = LAYER_COLORS.get(
                lay, FALLBACK[fallback_i % len(FALLBACK)])
            if lay not in LAYER_COLORS:
                fallback_i += 1
        color = layer_color[lay]
        # 优先精确多边形;没有则用光栅矩形。
        # 建筑构件(墙环)减去出口区足印:每个出口留出真实可通行开口
        # (此前墙环横穿出口区,行人整体被封死;连通性诊断 2026-10-12)
        # 源对象真实高度(米):座椅 0.9 / 检票 4 / 柱墙 12 —— 不再统一 12m 长条
        obj_h = max(0.3, (o["bbox"][5] - o["bbox"][2]) / 1000.0)
        if o["polys"]:
            for pg in o["polys"]:
                for rc in (slab_decompose(pg) if len(pg) > 4 else
                           [[min(p[0] for p in pg), min(p[1] for p in pg),
                             max(p[0] for p in pg), max(p[1] for p in pg)]]):
                    tm = to_m(rc)
                    pieces = (rect_subtract(tm, zone_rects)
                              if lay == "建筑构件" else [tm])
                    for pc in pieces:
                        w = rect_to_wall(pc)
                        w["color"] = color
                        w["height"] = round(obj_h, 2)
                        walls.append(w)
                        mark_occ(pc)
        else:
            for rc in ro.get("rects", []):
                w = rect_to_wall(to_m(rc))
                w["color"] = color
                w["height"] = round(obj_h, 2)
                walls.append(w)
                mark_occ(to_m(rc))

    # 标识牌:每个出口门线内侧 8m 一块,朝向场心,指向本出口
    # (源 3dm 无牌图层;没有牌 episode_controller 注册不到 agent)
    signs = []
    for e in exits:
        px, pz = e['pos']
        d = math.hypot(px, pz) or 1.0
        dx, dz = -px / d, -pz / d
        yaw = round(math.degrees(math.atan2(dx, dz)), 1)
        signs.append({"id": "sign_" + e["id"].replace("exit_", ""),
                      "pos": [round(px + dx * 8, 2), round(pz + dz * 8, 2)],
                      "yaw_deg": yaw, "target_exit": e["id"]})
    L_signs = signs

    # spawn:4m 粗栅格自由区贪心分解(逐行连续段 + 同段竖向合并),
    # 面积 >= 48 m2 的矩形各自成带(weight=面积)——行人铺满全部可走区域
    C4 = 4.0
    gw4 = int(floor_w / C4) + 1
    gh4 = int(floor_h / C4) + 1
    occ4 = [[False] * gw4 for _ in range(gh4)]
    for j4 in range(gh4):
        for i4 in range(gw4):
            x0 = -floor_w / 2 + i4 * C4
            z0 = -floor_h / 2 + j4 * C4
            hit = False
            for dz in range(2):
                for dx in range(2):
                    zz = -floor_h / 2 + j4 * C4 + dz * 2
                    xx = -floor_w / 2 + i4 * C4 + dx * 2
                    iy = int(zz / 2)
                    ix = int(xx / 2)
                    if 0 <= iy < gh and 0 <= ix < gw and occ[iy][ix]:
                        hit = True
            occ4[j4][i4] = hit
    runs = []
    for j4 in range(gh4):
        run = []
        for i4 in range(gw4):
            if not occ4[j4][i4]:
                run.append(i4)
                continue
            if len(run) >= 2:
                runs.append((run[0], run[-1], j4))
            run = []
        if len(run) >= 2:
            runs.append((run[0], run[-1], j4))
    merged = []
    for z in runs:
        if merged and merged[-1][2] + 1 == z[2] and merged[-1][0] == z[0] and merged[-1][1] == z[1]:
            merged[-1][3] = z[2]
        else:
            merged.append([z[0], z[1], z[2], z[2]])
    spawn_zone_list = []
    for ix0, ix1, jy0, jy1 in merged:
        x0 = -floor_w / 2 + ix0 * C4 + 0.5
        z0 = -floor_h / 2 + jy0 * C4 + 0.5
        w = (ix1 - ix0 + 1) * C4 - 1
        h = (jy1 - jy0 + 1) * C4 - 1
        if w < 7 or h < 7:
            continue
        spawn_zone_list.append({"rect": [round(x0, 1), round(z0, 1),
                                          round(w, 1), round(h, 1)],
                                 "weight": round(w * h, 1)})
    spawn_zone_list.sort(key=lambda z: -z["weight"])
    spawn_zone_list = spawn_zone_list[:40]
    spawn_zone_list = spawn_zone_list[:40]

    layout = {
        "name": "station_hongqiao",
        "spawn_mode": "burst",
        "floor": {"size": [round(floor_w, 2), round(floor_h, 2)]},
        "wall_height": 12.0,
        "wall_thickness": 0.4,
        "walls": walls,
        "exits": exits,
        "signs": L_signs,
        "spaces": [{"id": "space_hall", "name": "Hongqiao Waiting Hall",
                    "polygon": [[-floor_w / 2, -floor_h / 2], [floor_w / 2, -floor_h / 2],
                                [floor_w / 2, floor_h / 2], [-floor_w / 2, floor_h / 2]]}],
        "spawn_zones": spawn_zone_list,
        "provenance": {
            "source": "Hongqiao.3dm (Rhino 8, 251 objects, mm)",
            "extracted": "tools-ifc/hongqiao_to_layout.py via rhino-mcp-router",
            "semantics": "出入口=出口(zone 外边缘线为吸收线);F1=楼层板;"
                         "z-min 高于板 0.6m 的吊挂物(大屏)跳过;其余图层全按障碍",
            "signs": "模型无牌图层,signs 空",
        },
    }
    json.dump(layout, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("walls:", len(walls), "exits:", len(exits),
          "floor: %.0f x %.0f m" % (floor_w, floor_h),
          "spawn:", layout["spawn_zones"][0]["rect"], "->", OUT)


if __name__ == "__main__":
    main()
