#!/usr/bin/env python3
"""从候车厅平面图 PNG 像素级提取布局几何(一次性审计工具)。

用途:python/gen_img_waiting_hall.py 中内嵌的几何常量由本脚本从原图
(2026-09-19 用户提供的手绘/制图平面图)提取而来,本脚本留档以便复核
"图上坐标 → 布局 JSON" 的换算链。

标定:假定图中浅灰大厅矩形 = X∈[-3000,3000] cm, Y∈[-5500,5500] cm
(60 m × 110 m),用其像素包围盒做线性映射;用出口/墙块的对称性自检。

用法:
    python3 tools/extract_layout_from_figure.py <figure.png>
"""
from __future__ import annotations

import json
import sys

import numpy as np
from PIL import Image
from scipy import ndimage


def components(mask: np.ndarray, min_area: int = 40):
    lab, n = ndimage.label(mask)
    out = []
    for sl in ndimage.find_objects(lab):
        h = sl[0].stop - sl[0].start
        w = sl[1].stop - sl[1].start
        if h * w < min_area:
            continue
        out.append((sl[1].start, sl[0].start, sl[1].stop, sl[0].stop))  # x0,y0,x1,y1
    return out


def main() -> None:
    im = np.asarray(Image.open(sys.argv[1]).convert("RGB")).astype(int)
    H, W, _ = im.shape
    R, G, B = im[..., 0], im[..., 1], im[..., 2]

    # ---- 掩码(容差覆盖抗锯齿) ----
    hall = (abs(R - 246) < 4) & (abs(G - 246) < 4) & (abs(B - 246) < 4)
    blue = (abs(R - 79) < 50) & (abs(G - 116) < 50) & (abs(B - 226) < 50)
    yellow = (R > 225) & (G > 175) & (G < 230) & (B < 120)
    pink = (R > 210) & (R - G > 10) & (R - B > 10) & (G > 180)
    maroon = (R > 90) & (R < 190) & (G < 70) & (B < 80)
    gray = (abs(R - G) < 8) & (abs(G - B) < 8) & (R > 200) & (R < 240)

    # ---- 标定:大厅矩形(最大连通域) ----
    hb = max(components(hall, 2000), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    hx0, hy0, hx1, hy1 = hb
    hall_w_px, hall_h_px = hx1 - hx0, hy1 - hy0
    aspect = hall_w_px / hall_h_px
    print(f"hall px bbox = {hb}  aspect(w/h) = {aspect:.4f}  (期望 6000/11000 = {6000/11000:.4f})")

    def px2cm_x(px: float) -> float:
        return (px - hx0) / hall_w_px * 6000 - 3000

    def px2cm_y(px: float) -> float:
        return 5500 - (px - hy0) / hall_h_px * 11000

    def box2cm(b):
        x0, y0, x1, y1 = b
        cx = (px2cm_x(x0) + px2cm_x(x1)) / 2
        cy = (px2cm_y(y0) + px2cm_y(y1)) / 2
        w = px2cm_x(x1) - px2cm_x(x0)
        h = px2cm_y(y0) - px2cm_y(y1)
        return [round(cx), round(cy), round(w), round(h)]

    def keep_hall_area(boxes, pad=60):
        return [b for b in boxes if b[1] < hy1 + 150 and b[3] > hy0 - 150]

    print("\n-- blue wall blocks (cx, cy, w, h) cm --")
    for b in sorted(keep_hall_area(components(blue)), key=lambda b: (b[1], b[0])):
        print(box2cm(b))

    print("\n-- yellow exits --")
    for b in sorted(keep_hall_area(components(yellow, 100)), key=lambda b: (b[1], b[0])):
        print(box2cm(b))

    print("\n-- gray seat strips (前 40) --")
    strips = keep_hall_area(components(gray, 300))
    strips_cm = sorted((box2cm(b) for b in strips), key=lambda c: (-c[1], c[0]))
    for c in strips_cm[:40]:
        print(c)
    print(f"  total strips = {len(strips_cm)}")

    print("\n-- maroon sign bodies --")
    for b in sorted(keep_hall_area(components(maroon, 30)), key=lambda b: (b[1], b[0])):
        print(box2cm(b), "pxbox", b)

    print("\n-- pink circles (影响圈) --")
    for b in sorted(keep_hall_area(components(pink, 500)), key=lambda b: (b[1], b[0])):
        print(box2cm(b))


if __name__ == "__main__":
    main()
