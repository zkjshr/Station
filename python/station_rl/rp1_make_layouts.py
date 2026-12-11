"""RP1 phase 2 布局网格生成(fraction × radius)+ 堆叠预检(2026-09-27)。

用户裁决:防 1000 人堆叠——初始峰值单元密度须低于 jam 量级。机制依据:
- crowd_manager 出生最小间距 sep(station SPAWN_MIN_SEP=1.0,可经
  STATION_SPAWN_MIN_SEP 覆盖至 0-3 m);六角密堆上限 ≈ 0.866/sep² 人/m²
  (sep=0.6 → 2.41 人/m² 理论;工程留量取 2.9 预检线?不——理论 2.41,
  预检线取 2.9 会漏。修正:预检线 = 0.9 × 六角密堆)。
  0.866/0.6² = 2.406 → 预检线 2.16 ped/m²。
- 热点圆为极坐标均匀采样(r = hotspot_radius),圆内人数 = fraction × N。

网格(r=15 覆盖低浓度,r=10 覆盖高浓度;均在 sep=0.6 容量内):
  r=15: f ∈ {0.05, 0.20, 0.40, 0.65, 0.85} → ρ_hot {0.07..0.40}
  r=10: f ∈ {0.40, 0.65, 0.85} → ρ_hot {1.27, 2.07, 2.71}

等等——r=10, f=0.85 → 850/314 = 2.71 ped/m² 超过预检线 2.16!
砍掉:r=10 只保留 f ∈ {0.40, 0.65}(1.27, 2.07)。高浓度端由
r=15 的 f=0.85(0.40)不衔接……密度轴出现空洞。替代:加 r=12?
π×144=452;f=0.85 → 1.88 ✓;f=0.95 → 2.10 ✓(贴线)。
最终网格(sep=0.6,预检线 2.16):
  r=15: f {0.05, 0.20, 0.40, 0.65, 0.85}  ρ {0.07, 0.28, 0.57, 0.92, 1.20}
  r=12: f {0.65, 0.85, 0.95}              ρ {1.44, 1.88, 2.10}
  r=10: f {0.40, 0.65}                    ρ {1.27, 2.07}
共 10 配置;ρ_hot 轴 0.07-2.10 ped/m²,单调覆盖 + 双半径交叉点(0.65 档
r∈{10,12,15} 可分离"浓度"与"半径"效应)。

输出:python/runs/rp1_layouts/layout_v{N}_f{frac}_r{rad}.json
(基底 = archive v3cal 8 底布局;只改 hotspot_fraction/hotspot_radius/name)。
"""
from __future__ import annotations

import json
import math
import os

BASE_DIR = ("/Volumes/MacSSD/Library/Unreal Projects/Godot_HelloWord/"
            "archive/2026-09-10/runs/python_runs/v3cal/layouts")
OUT_DIR = "/Volumes/MacSSD/Library/Unreal Projects/Godot_HelloWord/python/runs/rp1_layouts"
BASE_LAYOUTS = ["layout_v9.json", "layout_v17.json", "layout_v19.json",
                "layout_v22.json", "layout_v27.json", "layout_v31.json",
                "layout_v39.json", "layout_v41.json"]
N_PED = 1000
SEP = 0.6
HEX = 0.8660254          # 六角密堆常数 sqrt(3)/2
PRECHECK_LINE = 0.9 * HEX / SEP**2    # 2.16 ped/m2

GRID = [(15, 0.05), (15, 0.20), (15, 0.40), (15, 0.65), (15, 0.85),
        (12, 0.65), (12, 0.85), (12, 0.95),
        (10, 0.40), (10, 0.65)]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    made, rejected = [], []
    for radius, frac in GRID:
        rho = frac * N_PED / (math.pi * radius * radius)
        ok = rho <= PRECHECK_LINE
        tag = "r%d_f%.2f" % (radius, frac)
        if not ok:
            rejected.append((tag, rho))
            continue
        for base in BASE_LAYOUTS:
            j = json.load(open(os.path.join(BASE_DIR, base)))
            stem = base.replace(".json", "")
            j["name"] = "%s_%s" % (stem, tag)
            j["hotspot_radius"] = float(radius)
            j["hotspot_fraction"] = float(frac)
            out = os.path.join(OUT_DIR, "%s_%s.json" % (stem, tag))
            json.dump(j, open(out, "w"), ensure_ascii=False, indent=1)
            made.append(out)
        print("%s rho_hot=%.2f ped/m2  %s 预检%s" %
              (tag, rho, "x%d" % len(BASE_LAYOUTS), "OK" if ok else "REJECT"))
    print("made %d layouts -> %s" % (len(made), OUT_DIR))
    if rejected:
        print("REJECTED:", rejected)
    json.dump({"sep": SEP, "precheck_line": PRECHECK_LINE,
               "grid": [{"radius": r, "fraction": f,
                         "rho_hot": f * N_PED / (math.pi * r * r)}
                        for r, f in GRID],
               "n_layouts": len(made)},
              open(os.path.join(OUT_DIR, "grid_manifest.json"), "w"),
              indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
