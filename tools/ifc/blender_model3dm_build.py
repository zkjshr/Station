# -*- coding: utf-8
"""Model.3dm(dump3.json 几何) -> Blender 场景(供导入/查看)。

数据源:stages/rhino/model_3dm_dump3.json(Rhino 提取,mm 坐标,未居中)。
做法:每对象 polys 用仓库同款 slab_decompose 切矩形,按对象 zmin/zmax
挤出成盒;按图层分对象配色(蓝=检票口,黄=座椅,深灰=墙,品红=设备用房)。
运行:blender -b -P tools/ifc/blender_model3dm_build.py
"""
import json
import os

import bpy
import bmesh
from mathutils import Vector

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "stages", "rhino", "model_3dm_dump3.json")
OUT = os.path.join(ROOT, "runs", "blender", "model_3dm.blend")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

LAYER_COLOR = {
    "Check":        (0.29, 0.50, 0.83, 1.0),   # 蓝 检票口(高大障碍)
    "Seat":         (0.95, 0.78, 0.27, 1.0),   # 黄 座椅
    "WALL - Copy":  (0.23, 0.23, 0.23, 1.0),   # 深灰 墙体
    "FacilityRoom": (0.76, 0.25, 0.69, 1.0),   # 品红 设备用房
    "出口区域":      (0.20, 0.85, 0.35, 1.0),   # 绿 出口
    "FLOOR - Copy": (0.93, 0.93, 0.90, 1.0),   # 浅灰 地面(压成薄片)
}

def slab_decompose(pg):
    """与 tools/ifc/3dm_dump_to_layout.py 同款:x 板条分解,回/L 形皆可。"""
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
            if ax != bx and (ax <= x0 <= bx or bx <= x0 <= ax):
                ys.append(ay + (x0 - ax) / (bx - ax) * (by - ay))
            if ax != bx and (ax <= x1 <= bx or bx <= x1 <= ax):
                ys.append(ay + (x1 - ax) / (bx - ax) * (by - ay))
        if len(ys) >= 2:
            rects.append((x0, x1, min(ys), max(ys)))
    return rects

d = json.load(open(SRC, encoding="utf-8"))
objs = d["objects"]

floor = next(o for o in objs if o["layer"] == "FLOOR - Copy")
fx = [p[0] for poly in floor["polys"] for p in poly]
fy = [p[1] for poly in floor["polys"] for p in poly]
cx, cy = (min(fx) + max(fx)) / 2, (min(fy) + max(fy)) / 2

bpy.ops.wm.read_homefile(use_empty=True)
mats = {}
for layer, col in LAYER_COLOR.items():
    m = bpy.data.materials.new("mat_" + layer)
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = col
    b.inputs["Roughness"].default_value = 0.85
    mats[layer] = m

bm_map = {}
counts = {}
for o in objs:
    layer = o["layer"]
    z0 = (o.get("zmin", 0.0)) / 1000.0
    z1 = (o.get("zmax", 0.0)) / 1000.0
    if layer == "FLOOR - Copy":
        z1 = z0 + 0.05
    h = max(0.02, z1 - z0)
    bm = bm_map.setdefault(layer, bmesh.new())
    for poly in o["polys"]:
        for (rx0, rx1, ry0, ry1) in slab_decompose(poly):
            if rx1 - rx0 < 1 or ry1 - ry0 < 1:
                continue
            bmesh.ops.create_cube(bm, size=1.0)
            sx, sy = (rx1 - rx0) / 1000.0, (ry1 - ry0) / 1000.0
            cxw = ((rx0 + rx1) / 2 - cx) / 1000.0
            cyw = ((ry0 + ry1) / 2 - cy) / 1000.0
            for v in bm.verts[-8:]:
                v.co.x = v.co.x * sx + cxw
                v.co.y = v.co.y * sy + cyw
                v.co.z = v.co.z * h + (z0 + h / 2)
            counts[layer] = counts.get(layer, 0) + 1

for layer, bm in bm_map.items():
    me = bpy.data.meshes.new("m_" + layer)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(layer, me)
    ob.data.materials.append(mats[layer])
    bpy.context.collection.objects.link(ob)

bpy.ops.object.light_add(type="SUN", location=(0, 0, 60))
bpy.context.object.data.energy = 2.0
bpy.ops.object.camera_add(location=(95, -100, 80), rotation=(1.12, 0, 0.75))
bpy.context.scene.camera = bpy.context.object

bpy.ops.wm.save_as_mainfile(filepath=OUT)
print("SAVED", OUT, "| boxes per layer:", counts, flush=True)
