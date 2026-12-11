import bpy, bmesh, json, os
from mathutils import Vector

SRC_OBJ = r'D:/GodotProject/WordModel/stages/rhino/hongqiao_glb/hongqiao_all.obj'
OUT_DIR = r'D:/GodotProject/WordModel/stages/rhino/hongqiao_glb'
REPORT = os.path.join(OUT_DIR, 'watertight_report.json')
MANIFEST = r'D:/GodotProject/WordModel/stages/rhino/hongqiao_glb/obj_manifest.json'
MERGE_DIST = 0.001
SOLIDIFY = 0.05

bpy.ops.wm.read_homefile(use_empty=True)
bpy.ops.wm.obj_import(filepath=SRC_OBJ)
objs = [o for o in bpy.context.scene.objects if o.type == 'MESH']
mdata = json.load(open(MANIFEST, encoding='utf-8'))['objects']
man = {m['obj']: m for m in mdata}
col = {m['obj']: m.get('color', [0.6, 0.6, 0.6]) for m in mdata}
print('FINAL imported:', len(objs), flush=True)

def world_bbox(o):
    pts = [o.matrix_world @ Vector(c) for c in o.bound_box]
    xs = [p.x for p in pts]; ys = [p.y for p in pts]; zs = [p.z for p in pts]
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))

def boundary(me):
    bm = bmesh.new(); bm.from_mesh(me)
    b = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    bm.free()
    return b

# 全局平面足印(F1 楼板用)
gx0 = gy0 = 1e18; gx1 = gy1 = -1e18
for o in objs:
    (a, b, _), (c, d, _) = world_bbox(o)
    gx0 = min(gx0, a); gy0 = min(gy0, b); gx1 = max(gx1, c); gy1 = max(gy1, d)

report = []
done = 0
for o in objs:
    layer = man[o.name]['layer']
    # 焊接 + 法线
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.remove_doubles(threshold=MERGE_DIST)
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode='OBJECT')
    # 封闭性
    b = boundary(o.data)
    method = 'weld'
    if b > 0:
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.fill_holes(sides=1000)
        bpy.ops.mesh.normals_make_consistent(inside=False)
        bpy.ops.object.mode_set(mode='OBJECT')
        b = boundary(o.data)
        method = 'weld+fill'
    if b > 0:
        # 补壳仍不封闭 -> 包围盒实体(F1 扩到全足印,其余用自身包围盒)
        (a, b_, z0), (c, d, z1) = world_bbox(o)
        if layer == 'F1':
            a, b_, c, d = gx0, gy0, gx1, gy1
            method = 'weld+fill+floor_full'
        else:
            method = 'weld+fill+bbox'
        me = o.data
        me.clear_geometry()
        o.location = (0, 0, 0)
        o.rotation_euler = (0, 0, 0)
        o.scale = (1, 1, 1)
        bm = bmesh.new()
        bmv = [bm.verts.new(v) for v in
               [(a, b_, z0), (c, b_, z0), (c, d, z0), (a, d, z0),
                (a, b_, z1), (c, b_, z1), (c, d, z1), (a, d, z1)]]
        for f in [(0,3,2,1),(4,5,6,7),(0,1,5,4),(2,3,7,6),(1,2,6,5),(3,0,4,7)]:
            bm.faces.new([bmv[i] for i in f])
        bm.to_mesh(me); bm.free()
        me.update()
        b = boundary(me)
    # 材质
    c_ = col[o.name]
    mat = bpy.data.materials.new('mat_' + o.name)
    mat.use_nodes = True
    bsdf = next(nn for nn in mat.node_tree.nodes if nn.type == 'BSDF_PRINCIPLED')
    bsdf.inputs['Base Color'].default_value = (c_[0], c_[1], c_[2], 1.0)
    o.data.materials.clear()
    o.data.materials.append(mat)
    # 导出
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    bpy.ops.export_scene.gltf(filepath=os.path.join(OUT_DIR, o.name + '.glb'),
                              use_selection=True, export_format='GLB', export_yup=True)
    report.append({"obj": o.name, "layer": layer, "method": method,
                   "boundary_edges": b, "watertight": b == 0})
    done += 1
    if done % 25 == 0:
        print('FINAL progress', done, flush=True)

json.dump(report, open(REPORT, 'w', encoding='utf-8'), indent=1)
ns = sum(1 for r in report if r['watertight'])
nmat = sum(1 for o in objs if o.data.materials)
print('FINAL done:', done, '| watertight:', ns, '/', len(report),
      '| with material:', nmat, flush=True)
bad = [r['obj'] for r in report if not r['watertight']]
if bad:
    print('FINAL still open:', bad, flush=True)
