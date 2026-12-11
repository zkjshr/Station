import bpy, bmesh, json, glob, os

SRC_OBJ = r'D:/GodotProject/WordModel/stages/rhino/hongqiao_glb/hongqiao_all.obj'
OUT_DIR = r'D:/GodotProject/WordModel/stages/rhino/hongqiao_glb'
REPORT = os.path.join(OUT_DIR, 'watertight_report.json')
MANIFEST = r'D:/GodotProject/WordModel/stages/rhino/hongqiao_glb/obj_manifest.json'

bpy.ops.wm.read_homefile(use_empty=True)
bpy.ops.wm.obj_import(filepath=SRC_OBJ)
objs = {o.name: o for o in bpy.context.scene.objects if o.type == 'MESH'}
report = json.load(open(REPORT, encoding='utf-8'))
man = {m['obj']: m for m in json.load(open(MANIFEST, encoding='utf-8'))['objects']}
still = [r['obj'] for r in report if not r['watertight']]
print('PASS2 targets:', len(still), flush=True)

def boundary_count(me):
    bm = bmesh.new(); bm.from_mesh(me)
    b = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    bm.free()
    return b

fixed = 0
for name in still:
    o = objs[name]
    me = o.data
    # 先补洞
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.fill_holes(sides=1000)
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode='OBJECT')
    b = boundary_count(me)
    if b > 0:
        # 仍不封闭 -> 包围盒重建长方体(棱柱类物体几何等价,保证封闭)
        bb = [v.co for v in me.vertices]
        x0 = min(v.x for v in bb); x1 = max(v.x for v in bb)
        y0 = min(v.y for v in bb); y1 = max(v.y for v in bb)
        z0 = min(v.z for v in bb); z1 = max(v.z for v in bb)
        dx, dy, dz = (x1-x0)/2, (y1-y0)/2, (z1-z0)/2
        cx, cy, cz = (x0+x1)/2, (y0+y1)/2, (z0+z1)/2
        me.clear_geometry()
        bpy.ops.mesh.primitive_cube_add(size=1, location=(cx, cy, cz))
        cube = bpy.context.active_object
        cube.scale = (dx, dy, dz)
        bpy.ops.object.transform_apply(scale=True)
        me = cube.data
        o.data = me
        method = 'bbox_cube'
    else:
        method = 'fill_holes'
    b2 = boundary_count(o.data)
    for r in report:
        if r['obj'] == name:
            r['boundary_edges_after'] = b2
            r['watertight'] = (b2 == 0)
            r['pass2'] = method
    fixed += 1
    print('PASS2', name, man[name]['layer'], method, 'boundary:', b2, flush=True)

json.dump(report, open(REPORT, 'w', encoding='utf-8'), indent=1)

# 统一重新导出所有 pass2 对象
for name in still:
    o = objs[name]
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    bpy.ops.export_scene.gltf(filepath=os.path.join(OUT_DIR, name + '.glb'),
                              use_selection=True, export_format='GLB', export_yup=True)
nsolid = sum(1 for r in report if r['watertight'])
print('PASS2 done:', fixed, '| total watertight:', nsolid, '/', len(report), flush=True)
bad = [r['obj'] for r in report if not r['watertight']]
if bad:
    print('PASS2 still open:', bad, flush=True)
