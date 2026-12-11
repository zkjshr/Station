import bpy, bmesh, json, glob, os

SRC_OBJ = r'D:/GodotProject/WordModel/stages/rhino/hongqiao_glb/hongqiao_all.obj'
OUT_DIR = r'D:/GodotProject/WordModel/stages/rhino/hongqiao_glb'
REPORT = os.path.join(OUT_DIR, 'watertight_report.json')
MERGE_DIST = 0.001      # 1 mm 焊接阈值(源单位 mm 转 m)
SOLIDIFY = 0.05         # 补壳厚度 5 cm

bpy.ops.wm.read_homefile(use_empty=True)
bpy.ops.wm.obj_import(filepath=SRC_OBJ)
objs = [o for o in bpy.context.scene.objects if o.type == 'MESH']
print('SOLID imported objects:', len(objs), flush=True)

report = []
done = 0
for o in objs:
    me = o.data
    # 焊接前统计
    bm = bmesh.new(); bm.from_mesh(me)
    b0 = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    v0 = len(bm.verts)
    bm.free()
    # 1) 焊接重合顶点(面片汤 -> 连通网格)
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.remove_doubles(threshold=MERGE_DIST)
    # 2) 一致性法线(朝外)
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode='OBJECT')
    # 3) 封闭性检查 + 不封闭则补壳
    bm = bmesh.new(); bm.from_mesh(o.data)
    b1 = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    solid = (b1 == 0)
    bm.free()
    solidified = False
    if not solid:
        mod = o.modifiers.new('solid', 'SOLIDIFY')
        mod.thickness = SOLIDIFY
        bpy.ops.object.modifier_apply(modifier='solid')
        solidified = True
        bm = bmesh.new(); bm.from_mesh(o.data)
        b2 = sum(1 for e in bm.edges if len(e.link_faces) == 1)
        bm.free()
        solid = (b2 == 0)
        b1 = b2
    # 4) 导出单物体 glb
    out = os.path.join(OUT_DIR, o.name + '.glb')
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    bpy.ops.export_scene.gltf(filepath=out, use_selection=True,
                              export_format='GLB', export_yup=True)
    report.append({"obj": o.name, "verts_before": v0, "boundary_edges_before": b0,
                   "boundary_edges_after": b1, "solidified": solidified,
                   "watertight": solid})
    done += 1
    if done % 25 == 0:
        print('SOLID progress', done, flush=True)

json.dump(report, open(REPORT, 'w', encoding='utf-8'), indent=1)
nsolid = sum(1 for r in report if r['watertight'])
print('SOLID done:', done, '| watertight:', nsolid, '/', len(report), flush=True)
bad = [r['obj'] for r in report if not r['watertight']]
if bad:
    print('SOLID still open:', bad[:20], flush=True)
