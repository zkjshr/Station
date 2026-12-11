import bpy, json, os

SRC_OBJ = r'D:/GodotProject/WordModel/stages/rhino/hongqiao_glb/hongqiao_all.obj'
OUT_DIR = r'D:/GodotProject/WordModel/stages/rhino/hongqiao_glb'
MANIFEST = r'D:/GodotProject/WordModel/stages/rhino/hongqiao_glb/obj_manifest.json'

bpy.ops.wm.read_homefile(use_empty=True)
bpy.ops.wm.obj_import(filepath=SRC_OBJ)
objs = [o for o in bpy.context.scene.objects if o.type == 'MESH']
print('BLENDER_OBJ imported meshes:', len(objs), flush=True)

man = {m['obj']: m for m in json.load(open(MANIFEST, encoding='utf-8'))['objects']}
done = 0
for o in objs:
    try:
        meta = man.get(o.name, {})
        col = meta.get('color', [0.6, 0.6, 0.6])
        mat = bpy.data.materials.new('mat_' + o.name)
        mat.use_nodes = True
        bsdf = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
        bsdf.inputs['Base Color'].default_value = (col[0], col[1], col[2], 1.0)
        o.data.materials.clear()
        o.data.materials.append(mat)
        bpy.ops.object.select_all(action='DESELECT')
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.mesh.normals_make_consistent(inside=False)
        bpy.ops.object.mode_set(mode='OBJECT')
        out = os.path.join(OUT_DIR, o.name + '.glb')
        bpy.ops.export_scene.gltf(filepath=out, use_selection=True,
                                  export_format='GLB', export_yup=True)
        done += 1
        if done % 25 == 0:
            print('BLENDER_OBJ progress', done, flush=True)
    except Exception as e:
        print('BLENDER_OBJ error', o.name, repr(e), flush=True)
print('BLENDER_OBJ done:', done, '/', len(objs), flush=True)
