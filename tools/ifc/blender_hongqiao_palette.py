import bpy, glob, json, os

SRC_DIR = r'D:/GodotProject/WordModel/stages/rhino/hongqiao_glb'
ATTRS = json.load(open(r'D:/GodotProject/WordModel/stages/rhino/hongqiao_attributes.json', encoding='utf-8'))['objects']
layer_of = {a['obj']: a['layer'] for a in ATTRS}

# 功能化配色(按语义类别,非图层原色)
PALETTE = {
    'F1': '#cfcac2',          # 地板:浅暖灰
    '候车': '#b8c4cc',        # 候车区:浅蓝灰
    '建筑构件': '#e8e6e1',     # 墙:米白
    '默认': '#d6d3cc',
    '候车座椅': '#3d6fae',     # 座椅:车站蓝
    '检票口': '#f2c744',       # 检票口:黄
    '检票闸机': '#e8963a',     # 闸机:橙
    '商铺': '#8e6bb3',         # 商铺:紫
    '卫生间': '#4a90c4',
    '无障碍卫生间': '#5aa3d4',
    '售票处': '#2e8b7a',       # 售票:青绿
    '自动售票': '#45a08f',
    '问询服务台': '#63a65f',
    '值班站长室': '#7fae8f',
    '志愿者服务': '#8fba9a',
    '功能性设施': '#9bbf8f',
    '饮水处': '#5bb8c4',
    '行李寄存': '#a3a857',
    '投币电话': '#c48b5a',
    'ATM机': '#b5744a',
    '楼梯': '#8a5a3a',
    '柱子': '#6e6e6e',
    '候车区显示屏': '#1f1f23', # 屏:深色面板
    '大屏': '#1f1f23',
    '出入口': '#d73027',
}

import time
files = [f for f in sorted(glob.glob(os.path.join(SRC_DIR, 'hq_*.glb')))
         if '.tmp' not in os.path.basename(f)]
done = 0

def with_retry(op, *a, **k):
    for attempt in range(5):
        try:
            return op(*a, **k)
        except (OSError, RuntimeError) as e:
            print('RETRY', attempt, repr(e), flush=True)
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError('persistent OSError: ' + repr(a))

for f in files:
    base = os.path.splitext(os.path.basename(f))[0]
    layer = layer_of[base]
    r, g, b_ = (int(PALETTE[layer][i:i+2], 16)/255.0 for i in (1, 3, 5))
    try:
        with_retry(bpy.ops.wm.read_homefile, use_empty=True)
        with_retry(bpy.ops.import_scene.gltf, filepath=f)
    except Exception as e:
        print('PALETTE import fail', base, repr(e), flush=True)
        continue
    meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    mat = bpy.data.materials.new('mat_' + base)
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    bsdf.inputs['Base Color'].default_value = (r, g, b_, 1.0)
    bsdf.inputs['Roughness'].default_value = 0.8
    for o in meshes:
        o.data.materials.clear()
        o.data.materials.append(mat)
    bpy.ops.object.select_all(action='DESELECT')
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    tmpf = f + '.tmp.glb'   # 导出器强制 .glb 后缀,临时名必须以 .glb 结尾
    with_retry(bpy.ops.export_scene.gltf, filepath=tmpf, use_selection=True,
               export_format='GLB', export_yup=True)
    with_retry(os.replace, tmpf, f)
    done += 1
    if done % 50 == 0:
        print('PALETTE progress', done, flush=True)
print('PALETTE done:', done, flush=True)
