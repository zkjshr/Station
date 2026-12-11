@tool
class_name StationBuilder extends NavigationRegion3D
## Builds station geometry from a JSON layout and bakes the navmesh at runtime.
## @tool: geometry is also generated in the editor viewport so the station is
## visible while editing. JSON is the single source of truth - dragging the
## generated nodes in the viewport is a preview only and does not persist.
## To rebuild after editing the layout JSON: toggle the `rebuild` checkbox
## in the inspector, or reload the scene.

signal built

const EvacSignScene := preload("res://scenes/evac_sign.tscn")

# 默认布局 = hotspot_wide(2026-08-15 用户指令"全部用 wide+burst"):东西 2x(160×60)
# + burst 一次性预填充出生。旧 station_layout.json 保留作旧数据溯源,测试仍显式引用。
@export var layout_path: String = "res://stages/station/station_layout_hotspot_wide.json"
## mesh 直驱模式(2026-10-14 用户裁决:不生成中间 JSON):设此路径则
## build_from_scene——碰撞=实例 mesh trimesh,语义=节点 metadata
## (layer / AI_Name / AI_Description),navmesh 解析碰撞形状。
@export var detail_root_path: NodePath = NodePath("")
@export var auto_build: bool = true
## Toggle in the inspector to rebuild from layout_path (editor or runtime).
@export var rebuild: bool = false : set = _set_rebuild

var exits: Dictionary = {}  # exit_id -> Marker3D (group "exit_zones")
var gates: Dictionary = {}  # gate_id -> Marker3D (group "ticket_gates")
var signs: Dictionary = {}  # sign_id -> EvacSign
var spawn_zones: Array[Rect2] = []
var spawn_zone_weights: Array[float] = []  # parallel to spawn_zones; default 1.0 each
var spawn_mode: String = "trickle"  # "trickle" (default) | "burst" (prepopulate at reset)
var spaces: Array = []  # [{id, name, polygon: PackedVector2Array}]
## 场地尺寸(米,XZ),地板以原点为中心 → 包围盒 = [-x/2,x/2]×[-z/2,z/2]。
## MacroObserver.observe_cells() 用它定网格范围(WM 设计 v2 §2.2)。
var floor_size: Vector2 = Vector2.ZERO

var hotspot_region: Rect2 = Rect2()
var hotspot_radius: float = 4.0
var background_zone: Rect2 = Rect2()
var hotspot_fraction: float = 0.65
var has_hotspot: bool = false  # 布局含 hotspot_region 时 true

var _floor_mat := _make_material(Color(0.62, 0.62, 0.65))
var _wall_mat := _make_material(Color(0.82, 0.80, 0.74))
var _barrier_mat := _make_material(Color(0.55, 0.30, 0.28))
## 已建好但尚未进树的牌:bake 之后才 add_child(见 _attach_signs)。
var _pending_signs: Array[Node3D] = []
## 出口可视化色块(2026-09-10 用户要求):bake 后挂载,避免 MeshInstance 参与
## navmesh 烘焙在门口挖洞(与牌同一机制)。
var _pending_exit_vis: Array[Node3D] = []
const EXIT_COLORS := [Color(0.9, 0.2, 0.2), Color(0.95, 0.55, 0.1), Color(0.9, 0.85, 0.2),
		Color(0.2, 0.75, 0.3), Color(0.2, 0.7, 0.8), Color(0.25, 0.4, 0.9),
		Color(0.6, 0.3, 0.85), Color(0.9, 0.4, 0.7), Color(0.5, 0.5, 0.5),
		Color(0.4, 0.65, 0.2), Color(0.85, 0.45, 0.2), Color(0.3, 0.6, 0.6),
		Color(0.7, 0.25, 0.45), Color(0.45, 0.6, 0.85), Color(0.75, 0.7, 0.3),
		Color(0.35, 0.75, 0.5)]

func _ready() -> void:
	if auto_build:
		var dr := get_node_or_null(detail_root_path)
		if dr != null:
			build_from_scene(dr)
		else:
			build_from_file(_resolve_layout_path())

func _resolve_layout_path() -> String:
	# M5b world-model data collection: `-- --layout-path <path>` overrides the
	# exported layout at launch (same launch-config passthrough pattern as
	# WorldRPCServer._resolve_port for --rpc-port; no sim-logic change).
	var args := OS.get_cmdline_user_args()
	for i in args.size():
		if args[i] == "--layout-path" and i + 1 < args.size():
			return args[i + 1]
	return layout_path

func _set_rebuild(v: bool) -> void:
	rebuild = v
	if v:
		build_from_file(layout_path)
		rebuild = false

func build_from_file(path: String) -> Error:
	var text := FileAccess.get_file_as_string(path)
	if text.is_empty():
		push_error("StationBuilder: cannot read layout file %s" % path)
		return ERR_FILE_CANT_OPEN
	var data: Variant = JSON.parse_string(text)
	if not data is Dictionary:
		push_error("StationBuilder: layout file is not a JSON object")
		return ERR_PARSE_ERROR
	build(data)
	return OK

func build(d: Dictionary) -> void:
	_clear()
	_setup_navmesh()
	var wall_h: float = d.get("wall_height", 4.0)
	var wall_t: float = d.get("wall_thickness", 0.4)
	_build_floor(d["floor"])
	for w in d.get("walls", []):
		_build_wall(w, wall_h, wall_t)
	if d.has("gate_line"):
		_build_gate_line(d["gate_line"])
	for e in d.get("exits", []):
		_build_exit(e)
	for s in d.get("signs", []):
		_build_sign(s)
	spawn_mode = d.get("spawn_mode", "trickle")
	for z in d.get("spawn_zones", []):
		var r: Array = z["rect"]
		spawn_zones.append(Rect2(r[0], r[1], r[2], r[3]))
		spawn_zone_weights.append(float(z.get("weight", 1.0)))
	if d.has("hotspot_region"):
		var hr: Array = d["hotspot_region"]
		hotspot_region = Rect2(hr[0], hr[1], hr[2], hr[3])
		hotspot_radius = float(d.get("hotspot_radius", 4.0))
		hotspot_fraction = float(d.get("hotspot_fraction", 0.65))
		var bz: Array = d.get("background_zone", [-35, -5, 70, 30])
		background_zone = Rect2(bz[0], bz[1], bz[2], bz[3])
		has_hotspot = true
	for z in d.get("spaces", []):
		spaces.append({"id": z["id"], "name": z.get("name", ""), "polygon": _to_polygon(z["polygon"])})
	# Navmesh bake is runtime-only: not needed in the editor (it isn't visible
	# there) and baking in @tool spams warnings.
	if not Engine.is_editor_hint():
		bake_navigation_mesh(false)
	_attach_signs()  # bake 之后才挂牌:牌不得参与烘焙,否则挖洞使牌位置不可达
	built.emit()

static func _make_material(color: Color) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = color
	return m

static func _to_polygon(arr: Array) -> PackedVector2Array:
	var p := PackedVector2Array()
	for pt in arr:
		p.append(Vector2(pt[0], pt[1]))
	return p

func _clear() -> void:
	for c in get_children():
		remove_child(c)
		c.free()
	for s in _pending_signs:
		s.free()  # 上次 build 中途失败留下的未进树牌,不会被上面的 get_children 覆盖
	_pending_signs.clear()
	exits.clear()
	gates.clear()
	_pending_exit_vis.clear()
	signs.clear()
	spawn_zones.clear()
	spawn_zone_weights.clear()
	spawn_mode = "trickle"
	hotspot_region = Rect2()
	hotspot_radius = 4.0
	background_zone = Rect2()
	hotspot_fraction = 0.65
	has_hotspot = false
	spaces.clear()

## mesh 直驱构建(2026-10-14 用户架构):mesh 是唯一真相——碰撞从
## mesh 现算(trimesh,座椅组团凳间走道天然保留),语义读节点
## metadata,navmesh 解析碰撞形状(引擎推荐,快于渲染网格回读)。
func build_from_scene(root: Node3D, scene_signs: Node3D = null) -> void:
	_clear()
	_setup_navmesh_scene()
	var floor_aabb := AABB()
	var zones: Array[AABB] = []
	var obstacles: Array[AABB] = []
	var sign_specs: Array = []
	for inst in root.get_children():
		if not (inst is Node3D):
			continue
		var lay := str(inst.get_meta("layer", ""))
		if lay == "":
			continue
		var aabb := _inst_world_aabb(inst)
		if lay == "F1":
			floor_aabb = aabb
			continue
		if lay == "出入口":
			zones.append(aabb)
			continue
		var ai_name := str(inst.get_meta("AI_Name", ""))
		var ai_desc := str(inst.get_meta("AI_Description", ""))
		if "通道" in ai_name or "走廊" in ai_name or "通道" in ai_desc or "走廊" in ai_desc:
			continue                                  # 可通行结构:无碰撞
		# 碰撞:mesh -> trimesh(精确凹形,凳间走道保留)
		var mi := _first_mesh_of(inst)
		if mi != null and mi.mesh != null:
			var body := StaticBody3D.new()
			body.name = "Col_" + inst.name
			body.transform = root.global_transform.affine_inverse() * mi.global_transform
			body.set_meta("source_aabb", aabb)
			var cs := CollisionShape3D.new()
			cs.shape = mi.mesh.create_trimesh_shape()
			body.add_child(cs)
			add_child(body)
			obstacles.append(aabb)
	# 地板碰撞(navmesh 地面来源)
	floor_size = Vector2(floor_aabb.size.x, floor_aabb.size.z)
	var fbody := StaticBody3D.new()
	fbody.name = "FloorCol"
	fbody.position = Vector3(floor_aabb.get_center().x, -0.1, floor_aabb.get_center().z)
	var fcs := CollisionShape3D.new()
	var fbox := BoxShape3D.new()
	fbox.size = Vector3(floor_aabb.size.x, 0.2, floor_aabb.size.z)
	fcs.shape = fbox
	fbody.add_child(fcs)
	add_child(fbody)
	# 出口:门线 = zone 外缘(场地边界侧);无场景牌时默认牌 = 门内 8 m
	var hw := floor_size.x * 0.5
	var hh := floor_size.y * 0.5
	var n := 0
	for z in zones:
		var side := 0
		var bestd := 1e9
		var pts := [Vector3(z.position.x, 0, z.position.z),
				Vector3(z.end.x, 0, z.end.z)]
		var cz := z.get_center()
		var ds := [absf(z.end.x - hw), absf(z.position.x + hw), absf(z.end.z - hh), absf(z.position.z + hh)]
		for i in range(4):
			if ds[i] < bestd:
				bestd = ds[i]
				side = i
		var eid := ""
		var pos := Vector3()
		var width := 0.0
		var axis := "x"
		if side == 0 or side == 1:
			axis = "z"
			pos.x = z.end.x if side == 0 else z.position.x
			pos.z = cz.z
			width = z.size.z
			eid = "exit_e%d" % n if side == 0 else "exit_w%d" % n
		else:
			pos.x = cz.x
			pos.z = z.end.z if side == 2 else z.position.z
			width = z.size.x
			eid = "exit_n%d" % n if side == 2 else "exit_s%d" % n
		# 2026-11-28 用户裁决(先选 A, 看到疏散变慢后改为"吸收速率恢复回去"):
		# mesh 场景里绿区(出入口 footprint = 入队/overlap 区)比墙上真门洞宽得多
		# (上/下 38.8 m、左/右 33.2 m,真门洞都只有 11.2 m)。目标点落在墙前窄道里
		# 的行人会贴着设备用房来回走、永远排不上队(pilot_hotblock_20261128 README
		# 第五节)。现在:出口宽度、吸收速率、绿区范围全部保持原口径(绿区全长),
		# 只把目标点采样范围收窄到真门洞。找不到真门洞时回退旧行为(全绿区采样)。
		var door := Vector2.ZERO
		if width > 0.5:
			door = _doorway_span(z, side, obstacles)
			if door.y - door.x <= 0.5:
				door = Vector2.ZERO
		var e := {"id": eid, "pos": [pos.x, pos.z], "width": width, "axis": axis,
				"zone": [z.position.x, z.position.z, z.end.x, z.end.z]}
		if door.y > door.x:
			e["door"] = [door.x, door.y]
		_build_exit(e)
		var dd := Vector2(pos.x, pos.z)
		var dl := dd.length()
		if dl < 0.01:
			dl = 0.01
		var dirv := -dd / dl
		sign_specs.append({"id": "sign_" + eid.replace("exit_", ""),
				"pos": [pos.x + dirv.x * 8, pos.y * 0 + pos.z + dirv.y * 8],
				"yaw_deg": rad_to_deg(atan2(dirv.x, dirv.y)),
				"target_exit": eid})
		n += 1
	# 出生带:障碍 AABB 4m 栅格分解
	_spawn_zones_from_boxes(obstacles, floor_aabb)
	if not Engine.is_editor_hint():
		bake_navigation_mesh(false)
	if scene_signs != null:
		_adopt_scene_signs(scene_signs)
	else:
		_attach_signs_tree(sign_specs)
	built.emit()

func _setup_navmesh_scene() -> void:
	_setup_navmesh()
	# mesh 直驱:解析碰撞形状(不用渲染网格回读);JSON 模式不动
	navigation_mesh.geometry_parsed_geometry_type = 1  # 1 = collision shapes(枚举名在 4.7 不可寻址)
	# 2026-11-07 路径贴边(用户要求"A*贴障碍边缘"): cell_size 默认 0.25m 太粗,
	# 路径离障碍半个格;0.15m + agent_radius 0.4m 使路径紧贴障碍外沿 0.4m 走。
	navigation_mesh.cell_size = 0.15

func _inst_world_aabb(inst: Node3D) -> AABB:
	var mi := _first_mesh_of(inst)
	if mi == null or mi.mesh == null:
		return AABB(inst.global_position, Vector3.ONE * 0.1)
	var a := mi.get_global_transform() * mi.mesh.get_aabb()
	return a

func _first_mesh_of(n: Node) -> MeshInstance3D:
	if n is MeshInstance3D:
		return n
	for c in n.get_children():
		var r := _first_mesh_of(c)
		if r != null:
			return r
	return null

func _spawn_zones_from_boxes(boxes: Array, floor_aabb: AABB) -> void:
	spawn_zones.clear()
	spawn_zone_weights.clear()
	var c4 := 4.0
	var gw := int(floor_aabb.size.x / c4) + 1
	var gh := int(floor_aabb.size.y / c4) + 1
	var ox := floor_aabb.position.x
	var oz := floor_aabb.position.z
	var occ := []
	for j in range(gh):
		var row: Array = []
		row.resize(gw)
		row.fill(false)
		occ.append(row)
	for j in range(gh):
		for i in range(gw):
			var px := ox + (i + 0.5) * c4
			var pz := oz + (j + 0.5) * c4
			for b in boxes:
				if px >= b.position.x - 0.5 and px <= b.end.x + 0.5 						and pz >= b.position.z - 0.5 and pz <= b.end.z + 0.5:
					occ[j][i] = true
					break
	var runs: Array = []
	for j in range(gh):
		var run_start := -1
		for i in range(gw + 1):
			var free_: bool = (i < gw) and (not occ[j][i])
			if free_ and run_start < 0:
				run_start = i
			elif not free_ and run_start >= 0:
				if i - run_start >= 2:
					runs.append([run_start, i - 1, j, j])
				run_start = -1
	var merged: Array = []
	for r in runs:
		var m := false
		for q in merged:
			if q[2] + 1 == r[2] and q[0] == r[0] and q[1] == r[1]:
				q[3] = r[2]
				m = true
				break
		if not m:
			merged.append(r)
	merged.sort_custom(func(a, b): return (a[1] - a[0]) * (a[3] - a[2]) > (b[1] - b[0]) * (b[3] - b[2]))
	for q in merged:
		var w: float = (q[1] - q[0] + 1) * c4 - 1
		var h: float = (q[3] - q[2] + 1) * c4 - 1
		if w < 7 or h < 3:
			continue
		spawn_zones.append(Rect2(ox + q[0] * c4 + 0.5, oz + q[2] * c4 + 0.5, w, h))
		spawn_zone_weights.append(roundf(w * h))
		if spawn_zones.size() >= 60:
			break

func _attach_signs_tree(specs: Array) -> void:
	# build_from_scene 的牌挂载(bake 之后,同 _attach_signs 机制)
	for s in specs:
		_build_sign(s)
	_attach_signs()

func _setup_navmesh() -> void:
	navigation_mesh = NavigationMesh.new()
	navigation_mesh.cell_height = SimParams.NAV_CELL_HEIGHT
	navigation_mesh.agent_radius = SimParams.NAV_AGENT_RADIUS
	navigation_mesh.agent_height = SimParams.NAV_AGENT_HEIGHT
	# Mesh-based parsing (not collider-based): bakes correctly without a physics flush.
	navigation_mesh.geometry_parsed_geometry_type = NavigationMesh.PARSED_GEOMETRY_MESH_INSTANCES
	navigation_mesh.geometry_source_geometry_mode = NavigationMesh.SOURCE_GEOMETRY_ROOT_NODE_CHILDREN

func _build_floor(f: Dictionary) -> void:
	var size: Array = f["size"]
	floor_size = Vector2(size[0], size[1])
	var mesh := BoxMesh.new()
	mesh.size = Vector3(size[0], 0.2, size[1])
	mesh.material = _floor_mat
	var mi := MeshInstance3D.new()
	mi.name = "Floor"
	mi.mesh = mesh
	mi.position = Vector3(0, -0.1, 0)
	add_child(mi)
	mi.add_child(_static_body_for(Vector3(size[0], 0.2, size[1])))

func _build_wall(w: Dictionary, h: float, t: float) -> void:
	var from := Vector2(w["from"][0], w["from"][1])
	var to := Vector2(w["to"][0], w["to"][1])
	# wide 布局柱阵:可选逐段厚度覆盖(缺省 = 全局 wall_thickness,旧布局无此键不变)
	# 3dm 转换布局:可选逐段颜色("#rrggbb",区分墙/座椅/检票/设备间;缺省 = 统一墙色,旧布局无此键不变)
	# 3dm 转换布局:可选逐段高度(米,源 3dm 对象真实高度;缺省 = 全局
	# wall_height——座椅 0.9m 不再长成 12m 柱子,2026-10-14 用户指正)
	var mat := _wall_mat
	if w.has("color"):
		mat = _make_material(Color(str(w["color"])))
	var hh := float(w.get("height", h))
	_add_box_segment("Wall", from, to, hh, float(w.get("thickness", t)), mat)

## A wall/barrier box whose local X spans from->to (rotation.y = atan2(-dz, dx)).
func _add_box_segment(prefix: String, from: Vector2, to: Vector2, h: float, t: float, mat: Material) -> void:
	var delta := to - from
	var mid := (from + to) * 0.5
	var mesh := BoxMesh.new()
	mesh.size = Vector3(delta.length(), h, t)
	mesh.material = mat
	var mi := MeshInstance3D.new()
	mi.name = "%s_%d" % [prefix, get_child_count()]
	mi.mesh = mesh
	# ε 抬高 0.2 m:盒底面与地面顶面共面(或间隙 < cell_height=0.1)时,navmesh
	# 栅格化会给每个盒足迹留下一个地面级假步行矩形(顶点实测 y=0.2,与盒顶
	# y=4.2 并存),它与周围地面不连通;出生/挤压落在足迹内的行人只得到
	# ≤2 m 残径,走完即 nav_finished 永久冻结(2026-09-14 诊断第 2 轮)。
	# 0.05 不够(被体素量化吸收),必须 > 一个 cell_height。
	mi.position = Vector3(mid.x, h * 0.5 + 0.2, mid.y)
	mi.rotation.y = atan2(-delta.y, delta.x)
	add_child(mi)
	mi.add_child(_static_body_for(mesh.size))

func _static_body_for(size: Vector3) -> StaticBody3D:
	var body := StaticBody3D.new()
	var shape := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = size
	shape.shape = box
	body.add_child(shape)
	return body

## Gate line: solid low barriers with walkable gaps at each gate x.
## Gate visuals deferred (ponytail): markers suffice until M4 interactions need them.
func _build_gate_line(gl: Dictionary) -> void:
	var z: float = gl["z"]
	var xs: Array = gl["gate_xs"].duplicate()
	xs.sort()
	var half_w: float = gl["gate_width"] * 0.5
	var h: float = gl.get("gate_height", 1.1)
	var cursor: float = gl["from_x"]
	var i := 0
	for gx in xs:
		if gx - half_w > cursor:
			_add_box_segment("Barrier", Vector2(cursor, z), Vector2(gx - half_w, z), h, 0.3, _barrier_mat)
		var marker := Marker3D.new()
		marker.name = "gate_%d" % i
		marker.position = Vector3(gx, 0, z)
		marker.add_to_group("ticket_gates")
		marker.set_meta("gate_id", marker.name)
		add_child(marker)
		gates[marker.name] = marker
		cursor = gx + half_w
		i += 1
	if cursor < gl["to_x"]:
		_add_box_segment("Barrier", Vector2(cursor, z), Vector2(gl["to_x"], z), h, 0.3, _barrier_mat)

## 场景 mesh 里的绿色 footprint（model_3dm_colored.blend 的出入口区域，2026-11-29 用户裁定
## 吸收区直接读它,不手描）。四角设备用房进深 11.30 m,与绿区进深一致（用户核对口径）。
## 读不到(旧场景/无 blend)时返回空表,调用方回退 12 m 带规则。
var _green_cache: Array = []
func _green_footprints() -> Array:
	if not _green_cache.is_empty():
		return _green_cache
	var target := Color(51 / 255.0, 191 / 255.0, 87 / 255.0)
	var tree := get_tree()
	if tree == null or tree.current_scene == null:
		return _green_cache
	var stack: Array = [tree.current_scene]
	while stack.size() > 0:
		var nd: Node = stack.pop_back()
		if nd.name == "Crowds":
			continue
		for c in nd.get_children():
			stack.push_back(c)
		if nd is MeshInstance3D:
			var mi := nd as MeshInstance3D
			if mi.mesh == null or mi.mesh.get_surface_count() == 0:
				continue
			var mat := mi.get_active_material(0)
			if mat == null or not (mat is BaseMaterial3D):
				continue
			var col := (mat as BaseMaterial3D).albedo_color
			if absf(col.r - target.r) > 0.04 or absf(col.g - target.g) > 0.04 or absf(col.b - target.b) > 0.04:
				continue
			var bb := mi.global_transform * mi.get_aabb()
			_green_cache.append(Rect2(bb.position.x, bb.position.z, bb.size.x, bb.size.z))
	return _green_cache

func _build_exit(e: Dictionary) -> void:
	var marker := Marker3D.new()
	marker.name = e["id"]
	marker.position = Vector3(e["pos"][0], 0, e["pos"][1])
	marker.add_to_group("exit_zones")
	marker.set_meta("exit_id", e["id"])
	marker.set_meta("exit_width", float(e.get("width", SimParams.EXIT_WIDTH_DEFAULT)))
	marker.set_meta("exit_axis", str(e.get("axis", "x")))
	if e.has("zone"):
		var zone_array: Array = e["zone"]
		var zone_rect := Rect2(float(zone_array[0]), float(zone_array[1]),
				float(zone_array[2]) - float(zone_array[0]), float(zone_array[3]) - float(zone_array[1]))
		var floor_rect := Rect2(-floor_size.x * 0.5 + 1.0, -floor_size.y * 0.5 + 1.0,
				floor_size.x - 2.0, floor_size.y - 2.0)
		# 2026-11-29 用户裁决:可吸收的排队区 = 绿区从大厅边界向站厅内延伸 12 m
		# (11-29 视频/截图上用户画的蓝框实测:下 n3 为 x±20、z 52.3–64.3,宽=绿区同宽),
		# 门外仍保留 2 m 缓冲(挤过门线的也算排队,2026-11-07 裁决不变)。
		# env STATION_QUEUE_STRIP=1 回退旧口径(门口补丁+触碰链)。
		# 2026-11-29 用户第二次裁定:吸收区 = 场景 mesh 里的绿色区域(出入口 footprint,
		# 进深=设备用房 11.30 m),不手描、不硬编码;按出口就近匹配;读不到回退 12 m 带。
		if OS.get_environment("STATION_QUEUE_STRIP") != "1":
			var best_gr := Rect2()
			var best_gd := 1e18
			for gr in _green_footprints():
				var dd: float = Vector2(gr.get_center().x, gr.get_center().y).distance_to(
						Vector2(marker.position.x, marker.position.z))
				if dd < best_gd:
					best_gd = dd; best_gr = gr
			if best_gd < 15.0:
				marker.set_meta("exit_queue_rect", best_gr)
				print("[queue-rect] %s 读到场景绿区 %s (匹配距离 %.1f m, 绿块共 %d)" % [e["id"], best_gr, best_gd, _green_cache.size()])
			else:
				# 回退 12 m 带(第一次裁定):绿区已占边界内 2 m,向内再 10 m + 门外 2 m
				var qr := zone_rect
				var outward_x := 1.0 if marker.position.x >= 0.0 else -1.0
				var outward_z := 1.0 if marker.position.z >= 0.0 else -1.0
				var qx0 := qr.position.x - (10.0 if outward_x > 0.0 else 0.0) - (2.0 if outward_x < 0.0 else 0.0)
				var qz0 := qr.position.y - (10.0 if outward_z > 0.0 else 0.0) - (2.0 if outward_z < 0.0 else 0.0)
				var qx1 := qr.end.x + (2.0 if outward_x > 0.0 else 0.0) + (10.0 if outward_x < 0.0 else 0.0)
				var qz1 := qr.end.y + (2.0 if outward_z > 0.0 else 0.0) + (10.0 if outward_z < 0.0 else 0.0)
				marker.set_meta("exit_queue_rect", Rect2(qx0, qz0, qx1 - qx0, qz1 - qz0))
		var sample_rect := _sample_rect_for_exit(marker, zone_rect, floor_rect)
		if sample_rect.has_area():
			# 2026-11-28 用户裁决:绿区(入队/overlap 区)与出口宽度都保持原口径;
			# 只把目标点采样范围收窄到真门洞对着的那一段绿区(治贴墙来回走)。
			marker.set_meta("exit_zone_rect", sample_rect)
			marker.set_meta("exit_sample_rect", sample_rect)
			if e.has("door"):
				var d0 := float(e["door"][0])
				var d1 := float(e["door"][1])
				var door_rect := _band_rect(marker, 0.5 * (d0 + d1), d1 - d0).intersection(sample_rect)
				if door_rect.has_area():
					marker.set_meta("exit_sample_rect", door_rect)
				marker.set_meta("exit_door_span", [d0, d1])
	add_child(marker)
	exits[e["id"]] = marker
	# 出口色块标注:bake 后挂载(不参与烘焙);地面色条宽=出口宽,上方 Label3D
	# 标注 id,俯视/追尾都可见。颜色写入 marker meta("exit_color"),HUD 的
	# 目的地连线取同一色(2026-09-14 用户要求:线色 = gate 标签色)。
	var w := float(e.get("width", SimParams.EXIT_WIDTH_DEFAULT))
	var idx := exits.size() % EXIT_COLORS.size()
	var col: Color = EXIT_COLORS[idx]
	marker.set_meta("exit_color", col)
	# 3dm 转换布局可选键:axis = 门线方向("x"=沿 x/"z"=沿 z,旧实现恒沿 x);
	# zone = [x0,y0,x1,y1] 出口区域脚印(overlap=排队等待吸收区),画半透明
	# 地面色块。两键缺省(旧布局)时与原行为逐位一致。
	var slab := MeshInstance3D.new()
	slab.name = "ExitVis_%s" % e["id"]
	var bm := BoxMesh.new()
	var line_along_z: bool = str(e.get("axis", "")) == "z"
	bm.size = Vector3(maxf(w, 1.0), 0.06, 2.0)
	bm.material = _make_material(Color(col.r, col.g, col.b, 0.9))
	slab.mesh = bm
	slab.position = Vector3(marker.position.x, 0.04, marker.position.z)
	if line_along_z:
		slab.rotation.y = PI / 2
	slab.add_child(_exit_label(e["id"], col))
	if e.has("zone"):
		var zr: Array = e["zone"]
		var patch := MeshInstance3D.new()
		patch.name = "ExitZone_%s" % e["id"]
		var pm := BoxMesh.new()
		pm.size = Vector3(maxf(float(zr[2]) - float(zr[0]), 0.1), 0.03,
				maxf(float(zr[3]) - float(zr[1]), 0.1))
		pm.material = _make_material(Color(col.r, col.g, col.b, 0.35))
		patch.mesh = pm
		patch.position = Vector3((float(zr[0]) + float(zr[2])) * 0.5, 0.02,
				(float(zr[1]) + float(zr[3])) * 0.5)
		_pending_exit_vis.append(patch)
	_pending_exit_vis.append(slab)

func _sample_rect_for_exit(marker: Marker3D, zone_rect: Rect2, floor_rect: Rect2) -> Rect2:
	var width := float(marker.get_meta("exit_width", SimParams.EXIT_WIDTH_DEFAULT))
	var door_rect := Rect2()
	if str(marker.get_meta("exit_axis", "x")) == "z":
		door_rect = Rect2(marker.position.x - SimParams.DOOR_REGION_RADIUS,
				marker.position.z - width * 0.5 - 0.5,
				SimParams.DOOR_REGION_RADIUS * 2.0, width + 1.0)
	else:
		door_rect = Rect2(marker.position.x - width * 0.5 - 0.5,
				marker.position.z - SimParams.DOOR_REGION_RADIUS,
				width + 1.0, SimParams.DOOR_REGION_RADIUS * 2.0)
	return zone_rect.intersection(floor_rect).intersection(door_rect)

## 门线上的带:沿门线方向取中心 centre_a、长 length,横向以门线为中心的
## ±DOOR_REGION_RADIUS。南/北侧出口门线沿 x,东/西侧出口门线沿 z。
func _band_rect(marker: Marker3D, centre_a: float, length: float) -> Rect2:
	if str(marker.get_meta("exit_axis", "x")) == "z":
		return Rect2(marker.position.x - SimParams.DOOR_REGION_RADIUS, centre_a - length * 0.5,
				SimParams.DOOR_REGION_RADIUS * 2.0, length)
	return Rect2(centre_a - length * 0.5, marker.position.z - SimParams.DOOR_REGION_RADIUS,
			length, SimParams.DOOR_REGION_RADIUS * 2.0)

## 真门洞(2026-11-28 用户裁决 A):沿绿区长边逐点向场地外侧探三条线
## (0.75 / 1.5 / 2.5 m),任一条线落进某个碰撞体的外接框就算"这段绿区外面是墙";
## 连续没墙的最长一段 = 真门洞,两端再二分细化到 1 cm 内。
## side 同 build_from_scene:0 = 东(x 大的一侧)、1 = 西、2 = +z、3 = -z。
## 返回沿门线方向的 [起点, 终点](东/西侧出口是 z 坐标,南/北侧出口是 x 坐标);
## 一段都找不到返回 Vector2.ZERO。
## 只用外接框、不做物理查询:构建时碰撞体刚建、物理空间还没同步。
func _doorway_span(zone: AABB, side: int, obstacles: Array[AABB]) -> Vector2:
	var along_x := side >= 2                 # 南/北侧出口: 门线沿 x
	var a0: float = zone.position.x if along_x else zone.position.z
	var a1: float = zone.end.x if along_x else zone.end.z
	var edge: float = [zone.end.x, zone.position.x, zone.end.z, zone.position.z][side]
	var outward: float = [1.0, -1.0, 1.0, -1.0][side]
	var step := 0.1
	var n := int(floor((a1 - a0) / step)) + 1
	var best_lo := -1
	var best_hi := -2
	var run_lo := -1
	for i in range(n + 1):
		var u: float = a0 + i * step
		var open: bool = i < n and not _outside_is_wall(u, along_x, edge, outward, obstacles)
		if open and run_lo < 0:
			run_lo = i
		if not open and run_lo >= 0:
			if i - 1 - run_lo > best_hi - best_lo:
				best_lo = run_lo
				best_hi = i - 1
			run_lo = -1
	if best_lo < 0:
		return Vector2.ZERO
	# 两端细化:左端在 [max(a0, u_lo - step), u_lo] 之间,右端在 [u_hi, min(a1, u_hi + step)] 之间
	var u_lo: float = a0 + best_lo * step
	var u_hi: float = a0 + best_hi * step
	var left := u_lo
	var probe: float = u_lo - step
	if probe >= a0 - 1e-6 and not _outside_is_wall(probe, along_x, edge, outward, obstacles):
		left = a0                      # 一直通到绿区边
	else:
		var lo_b: float = maxf(a0, probe)
		for k in range(8):
			var mid := 0.5 * (lo_b + left)
			if _outside_is_wall(mid, along_x, edge, outward, obstacles):
				lo_b = mid
			else:
				left = mid
	var right := u_hi
	probe = u_hi + step
	if probe <= a1 + 1e-6 and not _outside_is_wall(probe, along_x, edge, outward, obstacles):
		right = a1
	else:
		var hi_b: float = minf(a1, probe)
		for k in range(8):
			var mid := 0.5 * (right + hi_b)
			if _outside_is_wall(mid, along_x, edge, outward, obstacles):
				hi_b = mid
			else:
				right = mid
	return Vector2(left, right)


## 门线上 u 处,绿区外侧三条探线是否落进任一碰撞体外接框。
func _outside_is_wall(u: float, along_x: bool, edge: float, outward: float, obstacles: Array[AABB]) -> bool:
	for d in [0.75, 1.5, 2.5]:
		var q := Vector2(u, edge + outward * d) if along_x else Vector2(edge + outward * d, u)
		for a in obstacles:
			if q.x > a.position.x - 0.001 and q.x < a.end.x + 0.001 \
					and q.y > a.position.z - 0.001 and q.y < a.end.z + 0.001:
				return true
	return false

## 出口上方浮动 id 标签(俯视/追尾可见;颜色 = gate 标签色,HUD 连线取同色)。
func _exit_label(id: String, col: Color) -> Label3D:
	var lbl := Label3D.new()
	lbl.text = id
	lbl.font_size = 220
	lbl.pixel_size = 0.01
	lbl.modulate = col
	lbl.billboard = BaseMaterial3D.BILLBOARD_ENABLED
	lbl.no_depth_test = true
	lbl.position = Vector3(0, 1.2, 0)
	return lbl

func _adopt_scene_signs(scene_signs: Node3D) -> void:
	for panel in scene_signs.get_children():
		if not (panel is MeshInstance3D):
			continue
		var id := String(panel.name)
		var world: Transform3D = panel.global_transform
		var sign := EvacSignScene.instantiate()
		sign.name = id
		sign.sign_id = id
		sign.position = Vector3(world.origin.x, 0.0, world.origin.z)
		sign.rotation.y = panel.global_rotation.y
		var label := sign.get_node("Panel/Label3D")
		label.owner = null
		label.reparent(sign, false)
		sign.get_node("RodL").free()
		sign.get_node("RodR").free()
		sign.get_node("Panel").free()
		panel.get_parent().remove_child(panel)
		sign.add_child(panel)
		panel.name = "Panel"
		panel.transform = Transform3D(Basis.IDENTITY, Vector3(0.0, world.origin.y, 0.0))
		label.reparent(panel, false)
		var best_distance := INF
		for exit_id in exits:
			var exit_pos: Vector3 = exits[exit_id].global_position
			var distance := Vector2(sign.position.x - exit_pos.x, sign.position.z - exit_pos.z).length()
			if distance < best_distance:
				best_distance = distance
				sign.target_exit = exit_id
		_pending_signs.append(sign)
		signs[id] = sign
	_attach_signs()

func _build_sign(s: Dictionary) -> void:
	var sign := EvacSignScene.instantiate()
	sign.name = s["id"]
	sign.sign_id = s["id"]
	sign.target_exit = s["target_exit"]
	sign.position = Vector3(s["pos"][0], 0, s["pos"][1])
	sign.rotation.y = deg_to_rad(s.get("yaw_deg", 0.0))
	_pending_signs.append(sign)  # 进树延后到 bake 之后,见 _attach_signs
	signs[s["id"]] = sign

## 牌在 navmesh bake **之后**才进树(2026-08-15 修死锁,用户决策 A)。
## 原因:牌的 Pole/Panel 是纯 MeshInstance3D,而烘焙用 PARSED_GEOMETRY_MESH_INSTANCES
## + SOURCE_GEOMETRY_ROOT_NODE_CHILDREN——牌只要在 bake 时位于本节点子树内就被当作
## 障碍挖洞(实测洞半径 0.46~0.69m,含 NAV_AGENT_RADIUS 0.4 外扩),牌位置因此不可达。
## 后果链(实测 14/90 行人永久静止):APPROACH 把 nav target 设成牌位置(spec
## 2026-08-13 §72 明文要求)→ 走到洞边即 is_navigation_finished() → pedestrian
## _physics_process 提前 return,朝向冻结在洞边那一刻(实测 71°~133°,全部超出 60°
## 视锥)→ 读不到牌 → GUIDED 吸收态无逃逸 → 稳定不动点。
##
## 摘出烘焙不影响其他判定:牌本就没有碰撞体(不物理阻挡行人),S-tier 遮挡 raycast
## 打的是 physics layer 1 的墙体碰撞盒,牌从来不参与。最终场景树结构与改动前逐节点
## 一致(名字/父子/group 不变),测试按路径引用牌仍成立。
func _attach_signs() -> void:
	for sign in _pending_signs:
		add_child(sign)
	_pending_signs.clear()
	for vis in _pending_exit_vis:
		add_child(vis)
	_pending_exit_vis.clear()
