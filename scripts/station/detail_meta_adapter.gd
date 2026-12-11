@tool
class_name DetailMetaAdapter extends Node3D
## mesh 直驱适配器(station_train 的 3dm 导入模型,2026-10-23)。
## 导入结构 /Station/model_3dm/Sample/<图层组>/物件_N 三层,而
## StationBuilder.build_from_scene 只认 detail root 直接子节点上的
## layer meta(hongqiao 直驱口径:F1=地板,出入口=出口带,其余=障碍)。
## 本节点在 _ready 把各图层组的网格拍平为自己的直接子节点并写 meta,
## 然后显式触发 builder.build_from_scene(适配"builder auto_build=false
## 等外部喂几何"的时序)。
@export var source_root: NodePath = NodePath("")
@export var builder_path: NodePath = NodePath("")
@export var exit_flow_scale: float = 1.0
@export var hot_exit_flow_scale: float = 0.5

# 图层语义配色(与 stages/rhino/mat_lay_*.tres 同源;2026-10-23 教训:
# 实例子节点的 material_override 不会序列化进 tscn,编辑器会话一丢就灰,
# 着色必须在加载时由脚本赋,任何机器全新加载都有色)
const LAYER_MATS := {
	"Check": "res://stages/rhino/mat_lay_check.tres",
	"Seat": "res://stages/rhino/mat_lay_seat.tres",
	"WALL": "res://stages/rhino/mat_lay_wall.tres",
	"FacilityRoom": "res://stages/rhino/mat_lay_facility.tres",
	"出入口": "res://stages/rhino/mat_lay_exit.tres",
	"F1": "res://stages/rhino/mat_lay_floor.tres",
}

func _ready() -> void:
	var src := get_node_or_null(source_root) as Node3D
	var b := get_node_or_null(builder_path)
	if src == null or b == null:
		push_warning("DetailMetaAdapter: source_root/builder_path 未配置")
		return
	if Engine.is_editor_hint():
		# 编辑器:只着色预览(不拍平不动结构——重父级会把实例树烧进 tscn)
		for group in src.get_children():
			if group is Node3D:
				for m in group.get_children():
					if m is MeshInstance3D:
						_apply_color(m, _norm_layer(str(group.name)))
		return
	var n := 0
	var footprints: Array = []
	var footprint_sources: Array[Dictionary] = []
	for group in src.get_children():
		if not (group is Node3D):
			continue
		var layer := _norm_layer(str(group.name))
		for m in group.get_children():
			if m is MeshInstance3D:
				if layer != "F1" and layer != "出入口" and m.mesh != null:
					var a: AABB = m.global_transform * m.mesh.get_aabb()
					var rect := Rect2(a.position.x, a.position.z, a.size.x, a.size.z)
					footprints.append(rect)
					footprint_sources.append({"mesh": m, "layer": layer, "rect": rect})
				m.reparent(self)
				m.set_meta("layer", layer)
				_apply_color(m, layer)
				n += 1
		if group.get_child_count() == 0:
			group.get_parent().remove_child(group)
			group.queue_free()
	print("DetailMetaAdapter: 拍平 %d 网格(障碍脚印 %d) -> %s"
			% [n, footprints.size(), str(source_root)])
	b.build_from_scene(self, get_node_or_null("../Signs"))
	for marker in b.exits.values():
		var width := float(marker.get_meta("exit_width", SimParams.EXIT_WIDTH_DEFAULT))
		marker.set_meta("exit_absorb_rate", width * SimParams.SPECIFIC_FLOW * exit_flow_scale)
	var ob_root := Node3D.new()
	ob_root.name = "RvoObstacles"
	b.add_child(ob_root)
	var outline_count := 0
	var spawn_shapes: Array[Dictionary] = []
	for source in footprint_sources:
		var m: MeshInstance3D = source["mesh"]
		var polygons := _mesh_floor_polygons(m)
		spawn_shapes.append({"rect": source["rect"], "polygons": polygons})
		for polygon in polygons:
			var vertices := PackedVector3Array()
			for point in polygon:
				vertices.append(Vector3(point.x, 0.0, point.y))
			if vertices.size() < 3:
				continue
			var ob := NavigationObstacle3D.new()
			ob.avoidance_enabled = OS.get_environment("STATION_STATIC_RVO") == "1"
			ob.vertices = vertices
			ob.set_meta("source_mesh", m.name)
			ob.set_meta("layer", source["layer"])
			ob_root.add_child(ob)
			outline_count += 1
	print("DetailMetaAdapter: RVO 精确轮廓 %d 组" % outline_count)
	b.set_meta("spawn_shapes", spawn_shapes)
	var domain := Rect2()
	var has_user_domain := false
	for zone in get_tree().get_nodes_in_group("spawn_zone"):
		if not (zone is Node3D):
			continue
		for child in zone.get_children():
			if child is MeshInstance3D and child.mesh != null:
				var a: AABB = child.global_transform * child.mesh.get_aabb()
				var rect := Rect2(a.position.x, a.position.z, a.size.x, a.size.z)
				domain = rect if not has_user_domain else domain.merge(rect)
				has_user_domain = true
	if has_user_domain:
		var zones: Array[Rect2] = [domain]
		var weights: Array[float] = [maxf(domain.get_area(), 1.0)]
		b.spawn_zones = zones
		b.spawn_zone_weights = weights
		b.set_meta("spawn_domain", domain)
		print("DetailMetaAdapter: 用户出生域 = ", domain)
	elif b.spawn_zones.size() < 2:
		var fs: Vector2 = b.floor_size
		if fs.x > 1.0 and fs.y > 1.0:
			var full := Rect2(-fs.x * 0.5, -fs.y * 0.5, fs.x, fs.y)
			var zones: Array[Rect2] = [full]
			var weights: Array[float] = [1.0]
			b.spawn_zones = zones
			b.spawn_zone_weights = weights
			b.set_meta("spawn_domain", full)
			print("DetailMetaAdapter: 出生域面填充 ", fs)
	b.set_meta("spawn_rects", footprints)
	var hot_nodes := get_tree().get_nodes_in_group("hot_zone")
	if not hot_nodes.is_empty() and hot_nodes[0] is Node3D:
		for child in hot_nodes[0].get_children():
			if child is MeshInstance3D and child.mesh != null:
				var a: AABB = child.global_transform * child.mesh.get_aabb()
				b.set_meta("hot_rect", Rect2(a.position.x, a.position.z, a.size.x, a.size.z))
				print("DetailMetaAdapter: 人流密集区 = ", b.get_meta("hot_rect"))
				break
	var nearest_exit: Marker3D = null
	if b.has_meta("hot_rect"):
		var hot_rect: Rect2 = b.get_meta("hot_rect")
		var nearest_distance := INF
		for marker in b.exits.values():
			var distance := Vector2(marker.global_position.x, marker.global_position.z).distance_squared_to(hot_rect.get_center())
			if distance < nearest_distance:
				nearest_distance = distance
				nearest_exit = marker
	if nearest_exit != null:
		var width := float(nearest_exit.get_meta("exit_width", SimParams.EXIT_WIDTH_DEFAULT))
		nearest_exit.set_meta("exit_absorb_rate", width * SimParams.SPECIFIC_FLOW * hot_exit_flow_scale)
		print("DetailMetaAdapter: 热点近邻出口 = %s, 吸收速率 = %.4f" % [
			nearest_exit.name, nearest_exit.get_meta("exit_absorb_rate")])
	# 本场景目视/实验口径:t=0 一次性饱和(burst 预铺),不逐秒 trickle。
	# burst 的 _prepopulate 只挂在 episode reset 上,自由跑(不 reset)由
	# 适配器补触发;RPC reset 路径行为不变(clear 后自行再铺)。
	b.spawn_mode = "burst"
	# JSON 参数化覆盖(2026-11-07):必须在 _prepopulate 之前执行,
	# 否则第一批人用 mesh 默认出生区而非 JSON 指定的区域。
	_apply_json_overrides(b)
	var cm: Node = get_node_or_null("../CrowdManager")
	if cm != null and b.spawn_zones.size() > 0:
		# 滞留自愈(2026-10-24 v2,空气墙迭代):pedestrian.gd 的滞留重指派
		# 开关读 env STATION_STUCK_REASSIGN(秒;默认 0=关)——是行人侧属性,
		# 必须在 burst 预铺(setup 读 env)之前设进程环境。长直椅排侧面的
		# RVO 对称互让死锁(实测卡点 x=±5.4-5.5, z≈-22~9,中列椅两立面)由
		# 6 s 重指(nav 目标重设)解。显式 STATION_STUCK_REASSIGN=0 可关。
		if OS.get_environment("STATION_STUCK_REASSIGN") == "":
			OS.set_environment("STATION_STUCK_REASSIGN", "6")
		# RC3 右舷侧偏:长直椅排立面窄道的 RVO 对称互让"蠕行"(实测 x=±5.4-5.5
		# 每 40s 挪 2-3m,静止检测打不中)——首选速度统一右偏 10°,对称性破缺,
		# 并排互让变成错位通过。env 开关(2026-09-14 RC3),采集可复现口径。
		if OS.get_environment("STATION_RVO_SIDE_BIAS") == "":
			OS.set_environment("STATION_RVO_SIDE_BIAS", "10")
			cm.call("_prepopulate", int(cm.get("seed")))

## JSON 参数化覆盖:在 build_from_scene(mesh 几何已建好)之后应用实验参数。
## 路径来源:--layout-path 命令行(与 station.tscn 的 JSON 模式同一入口)。
## 格式:
## {
##   "exit_overrides": {
##     "disable": ["exit_e0"],                          # 关闭指定出口
##     "modify": [{"id": "exit_w0", "width": 3.0}]       # 修改出口宽度
##   },
##   "sign_overrides": {
##     "reassign": [{"sign": "sign_exit_w0", "target": "exit_n0"}],  # 改牌指向
##     "add": [{"id": "s1", "x": 5, "z": 0, "target": "exit_w0"}]    # 加牌
##   },
##   "spawn_override": {
##     "zones": [{"rect": [-60, -20, 40, 30], "weight": 1.0}],
##     "hot_rect": [-20, -10, 30, 15]
##   }
## }
func _apply_json_overrides(b: StationBuilder) -> void:
	var path := _resolve_override_path()
	if path.is_empty():
		return
	var file := FileAccess.open(path, FileAccess.READ)
	if file == null:
		push_warning("DetailMetaAdapter: 无法读取 JSON 覆盖文件 %s" % path)
		return
	var json := JSON.new()
	if json.parse(file.get_as_text()) != OK:
		push_error("DetailMetaAdapter: JSON 解析失败 %s" % path)
		return
	var cfg: Dictionary = json.data
	var n_applied := 0

	# ---- 出口覆盖 ----
	if cfg.has("exit_overrides"):
		var eo: Dictionary = cfg["exit_overrides"]
		if eo.has("disable"):
			for eid in eo["disable"]:
				if b.exits.has(eid):
					var marker: Marker3D = b.exits[eid]
					# 从有效出口集合移除 → 行人出口选择算法不再选它
					b.exits.erase(eid)
					marker.set_meta("exit_absorb_rate", 0.0)
					marker.set_meta("exit_disabled", true)
					marker.visible = false
					marker.queue_free()
					# 把指向此出口的标识牌改指到最近的存活出口
					var signs_root := get_node_or_null("../Signs")
					if signs_root != null:
						var fallback: Marker3D = null
						var best_d := INF
						for eid2 in b.exits:
							var m2: Marker3D = b.exits[eid2]
							var d := m2.global_position.distance_squared_to(marker.global_position)
							if d < best_d:
								best_d = d
								fallback = m2
						if fallback != null:
							for sign in signs_root.get_children():
								if sign is Node3D and str(sign.get_meta("target_exit", "")) == eid:
									sign.set_meta("target_exit", fallback.name)
					n_applied += 1
					print("  [override] 出口 %s 已禁用(含标识牌重指)" % eid)
		if eo.has("modify"):
			for m in eo["modify"]:
				var eid: String = m.get("id", "")
				if b.exits.has(eid):
					var marker: Marker3D = b.exits[eid]
					if m.has("width"):
						var w: float = m["width"]
						marker.set_meta("exit_width", w)
						marker.set_meta("exit_absorb_rate",
								w * SimParams.SPECIFIC_FLOW * exit_flow_scale)
					n_applied += 1
					print("  [override] 出口 %s 已修改" % eid)

	# ---- 标识牌覆盖 ----
	if cfg.has("sign_overrides"):
		var so: Dictionary = cfg["sign_overrides"]
		var signs_root := get_node_or_null("../Signs")
		if so.has("reassign") and signs_root != null:
			for r in so["reassign"]:
				var sign_name: String = r.get("sign", "")
				var target: String = r.get("target", "")
				var sign := signs_root.get_node_or_null(sign_name)
				if sign != null and b.exits.has(target):
					sign.set_meta("target_exit", target)
					n_applied += 1
					print("  [override] 牌 %s → %s" % [sign_name, target])
		if so.has("add") and signs_root != null:
			for s in so["add"]:
				var sign := MeshInstance3D.new()
				sign.name = s.get("id", "sign_extra")
				sign.position = Vector3(s.get("x", 0), 1.5, s.get("z", 0))
				sign.set_meta("target_exit", s.get("target", ""))
				sign.set_meta("is_sign", true)
				signs_root.add_child(sign)
				n_applied += 1
				print("  [override] 新增牌 %s → %s" % [sign.name, s.get("target", "")])

	# ---- 出生区覆盖 ----
	if cfg.has("spawn_override"):
		var sp: Dictionary = cfg["spawn_override"]
		if sp.has("zones"):
			var zones: Array[Rect2] = []
			var weights: Array[float] = []
			for z in sp["zones"]:
				var r: Array = z.get("rect", [0, 0, 10, 10])
				zones.append(Rect2(r[0], r[1], r[2] - r[0], r[3] - r[1]))
				weights.append(z.get("weight", 1.0))
			if zones.size() > 0:
				b.spawn_zones = zones
				b.spawn_zone_weights = weights
				var domain := zones[0]
				for i in range(1, zones.size()):
					domain = domain.merge(zones[i])
				b.set_meta("spawn_domain", domain)
				n_applied += 1
				print("  [override] 出生区 %d 个" % zones.size())
		if sp.has("components"):
			var components: Array = sp["components"]
			if components.is_empty():
				push_error("DetailMetaAdapter: spawn components 不能为空")
			else:
				b.set_meta("spawn_components", components)
				n_applied += 1
				print("  [override] 出生分量 %d 个" % components.size())
		if sp.has("hot_rect"):
			var hr: Array = sp["hot_rect"]
			b.set_meta("hot_rect", Rect2(hr[0], hr[1], hr[2] - hr[0], hr[3] - hr[1]))
			n_applied += 1
			print("  [override] 热点区已设置")

	print("DetailMetaAdapter: JSON 覆盖 %d 项 (来源 %s)" % [n_applied, path])

const DEFAULT_LAYOUT_PATH := "res://runs/collection_sight/layouts_v11s/hot_block.json"

func _resolve_override_path() -> String:
	var args := OS.get_cmdline_user_args()
	for i in range(args.size() - 1):
		if args[i] == "--layout-path":
			return args[i + 1]
	# 独立工程默认启用单热点块布局(设 STATION_DEFAULT_LAYOUT=0 可回到无覆盖模式)
	if OS.get_environment("STATION_DEFAULT_LAYOUT") != "0" \
			and FileAccess.file_exists(DEFAULT_LAYOUT_PATH):
		return DEFAULT_LAYOUT_PATH
	return ""

func _mesh_floor_polygons(m: MeshInstance3D) -> Array[PackedVector2Array]:
	var outlines: Array[PackedVector2Array] = []
	for surface in m.mesh.get_surface_count():
		var arrays := m.mesh.surface_get_arrays(surface)
		var vertices: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
		var indices: PackedInt32Array = arrays[Mesh.ARRAY_INDEX] if arrays[Mesh.ARRAY_INDEX] != null else PackedInt32Array()
		var count := indices.size() if indices.size() > 0 else vertices.size()
		for i in range(0, count - 2, 3):
			var ia := indices[i] if indices.size() > 0 else i
			var ib := indices[i + 1] if indices.size() > 0 else i + 1
			var ic := indices[i + 2] if indices.size() > 0 else i + 2
			var a := m.global_transform * vertices[ia]
			var b := m.global_transform * vertices[ib]
			var c := m.global_transform * vertices[ic]
			if absf((b - a).cross(c - a).y) < 0.000001:
				continue
			var triangle := PackedVector2Array([
				Vector2(a.x, a.z), Vector2(b.x, b.z), Vector2(c.x, c.z)])
			if not Geometry2D.is_polygon_clockwise(triangle):
				triangle.reverse()
			var merged := false
			for j in range(outlines.size()):
				var union := Geometry2D.merge_polygons(outlines[j], triangle)
				if union.size() == 1:
					outlines[j] = union[0]
					merged = true
					break
			if not merged:
				outlines.append(triangle)
	var result: Array[PackedVector2Array] = []
	for polygon in outlines:
		if polygon.size() >= 3:
			if not Geometry2D.is_polygon_clockwise(polygon):
				polygon.reverse()
			result.append(polygon)
	return result

func _apply_color(m: MeshInstance3D, layer: String) -> void:
	var p: String = LAYER_MATS.get(layer, "")
	if p != "" and ResourceLoader.exists(p):
		m.material_override = load(p)

func _norm_layer(name: String) -> String:
	# 3dm 图层组名 -> build_from_scene 的语义 layer
	if name.find("FLOOR") >= 0:
		return "F1"
	if name.find("出口") >= 0:
		return "出入口"
	return name.replace(" - Copy", "")
