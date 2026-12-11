extends SceneTree
## 只读：从正在运行的引擎导出"当前场景几何"（给画图和 Python 布局文件用）。
## 等场景构建完成(4 s)后导出：地板尺寸、热点区、出生域、出口(位置/宽度/绿区/真门洞/采样范围/吸收速率)、
## 标识牌(位置/指向)、障碍脚印(按图层)。输出路径 = 环境变量 WM_GEOM_OUT。
## 用法: Godot --headless --fixed-fps 60 --path <REPO> stages/station/station_train.tscn --script <本文件> -- --rpc-port 11899 --layout-path <布局.json>
var _f := 0
func _process(_d: float) -> bool:
	_f += 1
	if _f < 240:
		return false
	var ctrl: Node = get_first_node_in_group("episode_controller")
	var sb: Node = ctrl.get("station_builder")
	var out: Dictionary = {}
	out["floor_size"] = [snappedf(sb.floor_size.x, 0.001), snappedf(sb.floor_size.y, 0.001)]
	var hr: Rect2 = sb.get_meta("hot_rect")
	out["hot_rect"] = [snappedf(hr.position.x, 0.001), snappedf(hr.position.y, 0.001), snappedf(hr.end.x, 0.001), snappedf(hr.end.y, 0.001)]
	var dm: Rect2 = sb.get_meta("spawn_domain")
	out["spawn_domain"] = [snappedf(dm.position.x, 0.001), snappedf(dm.position.y, 0.001), snappedf(dm.end.x, 0.001), snappedf(dm.end.y, 0.001)]
	var exits: Array = []
	for m in get_nodes_in_group("exit_zones"):
		var e: Dictionary = {"id": str(m.get_meta("exit_id")), "pos": [snappedf(m.global_position.x, 0.001), snappedf(m.global_position.z, 0.001)],
			"width": snappedf(float(m.get_meta("exit_width", 0.0)), 0.001), "axis": str(m.get_meta("exit_axis", "x")),
			"absorb_rate": snappedf(float(m.get_meta("exit_absorb_rate", -1.0)), 0.0001)}
		if m.has_meta("exit_zone_rect"):
			var z: Rect2 = m.get_meta("exit_zone_rect")
			e["zone_rect"] = [snappedf(z.position.x, 0.001), snappedf(z.position.y, 0.001), snappedf(z.end.x, 0.001), snappedf(z.end.y, 0.001)]
		if m.has_meta("exit_sample_rect"):
			var s: Rect2 = m.get_meta("exit_sample_rect")
			e["sample_rect"] = [snappedf(s.position.x, 0.001), snappedf(s.position.y, 0.001), snappedf(s.end.x, 0.001), snappedf(s.end.y, 0.001)]
		if m.has_meta("exit_door_span"):
			var ds: Array = m.get_meta("exit_door_span")
			e["door_span"] = [snappedf(float(ds[0]), 0.001), snappedf(float(ds[1]), 0.001)]
		exits.append(e)
	out["exits"] = exits
	var signs: Array = []
	for s in get_nodes_in_group("evac_signs"):
		signs.append({"id": str(s.name), "pos": [snappedf(s.global_position.x, 0.001), snappedf(s.global_position.z, 0.001)],
			"target_exit": str(s.get("target_exit")), "yaw_deg": snappedf(rad_to_deg(s.global_rotation.y), 0.01)})
	out["signs"] = signs
	var polys: Array = []
	var rvo: Node = sb.get_node_or_null("RvoObstacles")
	if rvo != null:
		for ob in rvo.get_children():
			if ob is NavigationObstacle3D:
				var wxz: Array = []
				for v in ob.vertices:
					var wv: Vector3 = ob.global_transform * v
					wxz.append([snappedf(wv.x, 0.001), snappedf(wv.z, 0.001)])
				polys.append({"layer": str(ob.get_meta("layer", "?")), "pts": wxz})
	out["obstacle_polys"] = polys
	# mesh 场景按材质颜色聚合脚印(2026-11-29):用户裁定吸收区直接读场景里的绿色区域
	# (model_3dm_colored.blend 的出入口 footprint,不手描)。同一颜色可以有多个子网格,
	# 输出 = 颜色 -> [实例数, 世界 XZ 包围盒并集];跳过人群(crowd_manager 子树)和骨架动画网格。
	var color_boxes: Dictionary = {}
	var _stack: Array = [root]
	while _stack.size() > 0:
		var nd: Node = _stack.pop_back()
		if nd.name == "Crowds" or str(nd.get_class()) == "CrowdManager":
			continue
		for c in nd.get_children():
			_stack.push_back(c)
		if nd is MeshInstance3D:
			var mi := nd as MeshInstance3D
			if mi.mesh == null or mi.mesh.get_surface_count() == 0:
				continue
			var aabb := mi.global_transform * mi.get_aabb()
			var col := Color(-1, -1, -1)
			for si in mi.mesh.get_surface_count():
				var mat := mi.get_active_material(si)
				if mat != null and mat is BaseMaterial3D:
					col = (mat as BaseMaterial3D).albedo_color
					break
			if col.r < 0:
				continue
			var key := "%d,%d,%d" % [roundi(col.r * 255), roundi(col.g * 255), roundi(col.b * 255)]
			if not color_boxes.has(key):
				color_boxes[key] = []
			var cb: Array = color_boxes[key]
			cb.append([snappedf(aabb.position.x, 0.001), snappedf(aabb.position.z, 0.001),
					snappedf(aabb.end.x, 0.001), snappedf(aabb.end.z, 0.001)])
	out["mesh_colors"] = color_boxes
	var f := FileAccess.open(OS.get_environment("WM_GEOM_OUT"), FileAccess.WRITE)
	f.store_string(JSON.stringify(out, " "))
	f.close()
	print("[geom] 导出完成: 出口 %d, 牌 %d, 障碍脚印 %d, 地板 %s, 热点区 %s" % [exits.size(), signs.size(), polys.size(), str(out["floor_size"]), str(out["hot_rect"])])
	quit(0)
	return false
