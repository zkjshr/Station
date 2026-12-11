extends SceneTree

func _initialize() -> void:
	call_deferred("_run")

func _arg(name: String, fallback: String = "") -> String:
	var args := OS.get_cmdline_user_args()
	for i in range(args.size() - 1):
		if args[i] == name:
			return args[i + 1]
	return fallback

func _run() -> void:
	var expected := _arg("--expected", "uniform")
	var scene: Node = load("res://stages/station/station_train.tscn").instantiate()
	var manager: CrowdManager = scene.get_node("CrowdManager")
	manager.max_pedestrians = 500
	manager.spawn_total = 500
	root.add_child(scene)
	var nav_map: RID = root.get_world_3d().navigation_map
	for i in range(600):
		if NavigationServer3D.map_get_iteration_id(nav_map) >= 2:
			break
		await physics_frame
	var seed := int(_arg("--seed", "0"))
	manager.reset(seed)
	var first_center := Vector2(-10, -35)
	var second_center := Vector2(10, 30)
	var first_radius := 10.0
	var second_radius := 10.0
	if expected in ["single_peak", "dual_peak"]:
		var config: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(
			_arg("--layout-path")))
		var components: Array = config["spawn_override"]["components"]
		first_center = Vector2(components[0]["center"][0], components[0]["center"][1])
		first_radius = float(components[0]["radius"])
		if expected == "dual_peak":
			second_center = Vector2(components[1]["center"][0], components[1]["center"][1])
			second_radius = float(components[1]["radius"])
		else:
			second_center = Vector2(-first_center.x, first_center.y)
	var west := 0
	var east := 0
	var total := 0
	for child in manager.get_children():
		if not child is Pedestrian or child.is_queued_for_deletion():
			continue
		total += 1
		var point := Vector2(child.global_position.x, child.global_position.z)
		if point.distance_to(first_center) <= first_radius:
			west += 1
		if point.distance_to(second_center) <= second_radius:
			east += 1
	var west_share := float(west) / maxf(total, 1)
	var east_share := float(east) / maxf(total, 1)
	print("SPAWN_COMPONENTS expected=%s seed=%d total=%d first=%.4f second=%.4f" % [
		expected, seed, total, west_share, east_share])
	var ok := total == 500
	if expected == "single_peak":
		ok = ok and west_share >= 0.70 and west_share - east_share >= 0.45
	elif expected == "dual_peak":
		ok = ok and west_share >= 0.50 and east_share >= 0.25
	elif expected == "uniform":
		ok = ok and west_share < 0.15 and east_share < 0.15 and absf(west_share - east_share) < 0.10
	var report_path := _arg("--report")
	if not report_path.is_empty():
		var report := FileAccess.open(report_path, FileAccess.WRITE)
		if report == null:
			push_error("无法写入 spatial report")
			ok = false
		else:
			report.store_string(JSON.stringify({"scenario": expected, "seed": seed,
				"total": total, "first_share": west_share, "second_share": east_share,
				"gate_pass": ok}))
	if ok:
		print("SPAWN_COMPONENTS_PASS")
	else:
		push_error("SPAWN_COMPONENTS_FAIL")
	scene.queue_free()
	quit(0 if ok else 1)
