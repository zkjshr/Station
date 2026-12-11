extends SceneTree
## Usage: godot --headless --path . --script tests/test_station_scene_integration.gd

const EXPECTED_SIGNS := ["sign_1", "sign_12", "sign_13", "sign_16",
	"sign_17", "sign_18", "sign_19", "sign_3", "sign_4", "sign_5", "sign_9"]

var _failed: bool = false

func _check(cond: bool, msg: String) -> void:
	if not cond:
		_failed = true
		push_error("CHECK FAILED: " + msg)

func _initialize() -> void:
	var semantics: Node = load("res://scripts/semantic/semantic_registry.gd").new()
	semantics.name = "Semantics"
	root.add_child(semantics)
	var scene: Node = load("res://stages/station/station_train.tscn").instantiate()
	root.add_child(scene)
	for _f in 5:
		await physics_frame
	var builder: StationBuilder = scene.get_node("StationBuilder")
	var hot_domain: Rect2 = builder.get_meta("hot_rect")
	var nearest_name := ""
	var nearest_distance := INF
	for id in builder.exits:
		var marker: Marker3D = builder.exits[id]
		var distance := Vector2(marker.global_position.x, marker.global_position.z).distance_squared_to(hot_domain.get_center())
		if distance < nearest_distance:
			nearest_distance = distance
			nearest_name = id
	for marker in builder.exits.values():
		var width := float(marker.get_meta("exit_width", SimParams.EXIT_WIDTH_DEFAULT))
		var scale := 0.05 if marker.name == nearest_name else 0.1
		var expected_rate := width * SimParams.SPECIFIC_FLOW * scale
		var actual_rate := float(marker.get_meta("exit_absorb_rate", -1.0))
		_check(is_equal_approx(actual_rate, expected_rate),
				"%s must use the correct region-specific absorption rate" % marker.name)
	var group_signs := get_nodes_in_group("evac_signs")
	_check(builder.signs.size() == 11, "all 11 visible signs must be registered by StationBuilder")
	_check(group_signs.size() == 11, "all 11 visible signs must join evac_signs before built")
	var ids: Array = builder.signs.keys()
	ids.sort()
	_check(ids == EXPECTED_SIGNS, "functional sign ids must match the visible scene signs")
	for id in EXPECTED_SIGNS:
		if not builder.signs.has(id):
			continue
		var sign: EvacSign = builder.signs[id]
		_check(is_zero_approx(sign.position.y), "%s root must be on the floor" % id)
		_check(builder.exits.has(sign.target_exit), "%s must have a valid default exit" % id)
		var panel := sign.get_node_or_null("Panel") as MeshInstance3D
		_check(panel != null, "%s must retain its visible panel" % id)
		if panel != null:
			_check(panel.mesh is BoxMesh and panel.mesh.size.is_equal_approx(Vector3(2.2, 0.8, 0.08)),
					"%s must retain the current panel mesh" % id)
			_check(is_equal_approx(panel.global_position.y, 2.45), "%s panel height must be preserved" % id)
			_check(panel.get_node_or_null("Label3D") != null, "%s must have a dynamic exit label" % id)
	var episode: Node = scene.get_node("EpisodeController")
	_check(episode.describe()["agents"] == EXPECTED_SIGNS, "RL actions must address the 11 visible signs")
	if builder.signs.has("sign_1"):
		episode._apply_actions({"sign_1": 0})
		var expected_exit: String = episode._exit_ids()[0]
		_check(builder.signs["sign_1"].target_exit == expected_exit,
				"RL action must update the visible sign")
	var obstacle_root := builder.get_node_or_null("RvoObstacles")
	_check(obstacle_root != null, "static RVO obstacles must exist")
	if obstacle_root != null:
		var exact_count := 0
		for ob in obstacle_root.get_children():
			_check(not ob.avoidance_enabled,
					"static RVO must be opt-in so it cannot override exact navmesh corridors")
			if ob.has_meta("source_mesh") and ob.has_meta("layer"):
				exact_count += 1
		_check(exact_count == obstacle_root.get_child_count(),
				"every RVO outline must retain its exact source mesh and layer")
	_check(builder.has_meta("spawn_rects"), "spawn rejection rectangles must remain available")
	_check(not builder.has_meta("pushback_rects"), "runtime movement must not use AABB pushback rectangles")
	var pedestrian: Pedestrian = null
	for child in scene.get_node("CrowdManager").get_children():
		if child is Pedestrian:
			pedestrian = child
			break
	_check(pedestrian != null, "collision test needs a real pedestrian")
	if pedestrian != null:
		pedestrian.set_physics_process(false)
		pedestrian._bounds = Rect2()
		var tested := false
		for m in scene.get_node("DetailAdapter").get_children():
			if m.get_meta("layer", "") != "Seat":
				continue
			var a: AABB = m.global_transform * m.mesh.get_aabb()
			var start := Vector3(a.end.x + 1.0, 0.0, a.get_center().z)
			var point_query := PhysicsPointQueryParameters3D.new()
			point_query.position = start + Vector3.UP
			if not scene.get_world_3d().direct_space_state.intersect_point(point_query).is_empty():
				continue
			pedestrian.global_position = start
			for _f in 60:
				pedestrian._on_velocity_computed(Vector3(-120, 0, 0))
			_check(pedestrian.global_position.x >= a.end.x + 0.2,
					"pedestrian movement must be blocked by the real seat trimesh")
			tested = true
			break
		_check(tested, "collision test needs a seat with a clear approach point")
		var manager: CrowdManager = scene.get_node("CrowdManager")
		# 绿区进深 11.30 m:距门线 15 m(绿区外)不算入队;绿区内(1 m)算入队。
		for eid in ["exit_w2", "exit_e1"]:
			var marker: Marker3D = builder.exits[eid]
			var inner := Vector2(-marker.global_position.x, -marker.global_position.z).normalized()
			var offset := inner * 15.0
			pedestrian.global_position = marker.global_position + Vector3(offset.x, 0, offset.y)
			_check(not manager._in_door_region(pedestrian, marker),
					"%s must not absorb agents beyond the 11.3m green zone" % eid)
		var w2: Marker3D = builder.exits["exit_w2"]
		var w2_inner := Vector2(-w2.global_position.x, -w2.global_position.z).normalized()
		pedestrian.target_exit_id = "exit_w2"
		pedestrian.is_queued = false
		manager.exit_queues.clear()
		pedestrian.global_position = w2.global_position + Vector3(w2_inner.x, 0, w2_inner.y) * 15.0
		manager._scan_joins()
		_check(not pedestrian.is_queued, "w2 remote agent must not join the queue")
		var near_offset := w2_inner * 1.0
		pedestrian.global_position = w2.global_position + Vector3(near_offset.x, 0, near_offset.y)
		manager._scan_joins()
		_check(pedestrian.is_queued, "w2 agent inside the green zone must join the queue")
		var evacuated_before: int = manager.evacuated_per_exit.get("exit_w2", 0)
		manager._absorb(10.0)
		_check(manager.evacuated_per_exit.get("exit_w2", 0) == evacuated_before + 1,
				"w2 agent is absorbed only after reaching the door")
	_check(builder.get_node_or_null("Floor") == null,
			"mesh-driven scene must not generate a duplicate floor")
	var spawn_zone := scene.get_node_or_null("SpawnZone") as Node3D
	_check(spawn_zone != null and spawn_zone.is_in_group("spawn_zone"),
			"scene must expose an editable SpawnZone box")
	var hot_zone := scene.get_node_or_null("HotZone") as Node3D
	_check(hot_zone != null and hot_zone.is_in_group("hot_zone"),
			"scene must expose an editable HotZone box")
	if spawn_zone != null and hot_zone != null:
		var box := spawn_zone.get_node_or_null("Box") as MeshInstance3D
		var hot_box := hot_zone.get_node_or_null("Box") as MeshInstance3D
		_check(box != null and hot_box != null, "SpawnZone and HotZone must contain Box meshes")
		if box != null and hot_box != null:
			var a: AABB = box.global_transform * box.mesh.get_aabb()
			var hot_a: AABB = hot_box.global_transform * hot_box.mesh.get_aabb()
			var expected := Rect2(a.position.x, a.position.z, a.size.x, a.size.z)
			var expected_hot := Rect2(hot_a.position.x, hot_a.position.z, hot_a.size.x, hot_a.size.z)
			_check(builder.has_meta("spawn_domain"), "SpawnZone must define spawn_domain")
			_check(builder.has_meta("hot_rect"), "HotZone must define hot_rect")
			if builder.has_meta("spawn_domain") and builder.has_meta("hot_rect"):
				var domain: Rect2 = builder.get_meta("spawn_domain")
				var hot_rect: Rect2 = builder.get_meta("hot_rect")
				_check(domain.is_equal_approx(expected), "spawn_domain must match the user box")
				_check(hot_rect.is_equal_approx(expected_hot), "hot_rect must match the HotZone box")
				var manager: CrowdManager = scene.get_node("CrowdManager")
				manager.reset(7)
				# HotZone 几乎覆盖整个 SpawnZone,单热点口径应检查选中的 2×2 hot_block 占比
				var block_rect := Rect2()
				for comp in builder.get_meta("spawn_components"):
					if comp.get("kind") == "hot_block":
						block_rect = manager._hot_block_rect(comp)
						break
				var block_count := 0
				var spawn_count := 0
				for child in manager.get_children():
					if child is Pedestrian and not child.is_queued_for_deletion():
						spawn_count += 1
						_check(domain.has_point(Vector2(child.global_position.x, child.global_position.z)),
								"spawned pedestrian %d at %s must start inside the user box" % [child.ped_id, child.global_position])
						if block_rect.has_point(Vector2(child.global_position.x, child.global_position.z)):
							block_count += 1
				var block_fraction := float(block_count) / maxi(spawn_count, 1)
				_check(block_fraction >= 0.5 and block_fraction <= 0.75,
						"about 60 percent of agents must spawn in the 2x2 hot_block: %.3f" % block_fraction)
	scene.queue_free()
	if _failed:
		quit(1)
	else:
		print("PASS test_station_scene_integration")
		quit(0)
