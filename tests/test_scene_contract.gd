extends SceneTree
## 同一仿真逻辑契约的场景无关检查。--scene <res://...tscn>

var _failed := false

func _check(cond: bool, msg: String) -> void:
	if not cond:
		_failed = true
		push_error("CHECK FAILED: " + msg)

func _initialize() -> void:
	var semantics: Node = load("res://scripts/semantic/semantic_registry.gd").new()
	semantics.name = "Semantics"
	root.add_child(semantics)
	var scene_path := "res://stages/station/station_train.tscn"
	var args := OS.get_cmdline_user_args()
	var scene_arg := args.find("--scene")
	if scene_arg >= 0 and scene_arg + 1 < args.size():
		scene_path = args[scene_arg + 1]
	var scene: Node = load(scene_path).instantiate()
	root.add_child(scene)
	for _f in 5:
		await physics_frame
	var builder: StationBuilder = scene.get_node("StationBuilder")
	var episode: Node = scene.get_node("EpisodeController")
	_check(not builder.exits.is_empty(), "scene must provide exits")
	_check(not builder.signs.is_empty(), "scene must provide signs")
	_check(builder.spawn_zones.size() > 0, "spawn_zones must be nonempty")
	_check(builder.has_meta("spawn_domain"), "spawn_domain must exist")
	if not get_nodes_in_group("spawn_zone").is_empty() and builder.has_meta("spawn_domain"):
		var domain: Rect2 = builder.get_meta("spawn_domain")
		_check(builder.spawn_zones.size() == 1 and builder.spawn_zones[0].is_equal_approx(domain),
				"user SpawnZone must also replace spawn_zones")
		if builder.has_meta("spawn_components"):
			# 默认 hot_block.json 覆盖出生区权重为 1.0,分量权重在 spawn_components 中
			_check(builder.spawn_zone_weights == [1.0],
					"JSON override spawn_zone weight must be 1.0")
		else:
			_check(builder.spawn_zone_weights.size() == 1 \
					and is_equal_approx(builder.spawn_zone_weights[0], maxf(domain.get_area(), 1.0)),
					"SpawnZone weight must match its area")
	for marker in builder.exits.values():
		_check(marker.has_meta("exit_zone_rect"), "%s needs exit_zone_rect" % marker.name)
		_check(marker.has_meta("exit_sample_rect"), "%s needs exit_sample_rect" % marker.name)
	var described := int(episode.describe()["obs_size"])
	var actual := int(episode.observe()["obs"].size())
	_check(described == actual, "obs size mismatch described=%d actual=%d" % [described, actual])
	var sign_ids := builder.signs.keys()
	sign_ids.sort()
	var first: EvacSign = builder.signs[sign_ids[0]]
	var original := first.target_exit
	var other := ""
	for id in builder.exits:
		if id != original:
			other = id
			break
	first.target_exit = other
	episode.request_reset(7, 300)
	_check(first.target_exit == original,
			"reset must restore scene-default sign target")
	paused = false
	print("SCENE_CONTRACT exits=%d signs=%d obs=%d" % [builder.exits.size(), builder.signs.size(), actual])
	scene.queue_free()
	quit(1 if _failed else 0)
