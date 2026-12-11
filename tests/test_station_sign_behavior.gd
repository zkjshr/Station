extends SceneTree
## 当前 station_train 场景的完整找牌/读牌行为验证。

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
	var manager: CrowdManager = scene.get_node("CrowdManager")
	manager.set_meta("auto_nearest_exit", false)
	var spawn_position := manager._random_spawn_point()
	for old in manager.get_children():
		if old is Pedestrian:
			spawn_position = old.global_position
			old.queue_free()
	for old_sign in builder.signs.values():
		old_sign.global_position = Vector3(0, 0, 500)
	var sign_ids := builder.signs.keys()
	sign_ids.sort()
	var exit_ids := builder.exits.keys()
	exit_ids.sort()
	var first_exit: String = exit_ids[0]
	var second_exit: String = exit_ids[1]
	var sign: EvacSign = builder.signs[sign_ids[0]]
	var ped: Pedestrian = load("res://scenes/pedestrian.tscn").instantiate()
	manager.add_child(ped)
	var rng := RandomNumberGenerator.new()
	rng.seed = 7
	ped.setup(rng, "s")
	ped.global_position = spawn_position
	ped._nav.target_position = ped.global_position
	await physics_frame

	ped._decide()
	_check(ped._sign_state == Pedestrian.SignState.SEEK,
			"no visible sign must stay in SEEK")
	_check(ped.target_exit_id.is_empty(),
			"no visible sign must not assign an exit")
	_check(ped._nav.target_position.distance_to(ped.global_position) > 0.5,
			"no visible sign must pick a random exploration target")

	sign.target_exit = first_exit
	sign.global_position = spawn_position + Vector3(0, 0, 25)
	sign.look_at(ped.global_position)
	ped._model.look_at(sign.global_position)
	ped._decide()
	_check(ped._sign_state == Pedestrian.SignState.APPROACH,
			"visible sign outside the read zone must trigger APPROACH")
	_check(ped.target_exit_id.is_empty(),
			"seeing but not reading a sign must not assign its exit")
	_check(ped._approach_sign == sign,
			"agent must approach the visible sign")

	sign.global_position = spawn_position + Vector3(0, 0, 3)
	sign.look_at(ped.global_position)
	ped._sign_cooldown = 0.0
	ped._decide()
	_check(ped._sign_state == Pedestrian.SignState.GUIDED,
			"agent inside the read zone must become GUIDED")
	_check(ped.target_exit_id == first_exit,
			"agent must adopt the exit shown by the sign")
	_check(ped._nav.target_position.distance_to(ped.global_position) > 1.0,
			"agent must navigate toward the indicated exit")

	sign.target_exit = second_exit
	ped._sign_cooldown = 0.0
	ped._decide()
	_check(ped.target_exit_id == second_exit,
			"agent must follow an updated sign target")

	scene.queue_free()
	if _failed:
		quit(1)
	else:
		print("PASS test_station_sign_behavior SEEK -> APPROACH -> GUIDED -> updated target")
		quit(0)
