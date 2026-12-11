extends SceneTree
## 自动最近出口模式下,禁止冻结传送的自然疏散验证。
## 用法: godot --headless --fixed-fps 60 --path . --script tests/test_natural_evac.gd -- --seeds 0,5,17,42,888

var _seeds: Array[int] = [0, 5, 17, 42, 888]
var _seed_index := 0
var _mgr: CrowdManager
var _positions: Dictionary = {}
var _sim_time := 0.0
var _next_trace := 10.0
var _teleports := 0
var _failed := false
var _initialized := false
var _budget := 320.0
var _scene_path := "res://stages/station/station_train.tscn"
var _count := 300

func _initialize() -> void:
	Engine.time_scale = 4.0
	var args := OS.get_cmdline_user_args()
	var i := args.find("--seeds")
	if i >= 0 and i + 1 < args.size():
		_seeds.clear()
		for value in args[i + 1].split(","):
			_seeds.append(int(value))
	i = args.find("--budget")
	if i >= 0 and i + 1 < args.size():
		_budget = float(args[i + 1])
	i = args.find("--scene")
	if i >= 0 and i + 1 < args.size():
		_scene_path = args[i + 1]
	i = args.find("--count")
	if i >= 0 and i + 1 < args.size():
		_count = int(args[i + 1])
	var scene: Node = load(_scene_path).instantiate()
	root.add_child(scene)
	_mgr = scene.get_node("CrowdManager")
	for _f in 5:
		await physics_frame
	_mgr.max_pedestrians = _count
	_mgr.spawn_total = _count
	_mgr.set_meta("auto_nearest_exit", true)
	_reset_current()
	_initialized = true

func _reset_current() -> void:
	_sim_time = 0.0
	_next_trace = 10.0
	_positions.clear()
	_mgr.reset(_seeds[_seed_index])
	print("NATURAL seed=%d start" % _seeds[_seed_index])

func _process(delta: float) -> bool:
	if not _initialized:
		return false
	_sim_time += delta
	if _mgr.alive_count <= 5 and _sim_time >= _next_trace:
		_next_trace += 10.0
		for p in _mgr.get_children():
			if p is Pedestrian and not p.is_queued_for_deletion():
				print("TRACE t=%.0f id=%d pos=%s detour=%s target=%s" % [
					_sim_time, p.ped_id, p.global_position, p._detour_active, p._detour_position])
	for p in _mgr.get_children():
		if not (p is Pedestrian) or p.is_queued_for_deletion():
			continue
		if _positions.has(p.ped_id):
			var previous: Vector3 = _positions[p.ped_id]
			var jump := Vector2(p.global_position.x - previous.x,
					p.global_position.z - previous.z).length()
			if jump > 5.0:
				_teleports += 1
				print("TELEPORT_SUSPECT seed=%d id=%d from=%s to=%s distance=%.2f" % [
					_seeds[_seed_index], p.ped_id, previous, p.global_position, jump])
		_positions[p.ped_id] = p.global_position
	if _mgr.alive_count == 0 or _sim_time >= _budget:
		var seed := _seeds[_seed_index]
		if _mgr.alive_count > 0:
			_failed = true
			print("RESIDUAL seed=%d alive=%d evacuated=%d" % [seed, _mgr.alive_count, _mgr.evacuated_count])
			for p in _mgr.get_children():
				if p is Pedestrian and not p.is_queued_for_deletion():
					_dump_ped(p)
		else:
			print("NATURAL seed=%d evacuated=%d time=%.1f" % [seed, _mgr.evacuated_count, _sim_time])
		_seed_index += 1
		if _seed_index < _seeds.size():
			_reset_current()
		else:
			if _teleports > 0:
				_failed = true
			print("RESULT natural_evac teleports=%d failed=%s" % [_teleports, _failed])
			quit(1 if _failed else 0)
		return false
	return false

func _dump_ped(p: Pedestrian) -> void:
	var path := p._nav.get_current_navigation_path()
	var index := p._nav.get_current_navigation_path_index()
	var next := p._nav.get_next_path_position()
	var map := p._nav.get_navigation_map()
	var closest := NavigationServer3D.map_get_closest_point(map, p.global_position)
	print("  id=%d pos=%s target=%s queued=%s nav_fin=%s vel=%.3f" % [
		p.ped_id, p.global_position, p.target_exit_id, p.is_queued,
		p._nav.is_navigation_finished(), p.last_velocity.length()])
	print("    nav_target=%s next=%s index=%d/%d closest_d=%.3f" % [
		p._nav.target_position, next, index, path.size(),
		p.global_position.distance_to(closest)])
	print("    path=%s" % [path])
	print("    detour=%s detour_pos=%s" % [p._detour_active, p._detour_position])
	var motion_end := p.global_position + p.last_velocity * p.get_physics_process_delta_time()
	var motion_query := PhysicsRayQueryParameters3D.create(
			p.global_position + Vector3.UP * 0.5, motion_end + Vector3.UP * 0.5)
	motion_query.collision_mask = 1
	print("    motion_ray=%s" % [_mgr.get_world_3d().direct_space_state.intersect_ray(motion_query)])
	var query := PhysicsRayQueryParameters3D.create(
			p.global_position + Vector3.UP * 0.5, next + Vector3.UP * 0.5)
	query.collision_mask = 1
	print("    next_ray=%s" % [_mgr.get_world_3d().direct_space_state.intersect_ray(query)])
