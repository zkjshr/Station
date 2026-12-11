extends SceneTree
## 逐帧核对出口 FIFO、agent 排队标志和 MacroObserver 队列读数。

var _mgr: CrowdManager
var _observer: Node
var _builder: StationBuilder
var _sim_time := 0.0
var _next_check := 0.0
var _failed := false
var _initialized := false
var _seed := 7
var _last: Dictionary = {}
var _max: Dictionary = {}
const BUDGET := 80.0

func _initialize() -> void:
	Engine.time_scale = 4.0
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
	_mgr = scene.get_node("CrowdManager")
	_builder = scene.get_node("StationBuilder")
	for _f in 5:
		await physics_frame
	_observer = scene.get_node("EpisodeController")._observer
	_mgr.set_meta("auto_nearest_exit", true)
	var seed_arg := args.find("--seed")
	if seed_arg >= 0 and seed_arg + 1 < args.size():
		_seed = int(args[seed_arg + 1])
	_mgr.reset(_seed)
	print("QUEUE_INIT alive=%d mode=%s zones=%d max=%d total=%d" % [
		_mgr.alive_count, _builder.spawn_mode, _builder.spawn_zones.size(),
		_mgr.max_pedestrians, _mgr.spawn_total])
	for id in _builder.exits:
		_last[id] = 0
		_max[id] = 0
	_initialized = true

func _check_counts() -> void:
	if _observer == null:
		_observer = _mgr.get_node("../EpisodeController")._observer
		if _observer == null:
			return
	if _last.is_empty() and not _builder.exits.is_empty():
		for id in _builder.exits:
			_last[id] = 0
			_max[id] = 0
	var actual: Dictionary = {}
	var duplicates: Dictionary = {}
	for p in _mgr.get_children():
		if not (p is Pedestrian) or p.is_queued_for_deletion():
			continue
		if duplicates.has(p.ped_id):
			_fail("duplicate ped_id %d" % p.ped_id)
		duplicates[p.ped_id] = true
		if p.is_queued:
			actual[p.target_exit_id] = int(actual.get(p.target_exit_id, 0)) + 1
	for id in _builder.exits:
		var q: Array = _mgr.exit_queues.get(id, [])
		var expected := int(actual.get(id, 0))
		if q.size() != expected:
			_fail("%s FIFO=%d actual=%d" % [id, q.size(), expected])
		if _observer._queue_length(id) != q.size():
			_fail("%s observer=%d FIFO=%d" % [id, _observer._queue_length(id), q.size()])
		var seen: Dictionary = {}
		for p in q:
			if not is_instance_valid(p) or p.is_queued_for_deletion():
				_fail("%s contains an absorbed/freed agent" % id)
				continue
			if seen.has(p.get_instance_id()):
				_fail("%s contains duplicate agent %d" % [id, p.ped_id])
			seen[p.get_instance_id()] = true
			if not p.is_queued or p.target_exit_id != id:
				_fail("%s contains stale agent %d queued=%s target=%s" % [
					id, p.ped_id, p.is_queued, p.target_exit_id])
		_last[id] = q.size()
		_max[id] = maxi(int(_max[id]), q.size())

func _fail(msg: String) -> void:
	if not _failed:
		push_error("CHECK FAILED t=%.2f %s" % [_sim_time, msg])
	_failed = true

func _process(delta: float) -> bool:
	if not _initialized:
		return false
	_sim_time += delta
	if _sim_time >= _next_check:
		_next_check += 0.25
		_check_counts()
	if _sim_time >= BUDGET or _mgr.alive_count == 0:
		_check_counts()
		print("QUEUE seed=%d last=%s max=%s alive=%d evacuated=%d" % [
			_seed, _last, _max, _mgr.alive_count, _mgr.evacuated_count])
		quit(1 if _failed else 0)
		return true
	return false
