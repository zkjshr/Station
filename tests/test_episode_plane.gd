extends SceneTree

var _failed := false
var _client := RpcTestClient.new()

func _check(cond: bool, msg: String) -> void:
	if not cond:
		_failed = true
		push_error("CHECK FAILED: %s" % msg)

func _approx(a: float, b: float, tol: float = 1e-4) -> bool:
	return absf(a - b) <= tol

func _initialize() -> void:
	await process_frame
	var scene: Node = load("res://stages/station/station.tscn").instantiate()
	root.add_child(scene)
	await process_frame

	_client.connect_to(SimParams.RPC_PORT)
	_check(await _client.poll_connected(self), "client connected")

	_client.send_request({"id": 1, "method": "describe", "params": {}})
	var r1: Dictionary = await _client.await_response(self)
	var desc: Dictionary = r1.get("result", {})
	var agents: Array = desc.get("agents", [])
	var n_signs := agents.size()
	_check(n_signs == 4, "4 agents in station_layout.json (got %d)" % n_signs)
	_check(desc.get("exit_ids", []).size() == 4, "4 exits")
	var obs_size: int = desc.get("obs_size", 0)
	# ns=2 ne=4 n_signs=4: dynamic = 2+4+16+4+4+2+4+8+2+2 = 48; static = 4*(2+4+2+4+1) = 52 → 100
	_check(obs_size == 100, "obs_size == 100 (got %d)" % obs_size)

	# Let the free-running crowd spawn before any reset so the reset obs would
	# be contaminated if queued-for-deletion pedestrians were still counted.
	for i in 60:
		await physics_frame
	_client.send_request({"id": 2, "method": "reset", "params": {"seed": 1, "max_pedestrians": 50}})
	var r2: Dictionary = await _client.await_response(self)
	var obs2: Array = r2.get("result", {}).get("obs", [])
	_check(obs2.size() == obs_size, "reset obs size")
	_check(paused == true, "tree paused after reset")
	# burst(2026-08-15 全面 wide):reset 即预填充 cohort,旧"reset 后空、密度近零"假设失效;
	# 改为验证两 space 密度和非零(确已填人,且为 seed 确定的新 cohort 而非旧 crowd 污染)。
	var dens_sum := 0.0
	for i in 2:
		if obs2.size() > i:
			dens_sum += obs2[i]
	_check(dens_sum > 0.0, "burst reset: cohort populated (density sum > 0, got %s)" % dens_sum)

	var actions := {}
	for i in range(agents.size()):
		actions[String(agents[i])] = i % 4
	_client.send_request({"id": 3, "method": "step", "params": {"actions": actions}})
	var r3: Dictionary = await _client.await_response(self)
	var res3: Dictionary = r3.get("result", {})
	_check((res3.get("obs", []) as Array).size() == obs_size, "step obs size")
	_check(res3.has("reward"), "step has reward")
	_check(res3.has("done"), "step has done")
	_check(paused == true, "tree re-paused after step")

	_client.send_request({"id": 4, "method": "observe", "params": {}})
	var r4: Dictionary = await _client.await_response(self)
	_check((r4.get("result", {}).get("obs", []) as Array).size() == obs_size, "observe obs size")

	# M5 numeric check of the load-imbalance term (_cv) on the live MacroObserver
	# instance. Called dynamically (no static compile dep: macro_observer.gd only
	# compiles once the scene loads, after the Semantics autoload is registered).
	var observer: Variant = scene.get_node("EpisodeController").get("_observer")
	_check(observer._cv([]) == 0.0, "_cv(empty) == 0")
	_check(observer._cv([0.0, 0.0, 0.0]) == 0.0, "_cv(all-zero) == 0 (mean guard)")
	_check(observer._cv([5.0, 5.0, 5.0]) == 0.0, "_cv(constant) == 0")
	_check(_approx(observer._cv([0.0, 0.0, 0.0, 4.0]), sqrt(3.0)), "_cv([0,0,0,4]) == sqrt(3)")
	_check(_approx(observer._cv([2.0, 4.0, 4.0, 2.0]), 1.0 / 3.0), "_cv([2,4,4,2]) == 1/3")
	_check(observer._cv([0.0, 0.0, 0.0, 8.0]) > observer._cv([2.0, 2.0, 2.0, 4.0]),
		"more skewed queues -> larger _cv")

	if _failed:
		quit(1)
	else:
		print("PASS test_episode_plane")
		quit(0)
