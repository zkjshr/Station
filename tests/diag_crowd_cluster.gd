extends SceneTree
## Diag: hotspot_wide burst seed 0,650 人,跑 60s,统计聚集牌下行人的状态与
## nav target 类型(出口 vs 牌位置),区分卡死机制。
## 用法:godot --headless --path . --script tests/diag_crowd_cluster.gd -- --layout-path <abs hotspot_wide>

var _mgr: CrowdManager
var _scene: Node

func _exit_positions() -> Dictionary:
	var d := {}
	for m in get_nodes_in_group("exit_zones"):
		d[m.get_meta("exit_id")] = m.global_position
	return d

func _initialize() -> void:
	await process_frame
	_scene = load("res://stages/station/station.tscn").instantiate()
	root.add_child(_scene)
	await process_frame
	await physics_frame
	_mgr = _scene.get_node("CrowdManager")
	_mgr.max_pedestrians = 650
	_mgr.spawn_total = 650
	_mgr.reset(0)
	# 跑 60s sim,每 20s 打一次快照
	var signs := get_nodes_in_group("evac_signs")
	for tick in 3:
		for i in 1200:
			await physics_frame
		_snapshot(signs, (tick + 1) * 20)
	quit(0)

func _snapshot(signs: Array, t: int) -> void:
	var exits := _exit_positions()
	var state_name := {0: "SEEK", 1: "APPROACH", 2: "GUIDED"}
	var by_state := {"SEEK": 0, "APPROACH": 0, "GUIDED": 0}
	var running := {"SEEK": 0, "APPROACH": 0, "GUIDED": 0}
	var stopped := {"SEEK": 0, "APPROACH": 0, "GUIDED": 0}
	var nav_exit := 0
	var near_sign := 0
	var near_sign_stopped := 0
	var target_dist := {}
	for c in _mgr.get_children():
		if not (c is Pedestrian) or c.is_queued_for_deletion():
			continue
		var st: String = state_name[int(c._sign_state)]
		by_state[st] += 1
		target_dist[c.target_exit_id] = target_dist.get(c.target_exit_id, 0) + 1
		if c.is_running:
			running[st] += 1
		else:
			stopped[st] += 1
		var nav: Vector3 = c._nav.target_position
		var best_e := INF
		for eid in exits:
			best_e = minf(best_e, nav.distance_to(exits[eid]))
		if best_e < 2.0:
			nav_exit += 1
		var d_sign := INF
		for s in signs:
			d_sign = minf(d_sign, c.global_position.distance_to(s.global_position))
		if d_sign < 5.0:
			near_sign += 1
			if not c.is_running:
				near_sign_stopped += 1
	print("=== t=%ds ===" % t)
	print("  state:", by_state, " running:", running, " stopped:", stopped)
	print("  nav=exit:", nav_exit, " near_sign(<5m):", near_sign, " of which stopped:", near_sign_stopped)
	print("  target:", target_dist, " evacuated:", _mgr.evacuated_count, " alive:", _mgr.alive_count)
