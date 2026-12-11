extends SceneTree

var _out_path: String = ""
var _flip_t: float = 20.0
var _max_t: float = 120.0
var _next_t: float = 0.0
var _file: FileAccess
var _ctrl: Node = null
var _was_active: bool = false
var _action_events: Array = []
var _sample_times: Array = []


func _initialize() -> void:
	ProjectSettings.set_setting("navigation/avoidance/thread_model/avoidance_use_multiple_threads", false)
	_out_path = OS.get_environment("WM_INTERVENTION_OUT")
	var flip := OS.get_environment("WM_INTERVENTION_FLIP_T")
	var max_t := OS.get_environment("WM_INTERVENTION_MAX_T")
	if flip != "":
		_flip_t = float(flip)
	if max_t != "":
		_max_t = float(max_t)
	var events := OS.get_environment("WM_INTERVENTION_EVENTS")
	if events != "":
		_action_events = JSON.parse_string(events)
	var sample_times := OS.get_environment("WM_INTERVENTION_SAMPLE_TIMES")
	if sample_times != "":
		_sample_times = JSON.parse_string(sample_times)
	if _out_path == "" or not _out_path.is_absolute_path():
		push_error("WM_INTERVENTION_OUT must be an absolute path")
		quit(1)
		return
	DirAccess.make_dir_recursive_absolute(_out_path.get_base_dir())
	_file = FileAccess.open(_out_path, FileAccess.WRITE)
	if _file == null:
		push_error("cannot open intervention output: " + _out_path)
		quit(1)
		return
	physics_frame.connect(_tick)


func _finalize() -> void:
	if _file != null:
		_file.flush()
		_file.close()


func _interval(t: float) -> float:
	var times: Array = _sample_times if not _sample_times.is_empty() else [_flip_t]
	var result: float = 1.0
	for event_t in times:
		var elapsed := t - float(event_t)
		if elapsed < 0.0:
			result = minf(result, 0.5)
		elif elapsed < 10.0:
			result = minf(result, 0.2)
		elif elapsed < 30.0:
			result = minf(result, 0.5)
	return result


func _person(p: Pedestrian) -> Dictionary:
	var eye := p.global_position + Vector3(0, 1.5, 0)
	var readable: Array = []
	var nearest := -1.0
	for sign_node in get_nodes_in_group("evac_signs"):
		if bool(p.call("_sign_readable", sign_node, eye)):
			readable.append(str(sign_node.name))
			var distance := p.global_position.distance_to(sign_node.global_position)
			nearest = distance if nearest < 0.0 else minf(nearest, distance)
	var nav: NavigationAgent3D = p.get("_nav")
	var target := p.global_position
	var next_pos := p.global_position
	if nav != null:
		target = nav.target_position
		next_pos = target
		var path := nav.get_current_navigation_path()
		var index := nav.get_current_navigation_path_index()
		if index >= 0 and index < path.size():
			next_pos = path[index]
	var direction := next_pos - p.global_position
	direction.y = 0.0
	if direction.length() > 0.000001:
		direction = direction.normalized()
	var v: Vector3 = p.get("last_velocity")
	return {
		"id": int(p.get("ped_id")), "x": snappedf(p.global_position.x, 0.0001),
		"z": snappedf(p.global_position.z, 0.0001), "vx": snappedf(v.x, 0.0001),
		"vz": snappedf(v.z, 0.0001), "target_exit": str(p.get("target_exit_id")),
		"sign_state": int(p.get("_sign_state")), "guidance_count": int(p.get("sign_guidance_count")),
		"is_queued": bool(p.get("is_queued")), "nav_target_x": target.x, "nav_target_z": target.z,
		"path_dir_x": direction.x, "path_dir_z": direction.z,
		"readable_sign_ids": readable, "sign_distance": nearest, "sign_los": not readable.is_empty(),
		"cooldown_remaining": maxf(float(p.get("_sign_cooldown")), 0.0),
		"sign_compliant": bool(p.get("sign_compliant")), "target_is_fallback": bool(p.get("target_is_fallback")),
		"last_sign_read_sim_time": float(p.get("last_sign_read_sim_time")),
		"last_read_sign_id": str(p.get("last_read_sign_id")),
		"last_destination_change_sim_time": float(p.get("last_destination_change_sim_time")),
	}


func _tick() -> void:
	if _file == null:
		return
	if _ctrl == null:
		_ctrl = get_first_node_in_group("episode_controller")
		return
	var active: bool = bool(_ctrl.get("_episode_active"))
	if active and not _was_active:
		_next_t = 0.0
	_was_active = active
	if not active:
		return
	var t: float = float(_ctrl.get("_sim_time"))
	if t > _max_t + 0.000001 or t + 0.000001 < _next_t:
		return
	var cm: Node = _ctrl.get("crowd_manager")
	var persons: Array = []
	for p in cm.get_children():
		if p is Pedestrian and not p.is_queued_for_deletion():
			persons.append(_person(p))
	# 轻量牌面/出口快照(替代原世界模型 observe_cells 网格通道)
	var sorted_signs := get_nodes_in_group("evac_signs")
	sorted_signs.sort_custom(func(a, b): return str(a.name) < str(b.name))
	var sign_ids: Array = []
	var sign_targets: Array = []
	for s in sorted_signs:
		sign_ids.append(str(s.name))
	var exit_ids: Array = []
	for m in get_nodes_in_group("exit_zones"):
		exit_ids.append(str(m.get_meta("exit_id")))
	exit_ids.sort()
	for s in sorted_signs:
		sign_targets.append(exit_ids.find(str(s.target_exit)))
	var cm_evac: int = int(cm.get("evacuated_count"))
	var cm_alive: int = int(cm.get("alive_count"))
	var total := maxf(float(cm_evac + cm_alive), 1.0)
	var cells := {
		"sign_ids": sign_ids, "sign_targets": sign_targets, "exit_ids": exit_ids,
		"evacuated_ratio": float(cm_evac) / total,
	}
	_file.store_line(JSON.stringify({"t": snappedf(t, 0.0001), "cells": cells,
		"persons": persons, "action_events": _action_events}))
	_file.flush()
	_next_t += _interval(t)
