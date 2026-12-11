extends SceneTree

var _out_path: String = ""
var _every: float = 0.5
var _max_t: float = 0.0
var _next_t: float = 0.0
var _file: FileAccess
var _ctrl: Node = null
var _was_active: bool = false


func _initialize() -> void:
	_out_path = OS.get_environment("WM_RESPONSE_OUT")
	var every := OS.get_environment("WM_RESPONSE_EVERY")
	if every != "":
		_every = float(every)
	var max_t := OS.get_environment("WM_RESPONSE_MAX_T")
	if max_t != "":
		_max_t = float(max_t)
	if _out_path == "" or not _out_path.is_absolute_path():
		push_error("WM_RESPONSE_OUT must be an absolute path")
		quit(1)
		return
	DirAccess.make_dir_recursive_absolute(_out_path.get_base_dir())
	_file = FileAccess.open(_out_path, FileAccess.WRITE)
	if _file == null:
		push_error("cannot open response recorder output: " + _out_path)
		quit(1)
		return
	physics_frame.connect(_tick)


func _finalize() -> void:
	if _file != null:
		_file.flush()
		_file.close()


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
	if _max_t > 0.0 and t > _max_t + 0.000001:
		return
	if t + 0.000001 < _next_t:
		return
	var cm: Node = _ctrl.get("crowd_manager")
	var persons: Array = []
	for p in cm.get_children():
		if p is Pedestrian and not p.is_queued_for_deletion():
			var v: Vector3 = p.get("last_velocity")
			persons.append([
				int(p.get("ped_id")), snappedf(p.global_position.x, 0.0001),
				snappedf(p.global_position.z, 0.0001), snappedf(v.x, 0.0001),
				snappedf(v.z, 0.0001), str(p.get("target_exit_id")),
				int(p.get("_sign_state")), int(p.get("sign_guidance_count")),
			])
	var cells: Dictionary = _ctrl.call("observe_cells")
	_file.store_line(JSON.stringify({"t": snappedf(t, 0.0001), "cells": cells, "persons": persons}))
	_file.flush()
	_next_t += _every
