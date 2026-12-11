extends SceneTree

func _initialize() -> void:
	var ok := true
	OS.set_environment("STATION_SIGN_READ_COOLDOWN", "")
	var p := Pedestrian.new()
	if not p.has_method("_resolve_read_cooldown"):
		ok = false
	else:
		ok = p._resolve_read_cooldown() == 6.0 and ok
		OS.set_environment("STATION_SIGN_READ_COOLDOWN", "0")
		ok = p._resolve_read_cooldown() == 0.0 and ok
	if ok:
		ok = p.last_sign_read_sim_time == -1.0 and ok
		ok = p.last_destination_change_sim_time == -1.0 and ok
		ok = p.last_read_sign_id == "" and ok
	p.free()
	OS.set_environment("STATION_SIGN_READ_COOLDOWN", "")
	print("TELEMETRY_PASS" if ok else "TELEMETRY_FAIL")
	quit(0 if ok else 1)
