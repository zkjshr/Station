extends SceneTree

func _initialize() -> void:
	var recorder = load("res://scripts/rl/intervention_event_recorder.gd").new()
	recorder.set("_sample_times", [20.0, 36.0, 50.0])
	var ok: bool = recorder._interval(35.8) == 0.5
	ok = recorder._interval(36.0) == 0.2 and ok
	ok = recorder._interval(49.8) == 0.5 and ok
	ok = recorder._interval(50.0) == 0.2 and ok
	ok = recorder._interval(70.0) == 0.5 and ok
	ok = recorder._interval(81.0) == 1.0 and ok
	recorder.free()
	print("INTERVENTION_SAMPLING_PASS" if ok else "INTERVENTION_SAMPLING_FAIL")
	quit(0 if ok else 1)
