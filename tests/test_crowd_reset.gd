# tests/test_crowd_reset.gd
extends SceneTree

var _failed := false

func _check(cond: bool, msg: String) -> void:
	if not cond:
		_failed = true
		push_error("CHECK FAILED: %s" % msg)

func _initialize() -> void:
	await process_frame
	var scene: Node = load("res://stages/station/station.tscn").instantiate()
	root.add_child(scene)
	await process_frame
	var cm: CrowdManager = scene.get_node("CrowdManager")

	# Let the default (continuous) crowd spawn a little.
	for i in 90:
		await physics_frame
	_check(cm.alive_count > 0, "crowd spawned before reset")

	# reset() zeroes the counters.
	cm.reset(999)
	_check(cm.alive_count == 0, "alive_count reset to 0")
	_check(cm.evacuated_count == 0, "evacuated_count reset to 0")

	# spawn_total caps the cohort: over ~10s at spawn_rate 10/s it would spawn
	# ~100 uncapped, but the cap holds total spawned (alive + evacuated) to <= 10.
	cm.spawn_total = 10
	for i in 600:
		await physics_frame
	_check(cm.alive_count + cm.evacuated_count <= 10, "cohort capped at spawn_total")

	if _failed:
		quit(1)
	else:
		print("PASS test_crowd_reset")
		quit(0)
