extends SceneTree
## Usage: godot --headless --path . --script tests/test_sign_visibility.gd
## Sign discovery uses a circular distance range and never depends on facing.
## Occlusion is covered indirectly by the smoke test.

var _failed: bool = false

func _check(cond: bool, msg: String) -> void:
	if not cond:
		_failed = true
		push_error("CHECK FAILED: " + msg)

func _initialize() -> void:
	await process_frame  # nodes fully inside tree before running checks
	var sign := EvacSign.new()
	root.add_child(sign)
	sign.global_position = Vector3.ZERO  # sign face normal along ±Z (default -Z)
	_check(sign.is_in_discovery_range(Vector3(0, 1.5, -5)), "front should be visible")
	_check(sign.is_in_discovery_range(Vector3(0, 1.5, 5)), "back side should be visible")
	_check(sign.is_in_discovery_range(Vector3(5, 1.5, 0)), "edge-on position should be visible")
	_check(sign.is_in_discovery_range(Vector3(10, 1.5, -1)), "side position should be visible")
	_check(not sign.is_in_discovery_range(Vector3(0, 1.5, -50)), "beyond discovery distance")
	if _failed:
		quit(1)
	else:
		print("PASS test_sign_visibility")
		quit(0)
