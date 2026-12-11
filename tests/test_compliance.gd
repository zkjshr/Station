extends SceneTree
## Usage: godot --headless --path . --script tests/test_compliance.gd
## Compliance is 1.0 (COMPLIANCE_PROB removed 2026-08-10): decide_exit is
## deterministic — adopt the first visible target that differs, else keep current.

var _failed: bool = false

func _check(cond: bool, msg: String) -> void:
	if not cond:
		_failed = true
		push_error("CHECK FAILED: " + msg)

func _initialize() -> void:
	var visible: Array = ["exit_west", "exit_east"]
	# No visible signs -> keep current target
	_check(Pedestrian.decide_exit("exit_south_a", []) == "exit_south_a", "no signs -> keep target")
	# Adopt the FIRST visible target that differs from the current one
	_check(Pedestrian.decide_exit("exit_south_a", visible) == "exit_west", "adopt first differing visible sign")
	_check(Pedestrian.decide_exit("exit_south_a", visible) == "exit_west", "decision is deterministic (repeat)")
	# A visible target equal to current is skipped; the next differing one wins
	_check(Pedestrian.decide_exit("exit_west", visible) == "exit_east", "skip visible == current, adopt next differing")
	# All visible targets equal to current -> keep current
	_check(Pedestrian.decide_exit("exit_west", ["exit_west"]) == "exit_west", "no differing visible -> keep target")
	if _failed:
		quit(1)
	else:
		print("PASS test_compliance")
		quit(0)
