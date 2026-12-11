extends SceneTree
## Usage: godot --headless --path . --script tests/test_sign_visibility.gd
## View-cone visibility is pure geometry: distance / pedestrian view angle / sign facing
## (occlusion is covered indirectly by the smoke test).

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
	# 5m in front, pedestrian facing the sign -> visible
	_check(sign.is_in_view_cone(Vector3(0, 1.5, -5), Vector3(0, 0, 1)), "front should be visible")
	# 双面可读(2026-08-14):牌背面 5m、行人面向牌 -> 现在也应可见
	_check(sign.is_in_view_cone(Vector3(0, 1.5, 5), Vector3(0, 0, -1)), "back side readable (double-sided)")
	# 正侧对(行人位于牌面法线的垂直方向,即残余盲线)-> 不可读
	_check(not sign.is_in_view_cone(Vector3(5, 1.5, 0), Vector3(-1, 0, 0)), "edge-on (perpendicular) must not be readable")
	# pedestrian off to the side, beyond the 60-degree view half-angle
	_check(not sign.is_in_view_cone(Vector3(10, 1.5, -1), Vector3(0, 0, 1)), "outside view angle")
	# beyond the sign discovery distance (40m since spec 2026-08-13)
	_check(not sign.is_in_view_cone(Vector3(0, 1.5, -50), Vector3(0, 0, 1)), "beyond view distance")
	# pedestrian in front but facing away from the sign
	_check(not sign.is_in_view_cone(Vector3(0, 1.5, -5), Vector3(0, 0, -1)), "observer looking away")
	if _failed:
		quit(1)
	else:
		print("PASS test_sign_visibility")
		quit(0)
