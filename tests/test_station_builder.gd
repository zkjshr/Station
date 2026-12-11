extends SceneTree
## Usage: godot --headless --path . --script tests/test_station_builder.gd

var _failed: bool = false

func _check(cond: bool, msg: String) -> void:
	if not cond:
		_failed = true
		push_error("CHECK FAILED: " + msg)

func _initialize() -> void:
	await process_frame  # nodes fully inside tree before baking (navmesh timing fix)
	var builder := StationBuilder.new()
	builder.auto_build = false
	root.add_child(builder)
	var err := builder.build_from_file("res://stages/station/station_layout.json")
	_check(err == OK, "layout should parse")
	_check(builder.exits.size() == 4, "expect 4 exits")
	_check(builder.gates.size() == 6, "expect 6 gates")
	_check(builder.signs.size() == 4, "expect 4 signs")
	_check(builder.spawn_zones.size() == 2, "expect 2 spawn zones")
	_check(builder.navigation_mesh.get_polygon_count() > 0, "navmesh must have polygons after bake")
	var builder2 := StationBuilder.new()
	builder2.auto_build = false
	root.add_child(builder2)
	_check(builder2.build_from_file("res://does_not_exist.json") != OK, "missing file must return error")
	if _failed:
		quit(1)
	else:
		print("PASS test_station_builder")
		quit(0)
