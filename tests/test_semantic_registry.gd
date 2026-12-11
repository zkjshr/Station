# tests/test_semantic_registry.gd
extends SceneTree

var _failed := false

func _check(cond: bool, msg: String) -> void:
	if not cond:
		_failed = true
		push_error("CHECK FAILED: %s" % msg)

func _initialize() -> void:
	await process_frame
	var r := SemanticRegistry.new()
	root.add_child(r)

	# register / get / has / all
	var obj := SemanticObject.new("exit_a", "Exit", "West Exit")
	obj.properties["position"] = Vector2(-39, 10)
	r.register(obj)
	_check(r.has("exit_a"), "registry has registered id")
	_check(r.get_object("exit_a") == obj, "get_object returns the same instance")
	_check(r.all().size() == 1, "all() returns one object")

	# register_node sets the semantic_id meta on the node
	var marker := Marker3D.new()
	marker.name = "gate_0"
	root.add_child(marker)
	var gobj := r.register_node("gate_0", "Gate", "Gate 0", marker, {"position": Vector2(3, -10)})
	_check(marker.has_meta("semantic_id"), "register_node sets semantic_id meta")
	_check(marker.get_meta("semantic_id") == "gate_0", "meta holds the id")
	_check(gobj.node_path == marker.get_path(), "register_node records node_path")

	# filter by class
	_check(r.filter("Exit").size() == 1, "filter by class Exit")
	_check(r.filter("Gate").size() == 1, "filter by class Gate")
	_check(r.filter("Nope").is_empty(), "filter unknown class empty")

	# filter by property
	_check(r.filter("", "", "position", Vector2(3, -10)).size() == 1, "filter by property value")

	# filter by space (contained_in relation)
	var in_space := SemanticObject.new("seat_1", "Seat", "Seat 1")
	in_space.relations["contained_in"] = "space_hall"
	r.register(in_space)
	_check(r.filter("", "space_hall").size() == 1, "filter by contained_in space")

	# locate: point-in-polygon over Space objects
	var space := SemanticObject.new("space_hall", "Space", "Hall")
	space.properties["polygon"] = PackedVector2Array([Vector2(-40, -10), Vector2(40, -10), Vector2(40, 30), Vector2(-40, 30)])
	r.register(space)
	_check(r.locate(Vector3(0, 0, 10)) == "space_hall", "locate inside hall")
	_check(r.locate(Vector3(0, 0, -20)) == "", "locate outside any space empty")

	# state_of returns static properties when node has no dynamic state
	var st := r.state_of("gate_0")
	_check(st.has("position"), "state_of returns static properties")

	# query_by_node walks up to the nearest ancestor with semantic_id meta
	var child := Node3D.new()
	marker.add_child(child)
	var found := r.query_by_node(child)
	_check(found != null and found.semantic_id == "gate_0", "query_by_node resolves ancestor")
	_check(r.query_by_node(Node3D.new()) == null, "query_by_node on untagged node is null")

	# clear empties the registry
	r.clear()
	_check(r.all().is_empty(), "clear empties registry")

	if _failed:
		quit(1)
	else:
		print("PASS test_semantic_registry")
		quit(0)
