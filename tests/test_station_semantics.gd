# tests/test_station_semantics.gd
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
	await process_frame  # StationSemantics._ready registers on this frame

	# Runtime lookup: under `--script` the main script compiles before autoload
	# names are registered, so the bare `Semantics` identifier cannot resolve here.
	var sem: SemanticRegistry = root.get_node("Semantics")

	_check(sem.filter("Exit").size() == 4, "4 exits registered")
	_check(sem.filter("Gate").size() == 6, "6 gates registered from gate_line")
	_check(sem.filter("Sign").size() == 4, "4 signs registered")
	_check(sem.filter("Space").size() == 2, "2 spaces registered")
	_check(not sem.filter("Wall").is_empty(), "walls registered")

	# locate: hall (z>0) vs platform (z<-10)
	_check(sem.locate(Vector3(0, 0, 10)) == "space_hall", "locate hall")
	_check(sem.locate(Vector3(0, 0, -20)) == "space_platform", "locate platform")

	# state_of a sign returns its dynamic target_exit
	var sign: SemanticObject = sem.filter("Sign")[0]
	var st := sem.state_of(sign.semantic_id)
	_check(st.has("target_exit"), "sign state has target_exit")
	_check(st["target_exit"] != "", "sign target_exit non-empty")

	# query_by_node resolves a sign's child mesh back to the sign record
	var sign_node := scene.get_node_or_null("StationBuilder/%s" % sign.semantic_id)
	_check(sign_node != null, "sign node exists under StationBuilder")
	var found := sem.query_by_node(sign_node)
	_check(found != null and found.semantic_id == sign.semantic_id, "query_by_node resolves sign")

	if _failed:
		quit(1)
	else:
		print("PASS test_station_semantics")
		quit(0)
