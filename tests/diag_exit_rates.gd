extends SceneTree

func _initialize() -> void:
	var semantics: Node = load("res://scripts/semantic/semantic_registry.gd").new()
	semantics.name = "Semantics"
	root.add_child(semantics)
	var scene: Node = load("res://stages/station/station_train.tscn").instantiate()
	root.add_child(scene)
	for _f in 5:
		await physics_frame
	var builder: StationBuilder = scene.get_node("StationBuilder")
	var total := 0.0
	for id in builder.exits:
		var marker: Marker3D = builder.exits[id]
		var width := float(marker.get_meta("exit_width", SimParams.EXIT_WIDTH_DEFAULT))
		var custom := float(marker.get_meta("exit_absorb_rate", -1.0))
		var rate := custom if custom >= 0.0 else width * SimParams.SPECIFIC_FLOW
		total += rate
		print("EXIT_RATE id=%s width=%.6f custom=%.3f rate=%.6f axis=%s" % [
			id, width, custom, rate, marker.get_meta("exit_axis", "")])
	print("EXIT_RATE total=%.6f" % total)
	scene.queue_free()
	quit(0)
