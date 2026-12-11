class_name StationSemantics extends Node
## Re-registers a StationBuilder's generated nodes into the Semantics registry
## whenever the builder (re)builds. Runtime-only (not @tool): the editor keeps
## geometry-only preview; semantics are rebuilt on scene load / rebuild signal.

@export var station_builder: StationBuilder

func _ready() -> void:
	if station_builder == null:
		station_builder = get_node_or_null("../StationBuilder")
	if station_builder == null:
		push_warning("StationSemantics: no StationBuilder found")
		return
	station_builder.built.connect(_register)
	_register()  # builder already auto-built in its own _ready

func _register() -> void:
	if station_builder == null:
		return
	Semantics.clear()
	# Floor / walls / barriers are MeshInstance3D children of the builder.
	for c in station_builder.get_children():
		if c is MeshInstance3D:
			var klass := "Wall"
			if c.name.begins_with("Floor"):
				klass = "Floor"
			elif c.name.begins_with("Barrier"):
				klass = "Barrier"
			Semantics.register_node(c.name, klass, c.name, c, {"position": c.position})
	for id in station_builder.exits:
		var m: Marker3D = station_builder.exits[id]
		Semantics.register_node(id, "Exit", id, m, {"position": m.position})
	for id in station_builder.gates:
		var m: Marker3D = station_builder.gates[id]
		Semantics.register_node(id, "Gate", id, m, {"position": m.position})
	for id in station_builder.signs:
		Semantics.register_node(id, "Sign", id, station_builder.signs[id], {})
	for sp in station_builder.spaces:
		var obj := SemanticObject.new(sp["id"], "Space", sp["name"])
		obj.properties["polygon"] = sp["polygon"]
		Semantics.register(obj)
