class_name JourneySemantics extends Node
## Registers the JourneyBuilder's objects + spaces + the passenger agent into the
## Semantics registry on (re)build. Runtime-only (not @tool). Mirrors
## StationSemantics (M2) for the M4a journey scene.

@export var journey_builder: JourneyBuilder

func _ready() -> void:
	if journey_builder == null:
		journey_builder = get_node_or_null("../JourneyBuilder")
	if journey_builder == null:
		push_warning("JourneySemantics: no JourneyBuilder found")
		return
	journey_builder.built.connect(_register)
	_register()

func _register() -> void:
	if journey_builder == null:
		return
	Semantics.clear()
	# Register spaces FIRST so locate() can resolve containment for objects below.
	for sp in journey_builder.spaces:
		var obj := SemanticObject.new(sp["id"], "Space", sp["name"])
		obj.properties["polygon"] = sp["polygon"]
		Semantics.register(obj)
	for id in journey_builder.objects:
		var node: Node3D = journey_builder.objects[id]
		var klass: String = journey_builder.object_classes[id]
		var props := {"position": node.position}
		for k in journey_builder.object_properties.get(id, {}):
			props[k] = journey_builder.object_properties[id][k]
		Semantics.register_node(id, klass, id, node, props, {"contained_in": Semantics.locate(node.global_position)})
	for a in get_tree().get_nodes_in_group("journey_agent"):
		Semantics.register_node("passenger", "Passenger", "旅客", a, {"position": a.position})
