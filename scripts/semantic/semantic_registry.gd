class_name SemanticRegistry extends Node
## In-memory semantic store (spec section 4.3): Dictionary keyed by semantic_id,
## no database. Loaded as the `Semantics` autoload at runtime; tests use
## SemanticRegistry.new() for isolation.

var _objects: Dictionary = {}  # semantic_id -> SemanticObject

func register(obj: SemanticObject) -> void:
	_objects[obj.semantic_id] = obj

## Convenience: build + register a record bound to a Godot node. Tags the node
## with a `semantic_id` meta so raycast hits can resolve back to the record.
func register_node(p_id: String, p_class: String, p_name: String, p_node: Node, p_properties: Dictionary = {}, p_relations: Dictionary = {}) -> SemanticObject:
	var obj := SemanticObject.new(p_id, p_class, p_name)
	obj.properties = p_properties
	obj.relations = p_relations
	if p_node != null:
		obj.node_path = p_node.get_path()
		p_node.set_meta("semantic_id", p_id)
	register(obj)
	return obj

func clear() -> void:
	_objects.clear()

func has(p_id: String) -> bool:
	return _objects.has(p_id)

func get_object(p_id: String) -> SemanticObject:
	return _objects.get(p_id)

func all() -> Array:
	return _objects.values()

## filter(class, space, prop): semantic retrieval (spec section 4.4).
## Pass "" / null to skip a criterion.
func filter(p_class: String = "", p_space: String = "", p_prop_key: String = "", p_prop_value: Variant = null) -> Array[SemanticObject]:
	var result: Array[SemanticObject] = []
	for obj in _objects.values():
		if p_class != "" and obj.klass != p_class:
			continue
		if p_space != "" and obj.relations.get("contained_in", "") != p_space:
			continue
		if p_prop_key != "":
			if not obj.properties.has(p_prop_key):
				continue
			if p_prop_value != null and obj.properties[p_prop_key] != p_prop_value:
				continue
		result.append(obj)
	return result

## locate(agent pos): which Space's XZ polygon contains the point ("" if none).
func locate(p_pos: Vector3) -> String:
	var p := Vector2(p_pos.x, p_pos.z)
	for obj in _objects.values():
		if obj.klass != "Space":
			continue
		var poly: PackedVector2Array = obj.properties.get("polygon", PackedVector2Array())
		if poly.size() >= 3 and _point_in_polygon(p, poly):
			return obj.semantic_id
	return ""

## state_of: static properties merged with dynamic state read from the bound
## node (nodes expose `get_semantic_state() -> Dictionary` when they have any).
func state_of(p_id: String) -> Dictionary:
	var obj: SemanticObject = _objects.get(p_id)
	if obj == null:
		return {}
	var state := obj.properties.duplicate()
	if obj.node_path != NodePath() and is_inside_tree():
		var node := get_node_or_null(obj.node_path)
		if node != null and node.has_method("get_semantic_state"):
			var dyn: Dictionary = node.get_semantic_state()
			for k in dyn:
				state[k] = dyn[k]
	return state

## query_by_node: walk up from a node (e.g. a raycast-hit collider) to the
## nearest ancestor tagged with a `semantic_id` meta, and return its record.
func query_by_node(p_node: Node) -> SemanticObject:
	var n: Node = p_node
	while n != null:
		if n.has_meta("semantic_id"):
			return _objects.get(n.get_meta("semantic_id"))
		n = n.get_parent()
	return null

## Load a semantics.json produced by the IFC pipeline ({"objects": [...]}).
func load_from_file(path: String) -> Error:
	var text := FileAccess.get_file_as_string(path)
	if text.is_empty():
		return ERR_FILE_CANT_OPEN
	var data: Variant = JSON.parse_string(text)
	if not data is Dictionary or not data.has("objects"):
		return ERR_PARSE_ERROR
	for o in data["objects"]:
		var obj := SemanticObject.new(o.get("semantic_id", ""), o.get("class", ""), o.get("name", ""))
		obj.ifc_guid = o.get("ifc_guid", "")
		obj.properties = o.get("properties", {})
		obj.relations = o.get("relations", {})
		register(obj)
	return OK

static func _point_in_polygon(p: Vector2, poly: PackedVector2Array) -> bool:
	var inside := false
	var n := poly.size()
	var j := n - 1
	for i in n:
		var vi := poly[i]
		var vj := poly[j]
		if (vi.y > p.y) != (vj.y > p.y) and p.x < (vj.x - vi.x) * (p.y - vi.y) / ((vj.y - vi.y) + 1e-12) + vi.x:
			inside = not inside
		j = i
	return inside
