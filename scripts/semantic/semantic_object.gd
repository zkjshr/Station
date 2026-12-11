class_name SemanticObject extends RefCounted
## Unified semantic record (spec section 4.1). Source-agnostic: produced by
## manual modeling (M1 station) or the IFC import pipeline with identical shape.
## `klass` maps to spec "class" (reserved keyword); `display_name` to spec "name".

var semantic_id: String = ""
var ifc_guid: String = ""      # "" when not IFC-sourced
var klass: String = ""
var display_name: String = ""
var properties: Dictionary = {}  # static props (Pset-flattened, position, polygon...)
var relations: Dictionary = {}   # e.g. {"contained_in": "space_hall"}
var node_path: NodePath = ""     # bound Godot node, if any

func _init(p_id: String = "", p_class: String = "", p_name: String = "") -> void:
	semantic_id = p_id
	klass = p_class
	display_name = p_name

func to_dict() -> Dictionary:
	return {
		"semantic_id": semantic_id,
		"ifc_guid": ifc_guid,
		"class": klass,
		"name": display_name,
		"properties": properties,
		"relations": relations,
	}
