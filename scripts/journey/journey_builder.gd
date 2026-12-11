@tool
class_name JourneyBuilder extends NavigationRegion3D
## Builds the passenger-journey geometry from a JSON layout and bakes the navmesh
## at runtime. Mirrors StationBuilder (M1) but for the M4a travel scenario:
## generic "objects" (security checkpoint / seats / gates / boarding point).
## JSON is the single source of truth; viewport placement is a preview only.

signal built

@export var layout_path: String = "res://stages/journey/journey_layout.json"
@export var auto_build: bool = true
@export var rebuild: bool = false : set = _set_rebuild

var objects: Dictionary = {}  # id -> Node3D (Marker3D for checkpoints, MeshInstance3D for seats)
var object_classes: Dictionary = {}  # id -> class string
var object_properties: Dictionary = {}  # id -> properties from JSON (knowledge/cards/whitelist/operational)
var spaces: Array = []  # [{id, name, polygon: PackedVector2Array}]

const MARKER_CLASSES: Array = ["SecurityCheckpoint", "Gate", "BoardingPoint", "Staff"]  # Marker3D: no mesh, no collision, no navmesh hole

var _floor_mat := _make_material(Color(0.62, 0.62, 0.65))
var _wall_mat := _make_material(Color(0.82, 0.80, 0.74))
var _prop_mat := _make_material(Color(0.35, 0.45, 0.60))

func _ready() -> void:
	if auto_build:
		build_from_file(layout_path)

func _set_rebuild(v: bool) -> void:
	rebuild = v
	if v:
		build_from_file(layout_path)
		rebuild = false

func build_from_file(path: String) -> Error:
	var text := FileAccess.get_file_as_string(path)
	if text.is_empty():
		push_error("JourneyBuilder: cannot read layout file %s" % path)
		return ERR_FILE_CANT_OPEN
	var data: Variant = JSON.parse_string(text)
	if not data is Dictionary:
		push_error("JourneyBuilder: layout file is not a JSON object")
		return ERR_PARSE_ERROR
	build(data)
	return OK

func build(d: Dictionary) -> void:
	_clear()
	_setup_navmesh()
	var wall_h: float = d.get("wall_height", 4.0)
	var wall_t: float = d.get("wall_thickness", 0.4)
	_build_floor(d["floor"])
	for w in d.get("walls", []):
		_build_wall(w, wall_h, wall_t)
	for o in d.get("objects", []):
		_build_object(o)
	for z in d.get("spaces", []):
		spaces.append({"id": z["id"], "name": z.get("name", ""), "polygon": _to_polygon(z["polygon"])})
	if not Engine.is_editor_hint():
		bake_navigation_mesh(false)
	built.emit()

static func _make_material(color: Color) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = color
	return m

static func _to_polygon(arr: Array) -> PackedVector2Array:
	var p := PackedVector2Array()
	for pt in arr:
		p.append(Vector2(pt[0], pt[1]))
	return p

func _clear() -> void:
	for c in get_children():
		remove_child(c)
		c.free()
	objects.clear()
	object_classes.clear()
	object_properties.clear()
	spaces.clear()

func _setup_navmesh() -> void:
	navigation_mesh = NavigationMesh.new()
	navigation_mesh.cell_height = SimParams.NAV_CELL_HEIGHT
	navigation_mesh.agent_radius = SimParams.NAV_AGENT_RADIUS
	navigation_mesh.agent_height = SimParams.NAV_AGENT_HEIGHT
	navigation_mesh.geometry_parsed_geometry_type = NavigationMesh.PARSED_GEOMETRY_MESH_INSTANCES
	navigation_mesh.geometry_source_geometry_mode = NavigationMesh.SOURCE_GEOMETRY_ROOT_NODE_CHILDREN

func _build_floor(f: Dictionary) -> void:
	var size: Array = f["size"]
	var mesh := BoxMesh.new()
	mesh.size = Vector3(size[0], 0.2, size[1])
	mesh.material = _floor_mat
	var mi := MeshInstance3D.new()
	mi.name = "Floor"
	mi.mesh = mesh
	mi.position = Vector3(0, -0.1, 0)
	add_child(mi)
	mi.add_child(_static_body_for(mesh.size))

func _build_wall(w: Dictionary, h: float, t: float) -> void:
	var from := Vector2(w["from"][0], w["from"][1])
	var to := Vector2(w["to"][0], w["to"][1])
	var delta := to - from
	var mid := (from + to) * 0.5
	var mesh := BoxMesh.new()
	mesh.size = Vector3(delta.length(), h, t)
	mesh.material = _wall_mat
	var mi := MeshInstance3D.new()
	mi.name = "Wall_%d" % get_child_count()
	mi.mesh = mesh
	mi.position = Vector3(mid.x, h * 0.5, mid.y)
	mi.rotation.y = atan2(-delta.y, delta.x)
	add_child(mi)
	mi.add_child(_static_body_for(mesh.size))

func _build_object(o: Dictionary) -> void:
	var klass: String = o["class"]
	var pos := Vector3(o["pos"][0], 0, o["pos"][1])
	var node: Node3D
	if klass in MARKER_CLASSES:
		node = Marker3D.new()
	else:  # Seat and other solid props
		var mi := MeshInstance3D.new()
		var mesh := BoxMesh.new()
		mesh.size = Vector3(1.0, 0.6, 0.6)
		mesh.material = _prop_mat
		mi.mesh = mesh
		mi.add_child(_static_body_for(mesh.size))
		node = mi
	node.name = o["id"]
	node.position = pos
	add_child(node)
	objects[o["id"]] = node
	object_classes[o["id"]] = klass
	object_properties[o["id"]] = o.get("properties", {})

func _static_body_for(size: Vector3) -> StaticBody3D:
	var body := StaticBody3D.new()
	var shape := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = size
	shape.shape = box
	body.add_child(shape)
	return body
