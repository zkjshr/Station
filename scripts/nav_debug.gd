class_name NavDebug extends Node3D
## navmesh 可视化(2026-10-24):运行时按 N 切换。把 StationBuilder 的
## NavigationMesh 顶点/多边形拼成半透明橙色网格,抬高 0.06m 防 z-fight。
## 仅调试渲染,不进导航/物理。

@export var builder_path: NodePath = NodePath("../StationBuilder")

var _mi: MeshInstance3D

func _ready() -> void:
	var b := get_node_or_null(builder_path)
	if b == null or b.navigation_mesh == null:
		queue_free()
		return
	var nm: NavigationMesh = b.navigation_mesh
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var verts := nm.get_vertices()
	var orange := Color(1.0, 0.55, 0.1, 0.35)
	for i in nm.get_polygon_count():
		var poly := nm.get_polygon(i)
		for k in range(1, poly.size() - 1):
			for idx in [poly[0], poly[k], poly[k + 1]]:
				var v: Vector3 = verts[idx]
				st.set_color(orange)
				st.add_vertex(Vector3(v.x, v.y + 0.06, v.z))
	st.generate_normals()
	var mesh := st.commit()
	var mat := StandardMaterial3D.new()
	mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	mat.vertex_color_use_as_albedo = true
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	_mi = MeshInstance3D.new()
	_mi.name = "NavMeshVis"
	_mi.mesh = mesh
	_mi.material_override = mat
	_mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(_mi)
	_mi.visible = false

func _input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and event.keycode == KEY_N:
		_mi.visible = not _mi.visible
