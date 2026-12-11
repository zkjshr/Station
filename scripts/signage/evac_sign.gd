@tool
class_name EvacSign extends Node3D
## Variable evacuation sign. M1: static content (target_exit set at build time).
## M5+: MARL policy rewrites target_exit via the scene-manipulation plane.

@export var sign_id: String = ""
@export var target_exit: String = "" : set = _set_target_exit
@export var view_distance: float = SimParams.SIGN_VIEW_DISTANCE
## 可读/视认楔形的可视化距离(数值按规范资料口径固定;HUD 开关只控显示)。
@export var read_distance: float = SimParams.SIGN_READ_DISTANCE
@export var detect_distance: float = SimParams.SIGN_DETECT_DISTANCE
@export var view_half_angle_deg: float = SimParams.SIGN_VIEW_HALF_ANGLE_DEG

const PANEL_HEIGHT: float = 2.5

@onready var _label: Label3D = get_node_or_null("Panel/Label3D")

func _ready() -> void:
	add_to_group("evac_signs")
	if _label != null:
		_label.text = target_exit
	_build_range_wedges()

## 可读范围楔形可视化(2026-09-10):板轴两侧正前/正后双面扇形。
## 实心绿 = 可读区(可读距离, 100x字高);淡黄 = 视认区(250x字高)。
## 显示与否由 demo_hud 的"可见范围显示"开关控制(2026-09-14 用户裁决:
## 可见范围数值按规范口径固定,开关只管场景中的显示效果)。
## ImmediateMesh 生成,只在有头/编辑器显示(纯视觉,无碰撞,不参与烘焙)。
func _build_range_wedges() -> void:
	if DisplayServer.get_name() == "headless":
		return
	var mesh := ImmediateMesh.new()
	var mat := StandardMaterial3D.new()
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	mat.vertex_color_use_as_albedo = true   # 顶点色必须开,否则楔形不可见
	mat.cull_mode = BaseMaterial3D.CULL_DISABLED
	_wedge(mesh, read_distance, SimParams.SIGN_READ_HALF_ANGLE,
			Color(0.15, 0.8, 0.3, 0.20), mat)
	_wedge(mesh, detect_distance, SimParams.SIGN_READ_HALF_ANGLE,
			Color(0.9, 0.8, 0.2, 0.07), mat)
	var mi := MeshInstance3D.new()
	mi.name = "RangeWedge"
	mi.mesh = mesh
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(mi)
	_apply_wedge_visibility()

## 楔形显示开关(demo_hud 组播调用);对新增牌同样生效。
func _apply_wedge_visibility() -> void:
	var w := get_node_or_null("RangeWedge")
	if w != null:
		w.visible = wedges_visible

var wedges_visible: bool = true

func set_wedges_visible(v: bool) -> void:
	wedges_visible = v
	_apply_wedge_visibility()

func _wedge(mesh: ImmediateMesh, depth: float, half_deg: float, col: Color,
		mat: Material) -> void:
	var axis := -global_transform.basis.z
	axis.y = 0.0
	axis = axis.normalized()
	var side := axis.cross(Vector3.UP).normalized()
	var half := deg_to_rad(half_deg)
	var d := depth
	var pts := [
		[axis * d + side * d * tan(half), col],
		[axis * d - side * d * tan(half), col],
		[-axis * d + side * d * tan(half), col],
		[-axis * d - side * d * tan(half), col],
	]
	mesh.surface_begin(Mesh.PRIMITIVE_TRIANGLES, mat)
	for k in [0, 2]:  # 前楔 / 后楔
		var a: Vector3 = pts[k][0]
		var b: Vector3 = pts[(k + 1) % 4][0]
		var c: Vector3 = pts[(k + 2) % 4][0]
		for v in [a, b, c]:
			mesh.surface_set_color(pts[k][1])
			mesh.surface_add_vertex(Vector3(v.x, 0.08, v.z))
		for v in [a, c, Vector3.ZERO]:
			mesh.surface_set_color(pts[k][1])
			mesh.surface_add_vertex(Vector3(v.x, 0.08, v.z))
	mesh.surface_end()

func _set_target_exit(v: String) -> void:
	target_exit = v
	if is_node_ready() and _label != null:
		_label.text = v

func set_target_exit(exit_id: String) -> void:
	target_exit = exit_id

## Pure geometric view-cone test: distance + observer cone angle + double-sided
## panel facing (front/back readable; no occlusion, so it stays unit-testable
## without a physics world).
func is_in_view_cone(observer_pos: Vector3, observer_forward: Vector3) -> bool:
	var to_sign := _panel_world_pos() - observer_pos
	to_sign.y = 0.0
	var dist := to_sign.length()
	if dist > view_distance or dist < 0.01:
		return false
	var fwd := observer_forward
	fwd.y = 0.0
	fwd = fwd.normalized()
	if rad_to_deg(fwd.angle_to(to_sign.normalized())) > view_half_angle_deg:
		return false
	var sign_forward := -global_transform.basis.z
	sign_forward.y = 0.0
	sign_forward = sign_forward.normalized()
	# 双面可读(2026-08-14):正/背两面都能读;abs>0 仅排除与牌面垂直的正侧对方向
	return abs(sign_forward.dot(-to_sign.normalized())) > 0.0

## Full visibility: view cone + occlusion ray against walls (physics layer 1).
func is_visible_from(observer_pos: Vector3, observer_forward: Vector3) -> bool:
	if not is_in_view_cone(observer_pos, observer_forward):
		return false
	return has_clear_line_of_sight(observer_pos)

## Occlusion only (no cone, no distance): is the panel in direct line of sight?
## 供读牌用——朝向限制已于 2026-08-15 取消(用户决策),但遮挡保留:隔墙读不到牌。
func has_clear_line_of_sight(observer_pos: Vector3) -> bool:
	var query := PhysicsRayQueryParameters3D.create(observer_pos, _panel_world_pos())
	query.collision_mask = 0b1
	return get_world_3d().direct_space_state.intersect_ray(query).is_empty()

## Dynamic semantic state read by SemanticRegistry.state_of (spec section 4.4).
func get_semantic_state() -> Dictionary:
	return {"target_exit": target_exit}

func _panel_world_pos() -> Vector3:
	var panel := get_node_or_null("Panel") as Node3D
	if panel != null:
		return panel.global_position
	return global_position + Vector3(0, PANEL_HEIGHT, 0)
