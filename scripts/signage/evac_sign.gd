@tool
class_name EvacSign extends Node3D
## Variable evacuation sign. M1: static content (target_exit set at build time).
## M5+: MARL policy rewrites target_exit via the scene-manipulation plane.

@export var sign_id: String = ""
@export var target_exit: String = "" : set = _set_target_exit
@export var view_distance: float = SimParams.SIGN_VIEW_DISTANCE
@export var view_half_angle_deg: float = SimParams.SIGN_VIEW_HALF_ANGLE_DEG

const PANEL_HEIGHT: float = 2.5

@onready var _label: Label3D = get_node_or_null("Panel/Label3D")

func _ready() -> void:
	add_to_group("evac_signs")
	if _label != null:
		_label.text = target_exit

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

func is_in_discovery_range(observer_pos: Vector3) -> bool:
	var to_sign := _panel_world_pos() - observer_pos
	to_sign.y = 0.0
	var distance := to_sign.length()
	return distance <= view_distance and distance >= 0.01

func is_visible_from(observer_pos: Vector3, _observer_forward: Vector3) -> bool:
	return is_in_discovery_range(observer_pos) and has_clear_line_of_sight(observer_pos)

## Occlusion only (no cone, no distance): is the panel in direct line of sight?
## 供发现/读牌遮挡检测用——读牌范围只看 10 m 圆(SIGN_COVERAGE_RADIUS),不看朝向。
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
