class_name InputController extends Node

signal MovementDestination(pos: Vector3)

@export_category("Required Scene")
@export var camera: Camera3D

@onready var _viewport: Viewport = get_viewport()
@onready var _space_state: PhysicsDirectSpaceState3D = get_viewport().world_3d.direct_space_state

const RAY_LENGHT: float = 1000.0

func _unhandled_input(event: InputEvent) -> void:
	# 2026-10-18 修复:HUD/Control 上的点击不再驱动角色。原实现轮询
	# Input.is_action_just_pressed(绕过 UI 事件消费链,点按钮也会触发移动);
	# 改走 _unhandled_input——按钮按下即被 UI 消费,不会进入未处理事件流。
	# (首版 gui_get_hovering_control 在 4.7 运行时不存在,点击 HUD 即崩。)
	if event.is_action_pressed(&"MovementDestination"):
		var mouse_position: Vector2 = _viewport.get_mouse_position()

		var ray_origin: Vector3 = camera.project_ray_origin(mouse_position)
		var ray_end: Vector3 = camera.project_ray_normal(mouse_position) * RAY_LENGHT
		var ray_query: PhysicsRayQueryParameters3D = PhysicsRayQueryParameters3D.create(ray_origin, ray_end)
		#ray_query.collision_mask = 0b00000000_00000000_00000000_00000001

		var query_result: Dictionary = _space_state.intersect_ray(ray_query)
		if query_result:
			MovementDestination.emit(query_result.position)
