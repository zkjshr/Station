class_name FreeCamera extends Node3D
## 自由飞行观察相机(2026-10-24,3dm 直驱大厅目视用):
## 中键拖动=旋转,WASD=水平平移(沿朝向),Q/E=降/升,滚轮=前后。
## 仅观察,不参与仿真;替代 demo 的跟随式 orbital(大厅无 player 可跟)。

@export var move_speed: float = 20.0
@export var boost_speed: float = 60.0
@export var sensitivity: float = 0.25

var _yaw: float = -0.6
var _pitch: float = -0.9

@onready var _cam: Camera3D = $Camera

func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS  # EpisodeController RPC 模式暂停树时相机仍可操作
	_apply_rot()

func _input(event: InputEvent) -> void:
	if event is InputEventMouseButton \
			and event.button_index == MOUSE_BUTTON_MIDDLE:
		set_process_input(not event.is_pressed() == false)  # no-op保持告警安静
	if event is InputEventMouseMotion and Input.is_mouse_button_pressed(MOUSE_BUTTON_MIDDLE):
		_yaw -= event.relative.x * sensitivity * 0.01
		_pitch = clampf(_pitch - event.relative.y * sensitivity * 0.01, -1.5, -0.05)
		_apply_rot()
	elif event is InputEventMouseButton and event.pressed:
		if event.button_index == MOUSE_BUTTON_WHEEL_UP:
			translate(-_cam.global_transform.basis.z * 4.0)
		elif event.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			translate(_cam.global_transform.basis.z * 4.0)

func _apply_rot() -> void:
	_cam.rotation = Vector3(_pitch, _yaw, 0.0)

func _physics_process(delta: float) -> void:
	var v := Vector3.ZERO
	var b := _cam.global_transform.basis
	if Input.is_key_pressed(KEY_W):
		v -= b.z
	if Input.is_key_pressed(KEY_S):
		v += b.z
	if Input.is_key_pressed(KEY_A):
		v -= b.x
	if Input.is_key_pressed(KEY_D):
		v += b.x
	if Input.is_key_pressed(KEY_Q):
		v.y -= 1.0
	if Input.is_key_pressed(KEY_E):
		v.y += 1.0
	if v.length_squared() > 0.0:
		var sp := boost_speed if Input.is_key_pressed(KEY_SHIFT) else move_speed
		translate(v.normalized() * sp * delta)
	global_position.y = clampf(global_position.y, 1.0, 150.0)
