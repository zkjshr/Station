class_name JourneyAgent extends Node3D
## LLM-driven passenger (M4a). walk_to() sets the nav target and the agent walks
## in real-time (real-time mode, NOT the M3 turn loop). Poll nav_status() until
## "arrived". Progress flags (dynamic dict, set by config-driven verbs) feed agent_state and the journey completion check.

@export var speed: float = SimParams.JOURNEY_WALK_SPEED

var flags: Dictionary = {}  # progress flags set by config-driven verbs (security_cleared/checked_in/boarded)

@onready var _nav_agent: NavigationAgent3D = $NavigationAgent3D

func _ready() -> void:
	add_to_group("journey_agent")

func walk_to(pos: Vector3) -> void:
	_nav_agent.target_position = pos

func nav_status() -> String:
	return "walking" if not _nav_agent.is_navigation_finished() else "arrived"

func _physics_process(delta: float) -> void:
	if _nav_agent.is_navigation_finished():
		return
	var dest := _nav_agent.get_next_path_position()
	dest.y = global_position.y
	var dir := dest - global_position
	if dir.length() > 0.01:
		rotation.y = lerp_angle(rotation.y, atan2(dir.x, dir.z), 10.0 * delta)
	global_position = global_position.move_toward(dest, speed * delta)
