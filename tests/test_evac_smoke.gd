extends SceneTree
## Usage: godot --headless --path . --script tests/test_evac_smoke.gd
## Integration smoke: full station scene + crowd; at least one pedestrian must
## evacuate within the budget.
## wide+burst(2026-08-15):hotspot_wide 160×60 + burst 预填充 200 人 + 无兜底找牌。
## 实测(seed 0):前 ~60s 零疏散(找牌/远行),~80s 起疏散,180s 疏散 95/200。
## 疏散慢是 wide+无兜底的真实特性(spec 2026-08-14 预警),故预算 40s → 100s 如实放宽。

var _sim_time: float = 0.0
var _mgr: CrowdManager

const BUDGET := 100.0  # sim 秒;实测 80s 已有 16 人疏散,留余量

func _initialize() -> void:
	Engine.time_scale = 4.0
	var scene: Node = load("res://stages/station/station.tscn").instantiate()
	root.add_child(scene)
	_mgr = scene.get_node("CrowdManager")
	_mgr.spawn_rate = 30.0
	# burst 布局:_physics_process 不再 trickle spawn,须 reset 预填充 cohort。
	await physics_frame  # 等 navmesh 首同步,spawn 取样要用
	await physics_frame
	_mgr.reset(0)

func _process(delta: float) -> bool:
	_sim_time += delta  # delta is already time-scaled
	if _sim_time >= BUDGET:
		if _mgr.evacuated_count <= 0:
			push_error("CHECK FAILED: %.0f sim-s zero evacuees (alive=%d)" % [BUDGET, _mgr.alive_count])
			quit(1)
		else:
			print("PASS test_evac_smoke evacuated=%d alive=%d" % [_mgr.evacuated_count, _mgr.alive_count])
			quit(0)
	return false
