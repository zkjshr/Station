class_name EpisodeController extends Node
## In-episode plane (M3): turn-based RL loop. Between decisions the SceneTree is
## paused (crowd frozen); step() unpauses, advances DECISION_PERIOD of physics
## frames, re-pauses, then reports obs/reward/done via the `completed` signal.
## process_mode ALWAYS so it keeps running while the tree is paused. The tree is
## only paused after an RPC reset arrives, so the interactive M1 demo is unaffected.

signal completed(result: Dictionary)

@export var crowd_manager: CrowdManager
@export var station_builder: StationBuilder

var _observer: MacroObserver
var _dispatcher: CentralDispatcher
var _central_dispatch := false  # central_dispatch 臂:窗首对未排队行人贪心改派
var _episode_active := false
var _advancing := false
var _frames_left := 0
var _sim_time := 0.0
var _last_evacuated := 0
var _default_targets: Dictionary = {}  # EvacSign -> layout-default target_exit

func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	add_to_group("episode_controller")
	_observer = MacroObserver.new()
	_observer.setup(crowd_manager, station_builder)

	add_child(_observer)
	_dispatcher = CentralDispatcher.new()
	_dispatcher.crowd_manager = crowd_manager
	add_child(_dispatcher)
	if station_builder != null:
		station_builder.built.connect(rebind_layout)
	rebind_layout()

func rebind_layout() -> void:
	_default_targets.clear()
	for s in get_tree().get_nodes_in_group("evac_signs"):
		_default_targets[s] = s.target_exit
	if _observer != null:
		_observer.rebind_layout()

func describe() -> Dictionary:
	return {
		"agents": _sign_ids(),
		"exit_ids": _exit_ids(),
		"obs_size": _observer.obs_size(),
		"obs_offsets": _observer.obs_offsets(),
		"decision_period": SimParams.DECISION_PERIOD,
		"fixed_fps": SimParams.FIXED_FPS,
		"nav_iteration": NavigationServer3D.map_get_iteration_id(
			crowd_manager.get_world_3d().navigation_map) if crowd_manager != null else 0,
	}

func observe() -> Dictionary:
	return {"obs": _observer.observe(_sim_time)}

## 世界模型的网格状态通道(WM 设计 v2 §2.2)。与 observe() 并存、互不影响。
func observe_cells() -> Dictionary:
	return _observer.observe_cells(_sim_time)

## RP6(2026-09-28): mid-egress exit closure(仅 --exit-closure 启用时生效)。
## 交给 crowd_manager 置零门宽并强制目标行人回 SEEK;reopen 恢复原宽。
func close_exit(eid: String, reopen: bool = false) -> Dictionary:
	if not SimParams.EXIT_CLOSURE_ENABLED:
		return {"error": "exit closure disabled (relaunch with -- --exit-closure)"}
	if not _episode_active:
		return {"error": "no active episode; call reset first"}
	crowd_manager.set_exit_closed(eid, not reopen)
	return {"ok": true, "exit_id": eid, "closed": not reopen}

func request_reset(seed: int, max_pedestrians: int = -1, central_dispatch: bool = false) -> Dictionary:
	_central_dispatch = central_dispatch  # reset 重建人群,forced 自然清零
	if max_pedestrians > 0:
		crowd_manager.max_pedestrians = max_pedestrians
	crowd_manager.spawn_total = crowd_manager.max_pedestrians  # one cohort per episode
	crowd_manager.reset(seed)
	for sign in _default_targets:
		sign.set_target_exit(_default_targets[sign])
	_sim_time = 0.0
	_last_evacuated = 0
	_observer.reset_snapshots()
	_episode_active = true
	_advancing = false
	get_tree().paused = true  # frozen until the first step
	return {"obs": _observer.observe(_sim_time)}

func request_step(actions: Dictionary) -> void:
	if not _episode_active:
		completed.emit({"error": "no active episode; call reset first"})
		return
	_apply_actions(actions)
	if _central_dispatch:
		_dispatcher.reassign()  # 窗首:对未排队行人贪心改派(牌动作照常应用,被 forced 者无视)
	_last_evacuated = crowd_manager.evacuated_count
	_observer.snapshot_step_start()
	# 帧数 ÷k:time_scale 下每帧推进 k/60 sim-s,钉死决策节奏 = DECISION_PERIOD sim-s
	_frames_left = int(SimParams.DECISION_PERIOD * SimParams.FIXED_FPS / SimParams.TIME_SCALE)
	_advancing = true
	get_tree().paused = false

func _physics_process(delta: float) -> void:
	if not _advancing:
		return
	_sim_time += delta
	_frames_left -= 1
	if _frames_left <= 0:
		_advancing = false
		get_tree().paused = true
		_finish_step()

func _finish_step() -> void:
	var evacuated := crowd_manager.evacuated_count
	var terms := _observer.reward_terms()
	var reward: float = SimParams.REWARD_W_EVAC * (float(evacuated - _last_evacuated) - float(terms["avail"])) \
		- SimParams.REWARD_GAMMA * float(terms["imbalance"])
	var done := crowd_manager.alive_count == 0 or _sim_time >= SimParams.effective_max_episode_time()
	if done and crowd_manager.alive_count == 0:
		reward += SimParams.REWARD_TERMINAL_BONUS
	completed.emit({
		"obs": _observer.observe(_sim_time),
		"reward": reward,
		"done": done,
		"evacuated": evacuated,
		"evacuated_per_exit": crowd_manager.evacuated_per_exit.duplicate(),
		"rho_peak": terms["rho_peak"],
		"imbalance": terms["imbalance"],
		"avail": terms["avail"],
		"sim_time": _sim_time,
	})

func _apply_actions(actions: Dictionary) -> void:
	var exit_ids := _exit_ids()
	for sign_id in actions:
		var idx := int(actions[sign_id])
		if idx < 0 or idx >= exit_ids.size():
			continue
		var sign := _sign_by_id(String(sign_id))
		if sign != null:
			sign.set_target_exit(exit_ids[idx])

## String(s.name),不是 s.name:节点名是 StringName,而 Godot 里 StringName 的 `<`
## 不是字典序比较,Array.sort() 会给出与 _sign_nodes_sorted()(它显式转了 String)
## 不同的顺序 —— 那会让 describe() 的 agents 下标与 obs 里的每牌块错位
## (2026-08-15 实测发现,与旧 parse_obs 配对错位同类)。
func _sign_ids() -> Array:
	var ids := []
	for s in get_tree().get_nodes_in_group("evac_signs"):
		ids.append(String(s.name))
	ids.sort()
	return ids

func _exit_ids() -> Array:
	var ids := []
	for m in get_tree().get_nodes_in_group("exit_zones"):
		ids.append(m.get_meta("exit_id"))
	ids.sort()
	return ids

func _sign_by_id(sign_id: String) -> EvacSign:
	for s in get_tree().get_nodes_in_group("evac_signs"):
		if s.name == sign_id:
			return s
	return null
