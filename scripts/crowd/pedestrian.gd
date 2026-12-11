class_name Pedestrian extends Node3D
## 社会力原型（沙箱实验 2026-11-29）：用 preload 引入，避免全局类名 / 循环引用问题。
const SfmAvoidance := preload("res://scripts/crowd/sfm_avoidance.gd")
## S-tier pedestrian: Gobot model + animation + NavigationAgent3D (RVO2 avoidance).
## Decisions (exit choice / sign reading) tick every SimParams.DECISION_INTERVAL.
## Sign-seeking state machine (spec 2026-08-13): SEEK (random 5m-point walk) ->
## APPROACH (walk to nearest visible sign) -> GUIDED (read signs within control
## radius; may re-route). forced/queued agents skip it entirely.
## 2026-11-28: the read zone is a circle when SimParams.SIGN_COVERAGE_RADIUS > 0
## (legacy: 20 m x ±30° double wedge), and each agent follows sign guidance at
## most SimParams.SIGN_MAX_GUIDANCE times before ignoring further signs.
## ponytail: hand-rolled decision tick; M5 swaps _decide() for a LimboAI behavior
## tree (queueing/panic/following) without changing the public API.

enum SignState { SEEK, APPROACH, GUIDED }

@onready var _nav: NavigationAgent3D = $NavigationAgent3D
@onready var _model: Node3D = $Model
## navmesh 回吸节流计数(ped_id 交错,均摊 NavigationServer 查询)。
var _reproj_cd: int = 0
## 偏差 repath 节流计数(与 _reproj_cd 同款交错)。
var _repath_cd: int = 0
var _detour_active := false
var _detour_position := Vector3.ZERO
## 冻结计时(nav_fin 且未入队)。
var _frozen_t: float = 0.0
var _win_pos: Vector3 = Vector3.ZERO
var _win_t: float = 0.0
## 出口采样哈希链:episode 种子(CrowdManager.seed)与改派计数,同种子复现。
var _episode_seed: int = 12345
var _retarget_i: int = 0
## 自动最近出口模式(HUD meta):持续动态指派最近出口,跳过读牌状态机。
var _auto_nearest := false

var speed: float = 1.4
## V2:自由流期望速度(不随密度变);`speed` 是按局部密度衰减后的当前期望速度。
var _free_speed: float = 1.4
## 密度查询用。行人是 CrowdManager 的直接子节点(见 crowd_manager._spawn_one),
## 所以用 get_parent() 拿,不新增注入参数 —— 少一个可能忘记接线的地方。
var _crowd_mgr: CrowdManager = null
## V3:该行人是否服从标识。出生时按 SIGN_COMPLIANCE_RATE 抽定,终生不变
## (对应现场实测中稳定存在的"不敏感者"群体,而非逐次随机忽略)。
var sign_compliant: bool = true
var target_exit_id: String = ""
## 兜底改派标记(2026-09-14 裁决链):true = 当前目标来自"游荡超时看见门洞"
## 的最近出口兜底,不是读牌;监控按此字段让 R7 区分"读牌"与"兜底"。
var target_is_fallback: bool = false
## 2026-11-28:一生中按标识牌指引定下/改派出口的次数(每完成一次 +1,含第一次)。
## 达 SimParams.SIGN_MAX_GUIDANCE 后不再听牌。兜底最近出口、自动最近出口、
## 集中改派都不经读牌,不计。
var sign_guidance_count: int = 0
var is_running: bool = false  # read by AnimationTree advance expressions
var is_queued: bool = false  # set by CrowdManager on FIFO join
var forced: bool = false  # central_dispatch assigned: skip sign reading (spec 2026-08-10)
var ped_id: int = -1  # 调试面板 ID;crowd_manager._spawn_one 顺序赋号(2026-08-15)
## 上一物理帧的实际位移速度(RVO 避让后)。MacroObserver.observe_cells() 用它算
## per-cell 平均流速矢量——密度图只说"人在哪",流速才说"往哪走"(WM 设计 v2 §2.2)。
## `speed` 是期望速率标量,不含方向,且不反映避让减速。
var last_velocity: Vector3 = Vector3.ZERO


var _rng: RandomNumberGenerator
var _tier: String = "s"  # "s" (full) or "m" (lite, M5)
var _decision_timer: float = 0.0
var _sign_cooldown: float = 0.0
var _read_cooldown_seconds: float = SimParams.SIGN_READ_COOLDOWN
var last_sign_read_sim_time: float = -1.0
var last_read_sign_id: String = ""
var last_destination_change_sim_time: float = -1.0
var _sign_state: SignState = SignState.SEEK
var _seek_elapsed: float = 0.0       # B6:SEEK 累计时长(兜底计时)
var _fallback_on: bool = false       # B6:兜底开关(env 可覆盖)
var _fallback_t: float = 60.0        # B6:兜底秒数
var _stuck_pos: Vector3 = Vector3.ZERO   # B6:卡死检测锚点
var _stuck_timer: float = 0.0            # B6:累计滞留时长
var _stuck_reassign_t: float = 0.0       # B6:滞留重定向阈值(0=关;env 覆盖)
var _approach_blind: float = 0.0         # B8:APPROACH 连续失牌时长
var _approach_blind_t: float = 0.0       # B8:APPROACH 失牌超时(setup 按 SimParams 取默认;env 覆盖)
## B9:第一眼跟随开关。SimParams 成员必须 const(静态访问),故运行时覆盖
## 放在类级静态变量上,由首个 setup 读 env 设定(headless 采集每集重启进程,等效全局)。
static var _first_sight: bool = false
var _exit_pos: Vector3 = Vector3.ZERO    # B7:当前目标出口坐标(队列推进用)
var _sight_read: bool = SimParams.SIGN_SIGHT_READ    # B7:视距读牌(env 覆盖)
var _queue_advance: bool = SimParams.QUEUE_ADVANCE   # B7:队列物理前进(env 覆盖)
## RC3:首选速度右舷侧偏(弧度)。0 = 关;见 SimParams.RVO_SIDE_BIAS_DEG。
var _rvo_bias_rad: float = 0.0
## 社会力原型（沙箱实验 2026-11-29）：行人想走的速度交给 CrowdManager 的 SfmAvoidance 统一积分，
## 不再调用引擎的 RVO。
var _sfm_want: Vector3 = Vector3.ZERO
var _sfm_slow: float = 0.0
var _sfm_move: bool = false
var _approach_sign: Node3D = null  # nearest visible sign being approached
var _max_guidance: int = SimParams.SIGN_MAX_GUIDANCE         # 听牌次数上限(env STATION_SIGN_MAX_GUIDANCE 覆盖)
var _coverage_radius: float = SimParams.SIGN_COVERAGE_RADIUS  # 圆形覆盖半径(m);0 = 旧楔形口径(env 覆盖)

# ---- 运营模式:车次时刻表驱动的乘车行为(2026-10-20) ----
## boarding=true 期间跳过疏散状态机(读牌/最近出口),由 _boarding_decide
## 驱动:聚集期条带内游走 → 检票期走向所属闸机排队(等待 manager 按闸机
## 吸收率放行)→ 停止检票后加速赶车,开车仍未通过 = 漏车(manager 收尸)。
var boarding := false
var b_done := ""            # "boarded"/"missed":由 CrowdManager 写入
var b_train: Dictionary = {}
var b_side := "A"
var b_strip := Rect2()
var b_ts_name := ""
var b_ts_pos := Vector3.ZERO
var b_ts_rect := Rect2()
var b_jit := Vector2.ZERO   # 闸机目标点抖动(防全员同点)
var _b_dispatch = null      # TrainDispatch(duck-typed:无头模式类表未注册)

var _bounds: Rect2 = Rect2()  # 场界(2026-09-10 越界钳回用)

func setup(rng: RandomNumberGenerator, tier: String = "s") -> void:
	var cm := get_parent()
	if cm is CrowdManager and cm.station_builder != null:
		var fs: Vector2 = cm.station_builder.floor_size
		if fs.x > 0.0:
			_bounds = Rect2(-fs.x / 2, -fs.y / 2, fs.x, fs.y)
	_rng = rng
	if cm is CrowdManager:
		_episode_seed = (cm as CrowdManager).seed
	_tier = tier
	# 无头采集性能开关(STATION_DISABLE_ANIM=1):关 AnimationTree,骨骼停
	# 在绑定姿势。动画是纯表现层(移动速度全由代码决定),关闭不影响动力学;
	# 无头模式不渲染,姿态不可见。未设置时行为逐位不变(对照实验用)。
	if OS.get_environment("STATION_DISABLE_ANIM") != "":
		var at: AnimationTree = get_node_or_null("AnimationTree")
		if at != null:
			at.active = false
	# 自动最近出口模式(2026-10-18,HUD meta "auto_nearest_exit"):出生即朝
	# 最近出口移动(复用 B6 兜底机制,目标经哈希链采样,同种子可复现),
	# 跳过 60 s SEEK 游荡;meta 缺省关,训练场景行为逐位不变。
	_auto_nearest = cm is CrowdManager and bool(cm.get_meta("auto_nearest_exit", false))
	if cm is CrowdManager and bool(cm.get_meta("auto_nearest_exit", false)) \
			and target_exit_id.is_empty():
		_fallback_to_nearest_exit()
	speed = _rng.randf_range(SimParams.WALK_SPEED_MIN, SimParams.WALK_SPEED_MAX)
	_free_speed = speed
	# 服从率可用环境变量 STATION_SIGN_COMPLIANCE 覆盖(0 = 关 = 100% 服从)。
	# 用环境变量而不是改常量:"理想服从假设的偏差"这个对照实验要在同一批代码上
	# 跑两轮,改常量会污染同批其它实验,也让两轮不可能真正并行。
	# 取值语义(**别用 0 当哨兵**:字面 0 应该是"无人服从",若拿它表示"关闭机制=全员
	# 服从"就正好反了,这类反义哨兵迟早被误用):
	#   "ideal" 或 "-1" -> 关闭机制,全员服从(连续介质模型的理想上界)
	#   0.0 ~ 1.0       -> 字面服从率(0 = 无人服从)
	#   未设置           -> 用 SimParams.SIGN_COMPLIANCE_RATE
	var rate := SimParams.SIGN_COMPLIANCE_RATE
	var ideal := not SimParams.SIGN_COMPLIANCE_ENABLED
	var ov := OS.get_environment("STATION_SIGN_COMPLIANCE")
	if ov != "":
		if ov == "ideal" or ov == "-1":
			ideal = true
		else:
			rate = clampf(float(ov), 0.0, 1.0)
			ideal = false
	sign_compliant = true if ideal else (_rng.randf() < rate)
	# B6(2026-09-06):SEEK 超时兜底开关与环境变量覆盖(语义见 sim_params)。
	# 不服从者读不进标识且无初始目标——兜底是他们唯一的疏散归宿。
	_fallback_on = SimParams.SIGN_SEEK_FALLBACK_ENABLED
	_fallback_t = SimParams.SIGN_SEEK_FALLBACK_TIME
	var ovf := OS.get_environment("STATION_SEEK_FALLBACK")
	if ovf != "":
		_fallback_on = ovf != "0"
		if float(ovf) > 0.0:
			_fallback_t = float(ovf)
	var ovs := OS.get_environment("STATION_STUCK_REASSIGN")
	if ovs.is_valid_float():
		_stuck_reassign_t = clampf(ovs.to_float(), 0.0, 600.0)
	_stuck_pos = global_position
	# B8:APPROACH 失牌超时默认取 SimParams(2026-09-14 裁决链开启:视距读牌
	# 关闭后,APPROACH 见不到牌将永远困在本态,回不到 SEEK,兜底也轮不到——
	# 实测集末 37 人全部 t=0.1 入 APPROACH 至终)。env STATION_APPROACH_BLIND
	# 可覆盖("0"=关,对照实验)。
	_approach_blind_t = SimParams.APPROACH_BLIND_TIME
	var ovb := OS.get_environment("STATION_APPROACH_BLIND")
	if ovb.is_valid_float():
		_approach_blind_t = clampf(ovb.to_float(), 0.0, 600.0)
	var ovsr := OS.get_environment("STATION_SIGN_SIGHT")
	if ovsr != "":
		_sight_read = ovsr != "0"
	# 2026-11-28:听牌次数上限与圆形覆盖半径。env 未设置 = 用 SimParams 默认;
	# "0" 分别表示"不限次数" / "回到旧楔形读牌区"(对照实验用)。
	var ovm := OS.get_environment("STATION_SIGN_MAX_GUIDANCE")
	if ovm.is_valid_int():
		_max_guidance = maxi(ovm.to_int(), 0)
	var ovc := OS.get_environment("STATION_SIGN_COVERAGE_RADIUS")
	if ovc.is_valid_float():
		_coverage_radius = maxf(ovc.to_float(), 0.0)
	_read_cooldown_seconds = _resolve_read_cooldown()
	var ovf1 := OS.get_environment("STATION_FIRST_SIGHT")
	if ovf1 != "":
		_first_sight = ovf1 != "0"
	var ova := OS.get_environment("STATION_QUEUE_ADVANCE")
	if ova != "":
		_queue_advance = ova != "0"
	# RC3(2026-09-14):侧偏角,env STATION_RVO_SIDE_BIAS 覆盖("0"=关,对照实验)。
	var bias := SimParams.RVO_SIDE_BIAS_DEG
	var ovsb := OS.get_environment("STATION_RVO_SIDE_BIAS")
	if ovsb.is_valid_float():
		bias = clampf(ovsb.to_float(), -30.0, 30.0)
	_rvo_bias_rad = deg_to_rad(bias)
	if SimParams.FD_CAP_MAX_SPEED:
		# V1(2026-08-21):避让不得让人跑得比自己的期望速度更快。原来 .tscn 里
		# max_speed=2.0 > 最大期望 1.6,RVO 的侧向绕行速度可以超过期望速度,
		# 实测 11.9% 的单元平均速度 > 1.6 并顶到 2.00 —— 这是"越挤越快"的直接来源。
		_nav.max_speed = speed
	# 出生无出口:nav 以自我为目标,SEEK 探索首拍即触发(2026-08-14)。
	# 2026-10-18 修复:自动最近出口模式下 setup 早段已指派目标+GUIDED,
	# 这里不得无条件覆盖回 SEEK/自我目标——否则"有出口 ID 但 nav 目标=
	# 自己",全员 nav_finished 原地冻结。
	if target_exit_id.is_empty():
		_sign_state = SignState.SEEK
		_approach_sign = null
		_nav.target_position = global_position
	# 头顶 ID 标签(调试,2026-08-15):仅非 headless 创建,训练零开销。
	if DisplayServer.get_name() != "headless":
		var lbl := Label3D.new()
		lbl.name = "IdLabel"
		lbl.text = str(ped_id)
		lbl.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		lbl.position = Vector3(0, 2.2, 0)
		lbl.add_to_group("ped_debug_label")
		add_child(lbl)

func set_exit_target(exit_id: String, exit_pos: Vector3) -> void:
	target_exit_id = exit_id
	_exit_pos = exit_pos
	_nav.target_position = exit_pos

# ---- 运营模式:乘车行为(2026-10-20) ----

func begin_boarding(t: Dictionary, side: String, dispatch) -> void:
	boarding = true
	b_train = t
	b_side = side
	_b_dispatch = dispatch
	b_strip = dispatch.strip_for(int(t["gate"]), side)
	var ts: Dictionary = dispatch.turnstile_for(int(t["gate"]), side)
	b_ts_name = str(ts.get("name", ""))
	b_ts_pos = ts.get("pos", global_position)
	var tr: Rect2 = ts.get("rect", Rect2(global_position.x - 1.0, global_position.z - 1.0, 2.0, 2.0))
	b_ts_rect = tr
	b_jit = Vector2(_rng.randfn(0.0, 1.2), _rng.randfn(0.0, 1.2))
	speed = 0.85          # 候车漫步速度
	target_exit_id = ""   # 乘车态:不参与疏散逻辑/出口队列
	_sign_state = SignState.SEEK
	_pick_wander_target()


## 疏散触发:乘车态整体切回疏散(SEEK 读牌/最近出口),初始分布即当前
## 非均质候车分布——这是运营模式存在的意义。
func stop_boarding() -> void:
	boarding = false
	speed = 1.4
	_frozen_t = 0.0
	_nav.target_position = global_position


func _boarding_decide() -> void:
	if _b_dispatch == null:
		return
	_frozen_t = 0.0   # 候车站立/游走不是卡死,禁用传送兜底
	var m: float = _b_dispatch.ops_min
	if m >= float(b_train.get("dep_min", 0.0)):
		return     # 已开车:等 manager 漏车收尸,不再导航
	if m >= float(b_train.get("stop", 0.0)):
		speed = 1.9   # 停止检票后狂奔
	elif m >= float(b_train.get("checkin", 0.0)):
		speed = 1.25
	else:
		speed = 0.85
	if m >= float(b_train.get("checkin", 0.0)):
		_nav.target_position = b_ts_pos + Vector3(b_jit.x, 0.0, b_jit.y)
		return
	if _nav.is_navigation_finished():
		_pick_wander_target()


func _pick_wander_target() -> void:
	var r := b_strip
	var p := Vector3(_rng.randf_range(r.position.x, r.end.x), 0.0,
			_rng.randf_range(r.position.y, r.end.y))
	_nav.target_position = _navmesh_projected(p)


func _in_ts_rect() -> bool:
	return global_position.x > b_ts_rect.position.x - 0.4 \
			and global_position.x < b_ts_rect.end.x + 0.4 \
			and global_position.z > b_ts_rect.position.y - 0.4 \
			and global_position.z < b_ts_rect.end.y + 0.4
func _ready() -> void:
	# 2026-11-07: CORRIDORFUNNEL(0) = 漏斗算法,路径紧贴障碍转角(经典 A* 表现);
	# EDGECHANNEL(1,旧) = 边通道,路径被拉直成公共走廊导致人群汇集。
	_nav.path_postprocessing = 0
	_nav.simplify_path = false
	_nav.velocity_computed.connect(_on_velocity_computed)
	if SfmAvoidance.ENABLED:
		_nav.avoidance_enabled = false      # 社会力原型：不用引擎的 RVO
	_nav.navigation_finished.connect(_on_navigation_finished)
	# HUD "A*路径"开关继承:reset 重撒的新 agent 沿用 CrowdManager 上的
	# 开关状态(meta "path_debug"),重置人群后无需再点一次。
	var cmp := get_parent()
	if cmp is CrowdManager and bool(cmp.get_meta("path_debug", false)):
		_nav.debug_enabled = true
	# 行人亮色(2026-10-14 用户需求:agent 在浅色地板/深色座椅上都要显眼)。
	# gobot 原色偏灰白,统一覆盖橙红 + 淡自发光,顶视/追尾都醒目。
	var pmat := StandardMaterial3D.new()
	pmat.albedo_color = Color(1.0, 0.33, 0.05)
	pmat.emission_enabled = true
	pmat.emission = Color(1.0, 0.33, 0.05)
	pmat.emission_energy_multiplier = 0.35
	pmat.roughness = 0.6
	for mi in _model.find_children("*", "MeshInstance3D", true, false):
		(mi as MeshInstance3D).material_override = pmat

func _physics_process(delta: float) -> void:
	_decision_timer -= delta
	_sign_cooldown -= delta
	if _decision_timer <= 0.0:
		_decision_timer = _decision_interval()
		_decide()
	# 冻结/停滞统一计时(2026-10-18 终版):nav 完成未入队直接累计;
	# "跑步中"者用 5 s 窗口净位移 < 0.5 m 判停滞(逐帧阈值会被高频
	# 抖动骗过,种子 888 残留 1 人案例)。超时由 decide 重新寻路。
	if _nav.is_navigation_finished() and not is_queued:
		_frozen_t += delta
	else:
		_win_t += delta
		if _win_t >= 5.0:
			if not is_queued and global_position.distance_to(_win_pos) < 0.5:
				_frozen_t += 5.0
			else:
				_frozen_t = 0.0
			_win_pos = global_position
			_win_t = 0.0
		elif is_queued:
			_frozen_t = 0.0
	if _nav.is_navigation_finished():
		is_running = false
		_nav.velocity = Vector3.ZERO
		_sfm_want = Vector3.ZERO
		_sfm_move = false
		return
	is_running = true
	var next_pos := _nav.get_next_path_position()
	if _detour_active:
		if global_position.distance_to(_detour_position) <= 0.6:
			_detour_active = false
			var target := _nav.target_position
			_nav.target_position = global_position
			_nav.target_position = target
			next_pos = _nav.get_next_path_position()
		else:
			next_pos = _detour_position
	# Same facing convention as player.gd: model looks along movement direction.
	var away := next_pos.direction_to(global_position)
	_model.global_rotation.y = lerp_angle(_model.global_rotation.y, atan2(away.x, away.z) + PI, 10.0 * delta)
	var dir := global_position.direction_to(next_pos)
	dir.y = 0.0
	# RC3:首选速度右舷侧偏(绕 Y 轴负向 = 行进方向右侧),破 ORCA 对称 standoff。
	# 右舷侧偏：RVO 一直开着；社会力原型可用 STATION_SFM_BIAS=1 打开（治对向相遇的对称卡死）
	if _rvo_bias_rad != 0.0 and (not SfmAvoidance.ENABLED or OS.get_environment("STATION_SFM_BIAS") == "1" or OS.get_environment("STATION_AVOID") == "hybrid"):
		dir = dir.rotated(Vector3.UP, -_rvo_bias_rad)
	_apply_density_speed()
	if SfmAvoidance.ENABLED:
		_sfm_want = dir.normalized() * speed    # 想走的速度；实际的移动由 SfmAvoidance.step 统一算
		_sfm_move = true
	else:
		_nav.velocity = dir.normalized() * speed

## V2(2026-08-21):按局部密度衰减期望速度,实现 Weidmann (1993) 的速度-密度关系。
## 为什么必须显式施加而不指望 RVO 涌现:实测 RVO2 在 ρ<2 时几乎不减速,且避让会
## **提高**速度模长,导致基本图方向与所有经验研究相反(密度-速度秩相关 +1.00)。
## 文献依据见 station_rl/fundamental_diagram.py 的 docstring。
func _apply_density_speed() -> void:
	if not SimParams.FD_ENABLED:
		return
	if _crowd_mgr == null:
		var par := get_parent()
		if par is CrowdManager:
			_crowd_mgr = par
		else:
			return
	var rho: float = _crowd_mgr.density_at(global_position)
	if rho <= 0.001:
		speed = _free_speed
	else:
		var e := exp(-SimParams.FD_GAMMA * (1.0 / rho - 1.0 / SimParams.FD_RHO_MAX))
		var frac := clampf((1.0 - e) * SimParams.FD_SPEED_GAIN,
			SimParams.FD_MIN_SPEED_FRAC, 1.0)
		speed = _free_speed * frac
	if SimParams.FD_CAP_MAX_SPEED:
		_nav.max_speed = maxf(speed, 0.05)

func _on_velocity_computed(safe_velocity: Vector3) -> void:
	# 行人位置直接积分,移动线段由真实 trimesh 碰撞阻挡;钳速 + 场界钳回。
	# STATION_SAFE_VEL_CLAMP=0 关闭钳速。
	var clamp_v := SimParams.SAFE_VEL_CLAMP
	var env_v := OS.get_environment("STATION_SAFE_VEL_CLAMP")
	if not env_v.is_empty():
		clamp_v = clampf(env_v.to_float(), 0.0, 10.0)
	if clamp_v > 0.0 and safe_velocity.length() > clamp_v:
		safe_velocity = safe_velocity.normalized() * clamp_v
	last_velocity = safe_velocity
	var next_position := global_position + safe_velocity * get_physics_process_delta_time()
	var motion := next_position - global_position
	if motion.length_squared() > 0.0000001:
		var query := PhysicsRayQueryParameters3D.create(
				global_position + Vector3.UP * 0.5, next_position + Vector3.UP * 0.5)
		query.collision_mask = 0b1
		var hit := get_world_3d().direct_space_state.intersect_ray(query)
		if hit.is_empty():
			global_position = next_position
		else:
			var normal: Vector3 = hit["normal"]
			normal.y = 0.0
			if normal.length_squared() < 0.000001:
				normal = -motion.normalized()
			normal = normal.normalized()
			global_position = hit["position"] + normal * SimParams.NAV_AGENT_RADIUS
			_detour_active = false
			_choose_detour(hit["collider"])
			var slide_motion := motion.slide(normal)
			if slide_motion.length_squared() <= 0.0000001:
				var tangent := Vector3.UP.cross(normal).normalized()
				if tangent.dot(_nav.target_position - global_position) < 0.0:
					tangent = -tangent
				slide_motion = tangent * motion.length()
			if slide_motion.length_squared() > 0.0000001:
				var slide_position := global_position + slide_motion
				var slide_query := PhysicsRayQueryParameters3D.create(
						global_position + Vector3.UP * 0.5, slide_position + Vector3.UP * 0.5)
				slide_query.collision_mask = 0b1
				var slide_hit := get_world_3d().direct_space_state.intersect_ray(slide_query)
				if slide_hit.is_empty():
					global_position = slide_position
				else:
					var slide_normal: Vector3 = slide_hit["normal"]
					slide_normal.y = 0.0
					global_position = slide_hit["position"] + slide_normal.normalized() * SimParams.NAV_AGENT_RADIUS
	if _bounds.size.x > 0.0:
		global_position.x = clampf(global_position.x,
				-_bounds.size.x / 2 + 0.45, _bounds.size.x / 2 - 0.45)
		global_position.z = clampf(global_position.z,
				-_bounds.size.y / 2 + 0.45, _bounds.size.y / 2 - 0.45)
	global_position.y = 0.0
	# navmesh 约束(2026-10-17):RVO 互挤可能把人推进座椅块等 trimesh 在
	# navmesh 上挖出的洞,洞内拿不到有效路径就会原地踏步。按 ped_id 交错
	# 每 5 物理帧检查一次,偏离网格 >0.6 m 吸附回最近网格点。
	# 哨兵(同 _random_spawn_point 的事故注释):navmap 首次同步完成前
	# map_get_closest_point 恒返回 (0,0,0)——不设哨兵会把全员吸到原点
	# (2026-10-17 回归:全体堆原点 + RVO 卡死的根因)。
	_reproj_cd -= 1
	if _reproj_cd <= 0 and not _detour_active:
		_reproj_cd = 25
		var map := get_world_3d().navigation_map
		if NavigationServer3D.map_get_iteration_id(map) == 0:
			return
		var cp := NavigationServer3D.map_get_closest_point(map, global_position)
		if cp != Vector3.ZERO and cp.distance_to(global_position) > 0.6 \
				and not _point_hits_obstacle(cp):
			global_position = cp
	# 偏差 repath(2026-10-18 用户裁决,官方文档模式):RVO 避让不知道
	# navmesh,可把人推离 A* 路径;偏移后直奔旧航点的连线会横穿障碍
	# 洞,表现为顶着座椅/墙体卡住。交错节流:每 15 物理帧测一次
	# "到当前路径段的垂距",> 1 m 触发重设 target_position,让 A* 从
	# 当前位置重算路径。target_position setter 有相等守卫,先 ε 挪
	# 再设回原值以强制触发重算。
	_repath_cd -= 1
	if _repath_cd <= 0 and not is_queued and not _nav.is_navigation_finished():
		_repath_cd = 15
		var path := _nav.get_current_navigation_path()
		if path.size() >= 2:
			var idx := clampi(_nav.get_current_navigation_path_index(), 1, path.size() - 1)
			var ct := _cross_track(global_position, path[idx - 1], path[idx])
			if ct > 1.0:
				var t := _nav.target_position
				_nav.target_position = t + Vector3(0, 0.001, 0)
				_nav.target_position = t
	# Gobot 原点 = 脚底(实测 AABB min_y≈0);-0.25 是旧模型遗留,
	# 复刻模型行走面回零后会把脚踩进地板,2026-10-16 归零。
	_model.global_position = global_position

func _choose_detour(collider: Object) -> void:
	if _detour_active or not collider.has_meta("source_aabb"):
		return
	var a: AABB = collider.get_meta("source_aabb")
	var margin := SimParams.NAV_AGENT_RADIUS + 0.25
	var x0 := a.position.x - margin
	var x1 := a.end.x + margin
	var z0 := a.position.z - margin
	var z1 := a.end.z + margin
	var candidates: Array[Vector3] = [
		Vector3(x0, 0, z0), Vector3(x0, 0, z1),
		Vector3(x1, 0, z0), Vector3(x1, 0, z1)]
	var best := Vector3.ZERO
	var best_score := INF
	for candidate in candidates:
		if global_position.distance_to(candidate) < 0.75 or _point_hits_obstacle(candidate):
			continue
		if _bounds.size.x > 0.0 and not _bounds.has_point(Vector2(candidate.x, candidate.z)):
			continue
		var query := PhysicsRayQueryParameters3D.create(
				global_position + Vector3.UP * 0.5, candidate + Vector3.UP * 0.5)
		query.collision_mask = 0b1
		if not get_world_3d().direct_space_state.intersect_ray(query).is_empty():
			continue
		var score := global_position.distance_to(candidate) + candidate.distance_to(_nav.target_position)
		if score < best_score:
			best_score = score
			best = candidate
	if best_score < INF:
		_detour_position = best
		_detour_active = true

func _on_navigation_finished() -> void:
	# Door-queue model (M5c): arriving at the exit marker is NOT evacuation —
	# the agent waits in the exit's FIFO queue and is freed only by
	# CrowdManager absorption. Just stand at the door.
	is_running = false

## Sign-seeking state machine (spec 2026-08-13). Called every decision tick.
func _decide() -> void:
	if _rng == null:
		return
	# B7:队列物理前进——已入队者随队列推进朝门洞走,不再定在入队点。
	# 走到门口即被吸收;关(默认)时保持旧"原地等待远程吸收"行为。
	if is_queued:
		if _queue_advance and _nav.is_navigation_finished():
			_nav.target_position = _exit_pos
		return
	if forced:
		return  # dispatched (central) agents never seek signs
	# 运营模式乘车脑(2026-10-20):候车/检票/赶车,不走读牌状态机。
	if boarding:
		_boarding_decide()
		return
	# 自动最近出口模式(2026-10-18 用户裁决):持续朝"当前直线最近出口"走,
	# 跳过读牌状态机。带 2 m 滞回——新出口须比当前目标近 2 m 以上才切换,
	# 防止等距线附近来回横跳;目标点仍走哈希链采样(同种子可复现)。
	if _auto_nearest:
		if _nav.is_navigation_finished() and not is_queued and not target_exit_id.is_empty():
			# 到达出口目标点但未被吸收:采样点被投影带出吸收区外,
			# nav_finished 提前返回导致永久站立(2026-10-18 无头残留)。
			# 自愈:改指 marker(门线中心,构造上在吸收区内)重新走向门洞;
			# 已在 marker 1.5 m 内仍未入队则保持(等待 _scan_joins)。
			for m in get_tree().get_nodes_in_group("exit_zones"):
				if str(m.get_meta("exit_id")) == target_exit_id and global_position.distance_to(m.global_position) > 1.5:
					set_exit_target(target_exit_id, _navmesh_projected(m.global_position))
					break
			return
		var best_id := ""
		var best_d := INF
		var cur_d := INF
		for m in get_tree().get_nodes_in_group("exit_zones"):
			var eid := str(m.get_meta("exit_id"))
			var d := global_position.distance_to(m.global_position)
			if d < best_d:
				best_d = d
				best_id = eid
			if eid == target_exit_id:
				cur_d = d
		if best_id != "" and (target_exit_id.is_empty() or best_d < cur_d - 2.0):
			_apply_exit(best_id)
			_sign_state = SignState.GUIDED
		return
	if _nav.is_navigation_finished() and not is_queued:
		if not target_exit_id.is_empty():
			if _repath_to_reachable_exit():
				return
		elif _sign_state == SignState.APPROACH:
			_sign_state = SignState.SEEK
			_approach_sign = null
			_pick_explore_target()
			return
	# B6:统一卡死检测(所有状态)——滞留超阈值且未入队 -> 重定向最近出口。
	# 覆盖 SEEK 之外的两类永滞:APPROACH 卡牌前(块挡路,永进不了控制半径)、
	# 门袋挤压(导航已完成但 2 m 入队区外,RVO 对称互让死锁)。
	# 默认关(STATION_STUCK_REASSIGN 秒数覆盖),关 = 旧行为逐位不变。
	if _stuck_reassign_t > 0.0 and not is_queued:
		if global_position.distance_to(_stuck_pos) < 0.5:
			_stuck_timer += _decision_interval()
		else:
			_stuck_timer = 0.0
			_stuck_pos = global_position
		if _stuck_timer >= _stuck_reassign_t:
			_stuck_timer = 0.0
			_fallback_to_nearest_exit()
	match _sign_state:
		SignState.SEEK:
			# 纯找牌无兜底(2026-08-14):无超时回退,找到牌才离开 SEEK
			# B6(2026-09-06)修订:无目标永续游走实测为滞留缺陷主因
			# (rooms 基础布局 N=200:41.5% 零目标;含不服从者 35%)。
			# 兜底(flag 默认关,STATION_SEEK_FALLBACK 覆盖):SEEK 累计
			# 超 _fallback_t 秒仍未读到牌 -> 目标改为最近出口。
			_seek_elapsed += _decision_interval()
			if _fallback_on and target_exit_id.is_empty() \
					and _seek_elapsed >= _fallback_t:
				_fallback_to_nearest_exit()
				return
			var sign := _nearest_visible_sign()
			if sign != null:
				# B7 视距读牌(2026-09-14 裁决:R7"楔形外读牌=0"按字面验收,
				# SIGN_SIGHT_READ 默认关):开时看见牌即获知并直奔出口;关时
				# 恢复 spec 2026-08-13 状态机——看见牌只走近(APPROACH),
				# 楔形内才获知出口。
				if _sight_read and sign_compliant \
						and not str(sign.target_exit).is_empty() \
						and _can_follow_sign():
					_apply_exit(str(sign.target_exit))
					_sign_state = SignState.GUIDED
					_approach_sign = null
					return
				_enter_approach(sign)
				return
			elif _nav.is_navigation_finished():
				_pick_explore_target()  # arrived -> next random 5m point
		SignState.APPROACH:
			var sign := _nearest_visible_sign()
			if sign != null:
				# B7 视距读牌:可见牌换目标时立即改派(不必走进控制半径)。
				# RC2(第 3 轮):同 SEEK——导航终点走出口 marker,不落牌位。
				if _sight_read and sign_compliant \
						and not str(sign.target_exit).is_empty() \
						and str(sign.target_exit) != target_exit_id \
						and _can_follow_sign():
					_apply_exit(str(sign.target_exit))
				# G-C(2026-09-10)重目标迟滞:两牌可见时"每拍改派最近"会让等距
				# 附近的 agent 左右翻转(nav 目标每拍重设=踱步)。仅当新最近牌
				# 比当前 approach 牌近 ≥1.0 m 才改派,否则保持当前牌与路径。
				var switch_sign := true
				if _approach_sign != null and is_instance_valid(_approach_sign) \
						and sign != _approach_sign:
					var d_new: float = global_position.distance_to(sign.global_position)
					var d_cur: float = global_position.distance_to(_approach_sign.global_position)
					switch_sign = d_new < d_cur - 1.0
				if switch_sign:
					_enter_approach(sign)
				_approach_blind = 0.0
			else:
				# B8(2026-09-07):APPROACH 失牌超时。滞留取证实锤:无目标者
				# 77-81% 卡在本态——看见牌进 APPROACH 后视线被人群/块间歇
				# 遮挡,_nearest_visible_sign 返回空时本分支原本不做任何事,
				# 既不回 SEEK 也不触发 SEEK 里的兜底(兜底只覆盖 SEEK)。
				# 行人走到牌的投影点站定后即使视野恢复也无逃逸路径。
				# 修复:连续 _approach_blind_t 秒看不到牌 -> 退回 SEEK
				# (随机探索,给兜底/视距读牌重新机会)。flag 默认关。
				_approach_blind += _decision_interval()
				if _approach_blind_t > 0.0 and _approach_blind >= _approach_blind_t:
					_approach_blind = 0.0
					_sign_state = SignState.SEEK
					_approach_sign = null
					_nav.target_position = global_position
					return
			if _approach_sign != null and _in_read_zone(_approach_sign):
				_enter_guided()  # 板面正前方可读楔形区内 -> 读牌
		SignState.GUIDED:
			_read_sign()  # existing read-and-possibly-re-route behavior
			# 逃逸(2026-08-15):读完仍无出口且已走到目标点(= 停在牌下不动),退回 SEEK
			# 继续探索。GUIDED 原本是吸收态,8-14 删 EXPLORE_TIMEOUT 兜底后失去唯一
			# 逃逸路径 → 读不到牌即永久静止。spec 8-14 §43「找不到牌的行人**一直
			# 探索**、永不疏散」要求的是持续探索,静止从不在允许范围内——本分支恢复
			# 该原意,不引入任何"超时后自动疏散"的兜底(无兜底口径不变)。
			if target_exit_id.is_empty() and _nav.is_navigation_finished():
				_sign_state = SignState.SEEK
				_approach_sign = null
				_pick_explore_target()

func _repath_to_reachable_exit() -> bool:
	var nav_map := _nav.get_navigation_map()
	if NavigationServer3D.map_get_iteration_id(nav_map) == 0:
		return false
	var closest := NavigationServer3D.map_get_closest_point(nav_map, global_position)
	if closest != Vector3.ZERO and not _point_hits_obstacle(closest):
		global_position = closest
	var candidates := get_tree().get_nodes_in_group("exit_zones")
	candidates.sort_custom(func(a, b):
		return global_position.distance_squared_to(a.global_position) \
				< global_position.distance_squared_to(b.global_position))
	for m in candidates:
		var target := _navmesh_projected(m.global_position)
		var path := NavigationServer3D.map_get_path(nav_map, global_position, target, true)
		if path.is_empty():
			continue
		_nav.target_position = global_position
		set_exit_target(str(m.get_meta("exit_id")), target)
		return true
	return false

## B6:SEEK 超时兜底——目标改为最近出口(直线距离)。真实对应:游荡超时后
## 看见了门洞。设置后转 GUIDED(服从者仍可被其他牌再改派,与常规一致)。
func _fallback_to_nearest_exit() -> void:
	var best_d := INF
	var second_d := INF
	var best_id := ""
	var second_id := ""
	var best_m: Marker3D = null
	var second_m: Marker3D = null
	for m in get_tree().get_nodes_in_group("exit_zones"):
		var eid := str(m.get_meta("exit_id"))
		var dd := global_position.distance_to(m.global_position)
		if dd < best_d:
			second_d = best_d
			second_id = best_id
			second_m = best_m
			best_d = dd
			best_id = eid
			best_m = m
		elif dd < second_d:
			second_d = dd
			second_id = eid
			second_m = m
	# 滞留自愈专用修正(2026-10-24):若最近口=当前目标(座椅端头转角 RVO
	# 蠕行实测:重指同口 nav 重设后路径同向,6 s 循环触发永不解),轮换到
	# 次近口——换向才破对称。SEEK 超时调用处(current 为空)不受影响;
	# 默认关(flag)时此函数不会被走到,采集口径不变。
	if best_id == target_exit_id and second_id != "" and second_m != null:
		best_id = second_id
		best_m = second_m
	if best_id.is_empty():
		return
	set_exit_target(best_id, _exit_random_point(best_m))
	target_is_fallback = true  # 兜底归宿,非读牌(R7 口径,监控按 fb 豁免)
	_sign_state = SignState.GUIDED
	_approach_sign = null

## APPROACH: head for the nearest visible sign. `sign` is the current best.
func _enter_approach(sign: Node3D) -> void:
	_sign_state = SignState.APPROACH
	_approach_sign = sign
	# R7 裁决链(2026-09-14):可读区是板轴 ±30° 双面楔形——径直走向牌位会
	# 被人流挡停在牌的侧面(90° 超出楔形),看得见却永远读不到,且"看得见"
	# 令 B8 盲计时清零、兜底轮不到(实测 43 人困于此至集末)。改为走向牌轴上
	# 朝向行人一侧的楔内点(距牌 2.5 m),到位即入楔可读。
	var axis := -sign.global_transform.basis.z
	axis.y = 0.0
	axis = axis.normalized()
	var to_agent := global_position - sign.global_position
	to_agent.y = 0.0
	var side := 1.0 if axis.dot(to_agent) >= 0.0 else -1.0
	var stand := sign.global_position + axis * side * 2.5
	_nav.target_position = _navmesh_projected(stand)

## 把一个世界点投影到 navmesh 上的最近可行走点(与 _pick_explore_target 同口径)。
## 用于 APPROACH 目标:直接赋不可行走的点会让 NavigationAgent 停在边界并置
## is_navigation_finished() → _physics_process 提前 return → 朝向冻结 → 出视锥 →
## 读不到牌 → GUIDED 吸收态死锁(2026-08-15 实测 14/90 永久静止)。
## 牌自 2026-08-15 起已不参与 navmesh 烘焙(station_builder._attach_signs),牌位置
## 本身已可达;此投影是防御层,兜住"牌被摆进墙里/摆到 navmesh 外"的布局。
## navmesh 未同步时保留原点;同步后也拒绝落在真实碰撞体内部的孤岛投影。
func _navmesh_projected(p: Vector3) -> Vector3:
	var nav_map: RID = _nav.get_navigation_map()
	if not nav_map.is_valid() or NavigationServer3D.map_get_iteration_id(nav_map) == 0:
		return p
	var proj: Vector3 = NavigationServer3D.map_get_closest_point(nav_map, p)
	return proj if proj.distance_to(p) <= 2.0 and not _point_hits_obstacle(proj) else p

func _point_hits_obstacle(p: Vector3) -> bool:
	var query := PhysicsPointQueryParameters3D.new()
	query.position = p + Vector3.UP * 0.5
	query.collision_mask = 0b1
	query.collide_with_areas = false
	return not get_world_3d().direct_space_state.intersect_point(query, 1).is_empty()

## GUIDED: inside the sign's control radius -> read it (and re-route if it
## points elsewhere). Existing decide_exit logic applies afterwards.
func _enter_guided() -> void:
	_sign_state = SignState.GUIDED
	_approach_sign = null
	_read_sign()

## SEEK: pick a random point within EXPLORE_STEP_RADIUS, projected onto the
## navmesh, and walk there. Distance-triggered (no time period) — arrival
## re-triggers via is_navigation_finished() in _decide. No timeout fallback
## (2026-08-14): the agent keeps exploring until it finds a sign.
func _pick_explore_target() -> void:
	var r := SimParams.EXPLORE_STEP_RADIUS
	var nav_map: RID = _nav.get_navigation_map()
	for _tries in range(4):
		var offset := Vector3(_rng.randf_range(-r, r), 0.0, _rng.randf_range(-r, r))
		if offset.length() < 0.5:
			continue  # avoid re-picking the current spot
		var proj: Vector3 = NavigationServer3D.map_get_closest_point(nav_map, global_position + offset)
		if proj.distance_to(global_position) > 0.8:
			_nav.target_position = proj
			return
	# All candidates unreachable this tick; retry next decision tick.

## Nearest sign visible in the view cone (discovery distance), or null.
func _nearest_visible_sign() -> Node3D:
	var eye := global_position + Vector3(0, 1.5, 0)
	var forward := -_model.global_transform.basis.z
	var best: Node3D = null
	var best_d := INF
	for s in get_tree().get_nodes_in_group("evac_signs"):
		if _sign_visible(s, eye, forward):
			var d := global_position.distance_to(s.global_position)
			if d < best_d:
				best = s
				best_d = d
	return best

## GUIDED: read signs within control radius; adopt first target that differs
## from the current exit (compliance 1.0). No sign -> keep current.
## 取消朝向限制(2026-08-15 用户决策):**站在牌的有效范围内即获得出口信息**,不再要求
## 牌落在 60° 视锥内。原判定(视锥)与"站定时朝向冻结"耦合成死锁:行人走到牌下后
## _physics_process 早退不再更新朝向,朝向定在到达那一刻(实测 71°~176°),读牌变成
## 一次性抽签,抽不中就永久静止(实测 16/168)。改为纯距离后,走到牌旁必然读到。
## 发现阶段(_nearest_visible_sign,40m → APPROACH)仍用视锥:那是"远处看见有块牌"的
## 语义,且行人在移动中朝向持续变化、不会冻结,不构成死锁。
## 遮挡未取消:S-tier 仍打 raycast(隔墙读不到),M-tier 照旧按性能开关跳过。
## B9:第一眼跟随开关(env STATION_FIRST_SIGHT,"1"=开;默认关=旧口径)。
static func first_sight_static() -> bool:
	return _first_sight


func _read_sign() -> void:
	if _sign_cooldown > 0.0:
		return
	if not _can_follow_sign():
		return  # 2026-11-28:听牌次数已用完,不再被沿途的牌改派
	# B9(2026-09-07, 用户设定):不服从者 = "第一眼跟随者"——只接受**看到的
	# 第一块牌**指向的出口,此后永不改派(不响应后续任何牌)。与旧口径
	# (完全不读牌 → 35% 人群永续无目标游走 = 残余滞留主体)的区别:他们
	# 现在也有疏散归宿。flag 默认关 = 旧口径逐位不变。
	# 2026-09-14 用户裁决:可读牌多块时以**距离最近**者为准(读牌选择规则
	# 统一为近优先,与 SEEK 发现/APPROACH 逼近同口径),不再按场景顺序取
	# 第一块目标不同的牌——多牌楔形重叠时"顺序第一"会系统性偏向某块牌。
	if not sign_compliant:
		if not first_sight_static() or not target_exit_id.is_empty():
			return
		var eye0 := global_position + Vector3(0, 1.5, 0)
		var best0: Node = null
		var best0_d := INF
		for s in get_tree().get_nodes_in_group("evac_signs"):
			if _sign_readable(s, eye0) and not str(s.target_exit).is_empty():
				var d0 := global_position.distance_to(s.global_position)
				if d0 < best0_d:
					best0_d = d0
					best0 = s
		if best0 != null:
			last_read_sign_id = str(best0.name)
			_apply_exit(str(best0.target_exit))
		return
	var eye := global_position + Vector3(0, 1.5, 0)
	var best: Node = null
	var best_d := INF
	for s in get_tree().get_nodes_in_group("evac_signs"):
		if _sign_readable(s, eye) and not str(s.target_exit).is_empty():
			var d := global_position.distance_to(s.global_position)
			if d < best_d:
				best_d = d
				best = s
	if best != null:
		last_read_sign_id = str(best.name)
		last_sign_read_sim_time = _current_sim_time()
		var new_exit := str(best.target_exit)
		if new_exit != target_exit_id:
			last_read_sign_id = str(best.name)
			_apply_exit(new_exit)

## 读牌可及区(2026-09-10):牌面正前方/正后方双面楔形——距离 <= 可读距离
## (100 x 字高),与板轴夹角 <= 半角(30 度)。悬挂导向牌双面可读。
## 2026-11-28:圆形覆盖半径 > 0 时改为"以牌为圆心、半径内可读",不分朝向。
func _in_read_zone(s: Node) -> bool:
	var to_p: Vector3 = global_position - s.global_position
	to_p.y = 0.0
	if _coverage_radius > 0.0:
		return to_p.length() <= _coverage_radius
	if to_p.length() > SimParams.SIGN_READ_DISTANCE:
		return false
	var axis: Vector3 = -s.global_transform.basis.z
	axis.y = 0.0
	axis = axis.normalized()
	if to_p.length() < 0.01:
		return true
	return absf(axis.dot(to_p.normalized())) >= cos(deg_to_rad(SimParams.SIGN_READ_HALF_ANGLE))

## 读牌可达性:可读区内 + 视线不被墙挡住(不看朝向)。见 _read_sign 注释。
func _sign_readable(s: Node, eye: Vector3) -> bool:
	if not _in_read_zone(s):
		return false
	if _tier == "m" and not SimParams.M_TIER_OCCLUSION_RAYCAST:
		return true  # M-tier 性能开关:跳过 raycast(与 _sign_visible 同口径)
	return s.has_clear_line_of_sight(eye)

## RP6(2026-09-28): 目标出口中途关闭(仅 --exit-closure 启用才会被调用)。
## 清排队态、弃目标、回 SEEK——走正常找牌管线选一个仍开着的出口。
## forced(central dispatch)行人不动,归 dispatcher 管(RP6 臂不用它)。
func on_exit_closed() -> void:
	is_queued = false
	if forced:
		return
	_sign_state = SignState.SEEK
	target_exit_id = ""
	target_is_fallback = false
	_approach_sign = null
	_nav.target_position = global_position

## 出口目标点:在出口采样域(exit_sample_rect,构建时裁剪为 区域脚印 ∩
## 地板内缩,保证全可达,2026-10-18 用户裁决)内取随机点并投影回 navmesh;
## 无该元数据时沿门线段散布兜底。采样随机数 = 无状态哈希链
## (episode_seed/ped_id/改派序号/exit_id),与调用顺序无关,同种子复现
## (2026-10-18 用户要求);投影 >2m 的样本重采样,仍失败兜底 marker
## 投影点——绝不把裸点设成导航目标(裸点 = 不可达 = 直奔退化)。
func _exit_random_point(m: Marker3D) -> Vector3:
	_retarget_i += 1
	# 种子取"当前活动"episode 种子(reset(p_seed) 只重播种 _rng,不动导出值;
	# 动态读 _rng.seed 使采样随 episode 种子变化),取不到回退出生时快照。
	var es := _episode_seed
	var cm := get_parent()
	if cm is CrowdManager and cm.get("_rng") != null:
		es = (cm.get("_rng") as RandomNumberGenerator).seed
	var rng := RandomNumberGenerator.new()
	rng.seed = hash("%d/%d/%d/%s" % [es, ped_id, _retarget_i,
			str(m.get_meta("exit_id", ""))])
	for k in range(5):
		var p := _exit_sample_point(m, rng)
		var proj := _navmesh_projected(p)
		# 投影可能把点带出吸收区(≤2 m 漂移)——走过去 nav_finished
		# 却不满足入队判定 = 永久冻结(无头 14 人残留根因)。采样点
		# 必须仍在 exit_zone_rect 内才接受;全败回退 marker 投影点。
		var ok_zone := not m.has_meta("exit_zone_rect")
		if not ok_zone:
			ok_zone = (m.get_meta("exit_zone_rect") as Rect2).has_point(Vector2(proj.x, proj.z))
		if proj.distance_to(p) <= 2.0 and ok_zone:
			return proj
	return _navmesh_projected(m.global_position)

func _exit_sample_point(m: Marker3D, rng: RandomNumberGenerator) -> Vector3:
	if m.has_meta("exit_sample_rect"):
		var r: Rect2 = m.get_meta("exit_sample_rect")
		return Vector3(rng.randf_range(r.position.x, r.end.x),
				m.global_position.y,
				rng.randf_range(r.position.y, r.end.y))
	var w := float(m.get_meta("exit_width", SimParams.EXIT_WIDTH_DEFAULT))
	var along_x := str(m.get_meta("exit_axis", "x")) == "x"
	var off := rng.randf_range(-w * 0.5, w * 0.5)
	return m.global_position + (Vector3(off, 0, 0) if along_x else Vector3(0, 0, off))

func _apply_exit(new_exit: String) -> void:
	for m in get_tree().get_nodes_in_group("exit_zones"):
		if m.get_meta("exit_id") == new_exit:
			last_sign_read_sim_time = _current_sim_time()
			if new_exit != target_exit_id:
				last_destination_change_sim_time = last_sign_read_sim_time
				sign_guidance_count += 1  # 每按牌指向换一次出口计一次听牌(含第一次)
			set_exit_target(new_exit, _exit_random_point(m))
			target_is_fallback = false  # 读牌获知,覆盖任何兜底标记(R7 口径)
			_sign_cooldown = _read_cooldown_seconds
			return

func _resolve_read_cooldown() -> float:
	var override := OS.get_environment("STATION_SIGN_READ_COOLDOWN")
	return clampf(override.to_float(), 0.0, 600.0) if override.is_valid_float() else SimParams.SIGN_READ_COOLDOWN


func _current_sim_time() -> float:
	var controller := get_tree().get_first_node_in_group("episode_controller")
	return float(controller.get("_sim_time")) if controller != null else -1.0


## 还能不能再听牌:未达上限即可;已达上限但当前没有出口目标的人仍可听——
## 上限治的是"在多个出口间来回改派",不是让人无目标游走。<= 0 = 不限。
func _can_follow_sign() -> bool:
	return _max_guidance <= 0 or sign_guidance_count < _max_guidance \
		or target_exit_id.is_empty()

func _decision_interval() -> float:
	return SimParams.DECISION_INTERVAL_M if _tier == "m" else SimParams.DECISION_INTERVAL

## M-tier skips the occlusion raycast (perf): pure view-cone visibility.
func _sign_visible(s: Node, eye: Vector3, forward: Vector3) -> bool:
	if _tier == "m" and not SimParams.M_TIER_OCCLUSION_RAYCAST:
		return s.is_in_view_cone(eye, forward)
	return s.is_visible_from(eye, forward)

## Deterministic sign decision: adopt the first visible sign whose target differs
## from the current one, else keep current. Compliance is now 1.0 (COMPLIANCE_PROB
## removed per user decision 2026-08-10) — seeing a differing sign always adopts.
static func decide_exit(current_exit: String, visible_targets: Array) -> String:
	for t in visible_targets:
		if t != current_exit:
			return t
	return current_exit


static func _cross_track(p: Vector3, a: Vector3, b: Vector3) -> float:
	var ab := b - a
	var l2 := ab.length_squared()
	if l2 < 0.0001:
		return p.distance_to(a)
	var t := clampf((p - a).dot(ab) / l2, 0.0, 1.0)
	return p.distance_to(a + ab * t)
