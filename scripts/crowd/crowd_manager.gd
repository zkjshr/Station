class_name CrowdManager extends Node3D
## 社会力原型（沙箱实验 2026-11-29）：用 preload 引入。
const SfmAvoidance := preload("res://scripts/crowd/sfm_avoidance.gd")
const HybridAvoidance := preload("res://scripts/crowd/hybrid_avoidance.gd")
## Spawns / recycles / counts pedestrians. Each pedestrian spawns with NO exit
## assigned and seeks a sign first (2026-08-14); counted and freed on door
## absorption. Fixed seed => reproducible experiments.

@export var pedestrian_scene: PackedScene
@export var pedestrian_scene_m: PackedScene  # M5 M-tier (lite) variant
@export var tier: String = "s"  # "s" (full) or "m" (lite, M5)
@export var station_builder: StationBuilder
@export var max_pedestrians: int = 1000
@export var spawn_rate: float = 10.0  # pedestrians per second
@export var seed: int = 12345
## Cap on total pedestrians spawned over the manager's life. -1 = unlimited
## (M1 continuous flow). EpisodeController sets a cohort size so an RL episode
## can end once the cohort has evacuated.
@export var spawn_total: int = -1

## 双模式行人(2026-11-07):有头=骨骼动画(Gobot)、无头=胶囊体(纯碰撞,采集性能)。
## STATION_HEADED=1 时保持场景里配置的 Gobot;否则自动换成胶囊体。
## 逻辑/物理(NavigationAgent3D、RVO2、决策)完全一致,只换视觉表现。
var _capsule_scene: PackedScene

# ---- 运营模式(2026-10-20):车次时刻表驱动的检票口人群事件模型 ----
## ops_mode=true:按 gate_schedule 的车次事件出生乘车旅客——聚集期在所属
## 检票口条带(同号 A/B 两侧随编组联动激活)采样出生,检票期走向闸机按
## 吸收率通过,开车即收尸。spawn_rate/burst/trickle 与 hot 均被旁路。
@export var ops_mode: bool = false
## 旅客量缩放:满员口径 64.6 万/日 → 仿真在场 ≤ max_pedestrians(默认 0.05)。
@export var ops_pax_scale: float = 0.05
## 运营时钟:1 sim 秒 = ops_clock_rate 运营秒(默认 60 → 一天 24 分钟)。
@export var ops_clock_rate: float = 60.0
## 每闸机侧每运营分钟通过人数(检票口多通道口径,2-3 道 ≈ 60/分)。
@export var ops_gate_flow_per_min: float = 60.0
## 单趟演示:填车次号(如 "G7500")则只跑这一趟,配 ops_pax_scale=1.0 看满员
## 950 人的完整生命周期(聚集→检票→上车)。空 = 全日时刻表。
@export var ops_only_train: String = ""
var _dispatch: Node = null
## preload 而非 class_name 引用:无头 --script 模式全局类表未注册。
const _TrainDispatch := preload("res://scripts/crowd/train_dispatch.gd")
var _ops_spawned := {}      # "train@gate" -> 已出生(整数累计)
var _gate_accum := {}       # "闸机名@train" -> 吸收余量
var boarded_count: int = 0
var missed_count: int = 0
var _ops_reap_t: float = 0.0

var evacuated_count: int = 0
var alive_count: int = 0
var evacuated_per_exit: Dictionary = {}  # exit_id -> count (M5 reward/obs)
var exit_queues: Dictionary = {}   # exit_id -> Array[Pedestrian], FIFO join order
var _absorb_accum: Dictionary = {} # exit_id -> float, fractional persons owed
var _join_timer: float = 0.0

# ---- V2 密度网格(2026-08-21) --------------------------------------------------
## 行人的期望速度要按**局部**密度衰减,而宏观观测器只在宏边界(6 s)算一次密度,
## 太粗也太慢。这里维护一个独立的细网格(2.5 m),每 FD_DENSITY_PERIOD 秒刷新一次,
## 供行人查询。用整格计数除以格面积:不做核平滑,因为行人只需要"我这一带多挤"。
var _dens_grid: PackedFloat32Array = PackedFloat32Array()
var _dens_nx: int = 0
var _dens_nz: int = 0
var _dens_ox: float = 0.0
var _dens_oz: float = 0.0
var _dens_timer: float = 0.0

var _rng := RandomNumberGenerator.new()
var _spawn_budget: float = 0.0
# 2026-09-10 用户规格:burst 出生 = hotspot_fraction 圆形热点(极坐标均匀采样)
# + (1-hotspot_fraction) 全场均匀。此前为"方热点 Rect2 加权取样"(65% 挤 8×8 m),
# 与"50% 密集圆形 + 50% 全场均匀"的设计不符,按新规格替换。
var _spawn_circle_active: bool = false
var _spawn_circle_center: Vector2 = Vector2.ZERO
var _spawn_circle_r: float = 10.0
var _spawn_circle_frac: float = 0.5
# 2026-11-28 用户设定(网格热点):出生分量 kind="hot_block" 的当前回合块,按回合
# 种子从热点区网格里取一个紧邻块作为唯一热点区,见 _hot_block_rect。
var _hot_block_seed: int = 0
## 社会力原型（沙箱实验 2026-11-29）：开启时每个物理帧在行人自己的 _physics_process 之前统一积分。
var _sfm: RefCounted = null
var _hyb: RefCounted = null
var _total_spawned: int = 0

# ---- B5-debug(2026-09-06): 滞留缺陷诊断 dump --------------------------------
## flag = 环境变量 STATION_DEBUG_DUMP(非空即开)，默认关 = 行为逐位不变。
## 每 10 s 向 STATION_DEBUG_DUMP_PATH(可含 {pid} 占位符) 追加 JSONL：
## 一行 tick(全场计数) + 每个在室行人一行(pos/target/queued/running/speed)。
## 用途：缺陷立案 2026-09-06-straggler-defect-fix.md 的 P1 取证。
var _dbg_enabled: bool = OS.get_environment("STATION_DEBUG_DUMP") != ""
## 出生路径计数(调试,F1 残留排查;终版:accept=1000/fallback=0/zero=0;无头全疏散 1000/1000)。
var _spawn_stat := {"accept": 0, "fallback": 0, "zero": 0}
var _dbg_path: String = ""
var _dbg_accum: float = 0.0
# B6:入队触碰链窗口(默认 10 = 旧行为;env STATION_QUEUE_CHAIN 可覆盖)
var _chain_tail: int = 10
# B6:门口挤压吸收半径(米;默认 0 = 关;env STATION_DOOR_PRESSURE 可覆盖)
var _door_pressure: float = 0.0

func _ready() -> void:
	_rng.seed = seed
	# 双模式行人:无头(采集)时把 Gobot 换成胶囊体,跳过骨骼/动画开销。
	# 有头(STATION_HEADED=1)保持 Gobot 以便肉眼验证和演示。
	if OS.get_environment("STATION_HEADED") != "1":
		var capsule_path := "res://scenes/pedestrian_capsule.tscn"
		if ResourceLoader.exists(capsule_path):
			_capsule_scene = load(capsule_path)
			if _capsule_scene != null:
				pedestrian_scene = _capsule_scene
				pedestrian_scene_m = _capsule_scene
	if _dbg_enabled:
		_dbg_path = OS.get_environment("STATION_DEBUG_DUMP_PATH").replace(
			"{pid}", str(OS.get_process_id()))
	var chain_ov := OS.get_environment("STATION_QUEUE_CHAIN")
	if chain_ov == "full":
		_chain_tail = -1
	elif chain_ov.is_valid_int():
		_chain_tail = chain_ov.to_int()
	var press_ov := OS.get_environment("STATION_DOOR_PRESSURE")
	if press_ov.is_valid_float():
		_door_pressure = press_ov.to_float()

## 查询某点的局部密度(人/m²)。网格未就绪时返回 0(等价于自由流)。
func density_at(p: Vector3) -> float:
	if _dens_nx <= 0:
		return 0.0
	var ix := int(floor((p.x - _dens_ox) / SimParams.FD_DENSITY_CELL))
	var iz := int(floor((p.z - _dens_oz) / SimParams.FD_DENSITY_CELL))
	if ix < 0 or iz < 0 or ix >= _dens_nx or iz >= _dens_nz:
		return 0.0
	return _dens_grid[iz * _dens_nx + ix]

func _rebuild_density_grid() -> void:
	if station_builder == null:
		return
	var fs: Vector2 = station_builder.floor_size
	var cell := SimParams.FD_DENSITY_CELL
	var nx := int(ceil(fs.x / cell))
	var nz := int(ceil(fs.y / cell))
	if nx <= 0 or nz <= 0:
		return
	if nx != _dens_nx or nz != _dens_nz:
		_dens_nx = nx
		_dens_nz = nz
		_dens_grid.resize(nx * nz)
	_dens_ox = -fs.x * 0.5
	_dens_oz = -fs.y * 0.5
	for i in _dens_grid.size():
		_dens_grid[i] = 0.0
	# 行人是本节点的直接子节点(与 macro_observer._pedestrians 同一口径),
	# 不用分组:分组要在 _ready 里注册,而回合重置时会反复增删,组内容易残留。
	for c in get_children():
		if not (c is Pedestrian) or c.is_queued_for_deletion():
			continue
		var q: Node3D = c
		var ix := int(floor((q.global_position.x - _dens_ox) / cell))
		var iz := int(floor((q.global_position.z - _dens_oz) / cell))
		if ix < 0 or iz < 0 or ix >= nx or iz >= nz:
			continue
		_dens_grid[iz * nx + ix] += 1.0
	var inv_area := 1.0 / (cell * cell)
	for i in _dens_grid.size():
		_dens_grid[i] *= inv_area

func _process(delta: float) -> void:
	if station_builder == null or station_builder.spawn_zones.is_empty():
		return  # builder not finished yet (first frames)
	if ops_mode:
		_ops_process(delta)
		return
	if station_builder.spawn_mode == "burst":
		return  # burst layouts prepopulate in reset(); no trickle arrivals
	_spawn_budget += spawn_rate * delta
	_spawn_budget = minf(_spawn_budget, float(max_pedestrians))
	while _spawn_budget >= 1.0 and alive_count < max_pedestrians and (spawn_total < 0 or _total_spawned < spawn_total):
		_spawn_budget -= 1.0
		_spawn_one()

func _spawn_one() -> void:
	var scene := pedestrian_scene if tier != "m" else pedestrian_scene_m
	if scene == null:
		scene = pedestrian_scene
	var p: Pedestrian = scene.instantiate()
	add_child(p)
	p.global_position = _random_spawn_point()
	p.ped_id = _total_spawned  # 调试面板 ID(2026-08-15):setup 建头顶标签要用,须先赋
	p.setup(_rng, tier)  # 出生即 SEEK 找牌;不再预设最近出口(2026-08-14)
	alive_count += 1
	_total_spawned += 1

var _spawn_hash: Dictionary = {}  # cell(i,j) -> Array[Vector2],出生最小间距的空间哈希

func _spawn_sep() -> float:
	var env_v := OS.get_environment("STATION_SPAWN_MIN_SEP")
	if not env_v.is_empty():
		return clampf(env_v.to_float(), 0.0, 3.0)
	# 密度感知自适应(2026-11-07):5000 人档热点区需容纳 ~0.76·N 人,
	# 固定 1.0 m 间距容量不足(2515 m² 只放 2515 人),重采样全耗尽后
	# fallback 随机堆叠(实测 37.8 人/m²,违反物理)。按"目标人数 ÷ 可用
	# 出生面积"自动收缩间距,下限 0.5 m(人体物理极限 ~4-5 人/m²)。
	var target := spawn_total if spawn_total > 0 else max_pedestrians
	if target > 0 and station_builder != null:
		var domain_area := 0.0
		for z in station_builder.spawn_zones:
			domain_area += z.get_area()
		if domain_area > 1.0:
			# 出生域按热点/全域分流比例折算有效容量(60% 热点 40% 全域,
			# 全域含热点 → 实际人均面积略大于简单均摊,此处取保守下界)
			var required := target / maxf(domain_area, 1.0)
			if required > 1.0:   # 人均不足 1 m² 才收缩
				return clampf(1.0 / sqrt(required), 0.5, 1.0)
	return SimParams.SPAWN_MIN_SEP

func _sep_ok(p: Vector2, sep: float) -> bool:
	var ci := int(floor(p.x / sep))
	var cj := int(floor(p.y / sep))
	for di in range(-1, 2):
		for dj in range(-1, 2):
			for q in _spawn_hash.get(Vector2i(ci + di, cj + dj), []):
				if p.distance_squared_to(q) < sep * sep:
					return false
	return true

func _sep_insert(p: Vector2, sep: float) -> void:
	var key := Vector2i(int(floor(p.x / sep)), int(floor(p.y / sep)))
	if not _spawn_hash.has(key):
		_spawn_hash[key] = []
	_spawn_hash[key].append(p)

## 出生区域采样(2026-11-07 重构,用户语义:热点区 ~60% + 非热点均匀 ~40%):
## 1) 区域决定一次(_pick_spawn_zone),间距重采样环内锁定原区域——旧版每次
##    重掷 0.6 硬币,撞座椅的名额泄漏到全域(实测 60% 设计 → 33% 实际)。
## 2) 热点区采样 = hot_rect 内均匀 + 拒座椅核心;24 连拒降级为"热区环带"
##    (hot_rect 边界 ±1m),仍在热点附近。
## 3) 非热点区采样 = spawn_domain 挖掉 hot_rect(左右两带)内均匀;
##    24 连拒走原环带采样(座椅排间走道,2026-10-18 F1 终版逻辑)。
func _sample_candidate_in_zone(zone) -> Vector3:
	var candidate: Vector3
	if zone is int:
		return _sample_spawn_component(zone)
	if zone == "circle_hot":
		var ang := _rng.randf() * TAU
		var rr := _spawn_circle_r * sqrt(_rng.randf())
		return Vector3(
			_spawn_circle_center.x + cos(ang) * rr, 1.0,
			_spawn_circle_center.y + sin(ang) * rr)
	if zone == "rect_hot" and station_builder.has_meta("hot_rect"):
		var hr: Rect2 = station_builder.get_meta("hot_rect")
		for k in range(24):
			candidate = Vector3(_rng.randf_range(hr.position.x, hr.end.x), 1.0,
					_rng.randf_range(hr.position.y, hr.end.y))
			if not _in_seat_core(candidate):
				break
		return candidate
	if zone == "domain":
		var dom: Rect2 = station_builder.get_meta("spawn_domain") \
				if station_builder.has_meta("spawn_domain") \
				else Rect2(-40, -35, 80, 70)
		var hr: Rect2 = (station_builder.get_meta("hot_rect")
				if station_builder.has_meta("hot_rect") else Rect2())
		# 非热点区 = 域内拒绝 hot_rect(60% 名额已划走,不重复落点)
		for k in range(24):
			candidate = Vector3(_rng.randf_range(dom.position.x, dom.end.x), 1.0,
					_rng.randf_range(dom.position.y, dom.end.y))
			if (not _in_seat_core(candidate) and not (hr.has_area()
					and hr.grow(1.0).has_point(Vector2(candidate.x, candidate.z)))):
				break
		return candidate
	# 兜底:原环带采样(座椅排间走道位)
	return _sample_ring_band()

func _sample_spawn_component(index: int) -> Vector3:
	var components: Array = station_builder.get_meta("spawn_components")
	var component: Dictionary = components[index]
	if component["kind"] == "circle":
		var center: Array = component["center"]
		var angle := _rng.randf() * TAU
		var radius := float(component["radius"]) * sqrt(_rng.randf())
		return Vector3(float(center[0]) + cos(angle) * radius, 1.0,
				float(center[1]) + sin(angle) * radius)
	if component["kind"] == "hot_block":
		# 本回合热点块内均匀(同 rect 分量:拒座椅核心,24 连拒取末次)
		var br: Rect2 = _hot_block_rect(component)
		var in_block := Vector3.ZERO
		for k in range(24):
			in_block = Vector3(_rng.randf_range(br.position.x, br.end.x), 1.0,
					_rng.randf_range(br.position.y, br.end.y))
			if not _in_seat_core(in_block):
				break
		return in_block
	var rect: Array = component["rect"]
	var candidate := Vector3.ZERO
	for k in range(24):
		candidate = Vector3(_rng.randf_range(rect[0], rect[2]), 1.0,
				_rng.randf_range(rect[1], rect[3]))
		if not _in_seat_core(candidate):
			break
	return candidate

func _sample_ring_band() -> Vector3:
	var candidate: Vector3
	# 环带采样(2026-10-18 F1 终版):候车座椅排布紧密,zone(脚印+2m)
	# 几乎被座椅核心完全覆盖(边带落在邻排座椅上),域内拒绝采样接受率
	# ≈0。改为直接采"脚印外 1 m 环带":按边长加权选边、沿边均匀,若仍
	# 命中相邻座椅核心(排间距 <2 m 处)向外步进 0.5 m(≤4 次)。语义 =
	# 旅客站在座椅旁走道位。全部随机走 _rng 播种流,同种子复现。
	var zone: Rect2 = _weighted_spawn_zone()
	var fp := Rect2(zone.position.x + 2.0, zone.position.y + 2.0,
			maxf(zone.size.x - 4.0, 0.1), maxf(zone.size.y - 4.0, 0.1))
	var total := fp.size.x * 2.0 + fp.size.y * 2.0
	var pick := _rng.randf() * total
	var side := 0
	var acc := 0.0
	for i in range(4):
		acc += (fp.size.y if i < 2 else fp.size.x)
		if pick <= acc:
			side = i
			break
	var t := _rng.randf()
	var depth := 1.0
	for step in range(8):
		match side:
			0: candidate = Vector3(fp.position.x - depth, 1.0, fp.position.y + fp.size.y * t)
			1: candidate = Vector3(fp.end.x + depth, 1.0, fp.position.y + fp.size.y * t)
			2: candidate = Vector3(fp.position.x + fp.size.x * t, 1.0, fp.position.y - depth)
			3: candidate = Vector3(fp.position.x + fp.size.x * t, 1.0, fp.end.y + depth)
		if not _in_seat_core(candidate):
			break
		# 同向外推会扎进邻排核心——换边重抽,而不是加深。
		side = _rng.randi() % 4
		t = _rng.randf()
		depth = 1.0
	return candidate

## 单次区域决定:显式分量优先；否则热点(hot_rect/圆形)或全域非热点。
func _pick_spawn_zone():
	if station_builder.has_meta("spawn_components"):
		var components: Array = station_builder.get_meta("spawn_components")
		var pick := _rng.randf()
		var cumulative := 0.0
		for i in range(components.size()):
			cumulative += float(components[i]["weight"])
			if pick <= cumulative:
				return i
		return components.size() - 1
	if _spawn_circle_active:
		return "circle_hot" if _rng.randf() < _spawn_circle_frac else "domain"
	if station_builder.has_meta("hot_rect"):
		return "rect_hot" if _rng.randf() < 0.6 else "domain"
	return "domain"

func _sample_candidate() -> Vector3:
	return _sample_candidate_in_zone(_pick_spawn_zone())


func _random_spawn_point() -> Vector3:
	# 2026-09-10:烘焙生效前 map_get_closest_point 对一切查询恒返回 (0,0,0)
	# (全体堆原点的事故根因)。哨兵:吸附结果为原点时退回原始采样点——采样域
	# 已保证在场地内,宁可站在未吸附位也比 1000 人堆一个点强。
	# 出生最小间距:热点/均匀采样点若与已出生行人过近则重采样,
	# 消除 t=0 重叠刚体的物理弹射。关断(SPAWN_MIN_SEP=0)时逐位走旧路径。
	var sep := _spawn_sep()
	if OS.get_environment("STATION_SPAWN_DEBUG") == "1" and _total_spawned == 0:
		print("[spawn-debug] sep=", sep)
	# F1(2026-10-18 用户裁决):外层重采样环,顶面吸附拒绝。座椅顶面会在 navmesh
	# 上生成不连通的"可行走"孤岛,采样点落在其脚印内时最近点吸附到顶面
	# (y≈0.45),XZ 留在脚印里,再被每帧 y=0 钳制压进实体 = 天生卡在座椅里。
	# 守卫:吸附点 y > 0.1(落在抬升几何上)即拒绝重采样(≤8 次);全部采样
	# 走 _rng 播种流,同种子出生布局逐位复现。环耗尽兜底钳回地面高度。
	var map := get_world_3d().navigation_map
	var fallback := Vector3.ZERO
	# 区域决定一次(2026-11-07):热点/全域在环外掷一次,环内重采样锁定原区域,
	# 修复撞座椅重采样重掷硬币导致热点配额泄漏(60% 设计 → 33% 实际)。
	var zone = _pick_spawn_zone()
	for attempt in range(16):
		var candidate := _sample_candidate_in_zone(zone)
		if sep > 0.0:
			var tries := 0
			while tries < 8 and not _sep_ok(Vector2(candidate.x, candidate.z), sep):
				candidate = _sample_candidate_in_zone(zone)
				tries += 1
		var snapped := NavigationServer3D.map_get_closest_point(map, candidate)
		if snapped == Vector3.ZERO:
			_spawn_stat["zero"] += 1
			# 未同步哨兵:退回采样点但钳制在场内 1 m,绝不放人出墙
			var fs: Vector2 = station_builder.floor_size
			return _clamp_to_spawn_domain(Vector3(
				clampf(candidate.x, -fs.x / 2 + 1.0, fs.x / 2 - 1.0), 1.0,
				clampf(candidate.z, -fs.y / 2 + 1.0, fs.y / 2 - 1.0)))
		var nav_gap := Vector2(snapped.x - candidate.x, snapped.z - candidate.z).length()
		if snapped.y <= 0.35 and nav_gap <= SimParams.SPAWN_NAV_DISTANCE_MAX \
				and _in_spawn_domain(candidate) and not _in_seat_core(candidate):
			candidate.y = 0.0
			_spawn_stat["accept"] += 1
			_sep_insert(Vector2(candidate.x, candidate.z), maxf(sep, 0.5))
			return candidate
		fallback = snapped
	_spawn_stat["fallback"] += 1
	# 兜底(16 连拒 = 环带无网格可站的窄走道):不再接受落点,把点
	# 从所在核心区沿"核心中心→点"方向推出到核心边界外 0.8 m。
	fallback.y = 0.0
	for z in station_builder.spawn_zones:
		if fallback.x > z.position.x + 1.8 and fallback.x < z.end.x - 1.8 and fallback.z > z.position.y + 1.8 and fallback.z < z.end.y - 1.8:
			var c := Vector2(z.get_center().x, z.get_center().y)
			var d := Vector2(fallback.x, fallback.z) - c
			if d.length() < 0.01:
				d = Vector2(1, 0)
			d = d.normalized()
			var half := Vector2(z.size.x, z.size.y) * 0.5
			var dx := maxf(absf(d.x), 0.0001)
			var dy := maxf(absf(d.y), 0.0001)
			var tmin := minf(half.x / dx, half.y / dy) + 0.3
			fallback.x = c.x + d.x * tmin
			fallback.z = c.y + d.y * tmin
			for k in range(6):
				if not _in_seat_core(Vector3(fallback.x, 0.0, fallback.z)):
					break
				var dirs = [Vector2(1, 0), Vector2(-1, 0), Vector2(0, 1), Vector2(0, -1)]
				var moved := false
				for dd in dirs:
					var nx: float = fallback.x + dd.x * (0.5 * (k + 1))
					var nz: float = fallback.z + dd.y * (0.5 * (k + 1))
					if not _in_seat_core(Vector3(nx, 0.0, nz)):
						fallback.x = nx
						fallback.z = nz
						moved = true
						break
				if moved:
					break
			break
	fallback = _clamp_to_spawn_domain(fallback)
	_sep_insert(Vector2(fallback.x, fallback.z), maxf(sep, 0.5))
	return fallback

func _in_spawn_domain(p: Vector3) -> bool:
	if station_builder == null or not station_builder.has_meta("spawn_domain"):
		return true
	var domain: Rect2 = station_builder.get_meta("spawn_domain")
	return domain.has_point(Vector2(p.x, p.z))

func _clamp_to_spawn_domain(p: Vector3) -> Vector3:
	if station_builder != null and station_builder.has_meta("spawn_domain"):
		var domain: Rect2 = station_builder.get_meta("spawn_domain")
		p.x = clampf(p.x, domain.position.x, maxf(domain.position.x, domain.end.x - 0.001))
		p.z = clampf(p.z, domain.position.y, maxf(domain.position.y, domain.end.y - 0.001))
	return p


## 出生点是否落在座椅脚印内(核心区 = 出生带内缩 1.8 m,即真实脚印)。
## navmesh 在座椅脚印上共存两类伪影:顶面孤岛(y>0.1,y 门可挡)与
## 盒底共面"假地面矩形"(y=0,y 门挡不住)——XZ 命中核心即拒绝,
## 两类一并免疫(2026-10-18 F1 修订)。
func _in_seat_core(p: Vector3) -> bool:
	if station_builder == null:
		return false
	if station_builder.has_meta("spawn_shapes"):
		var point := Vector2(p.x, p.z)
		for shape in station_builder.get_meta("spawn_shapes"):
			var r: Rect2 = shape["rect"]
			if not r.has_point(point):
				continue
			for polygon in shape["polygons"]:
				if Geometry2D.is_point_in_polygon(point, polygon):
					return true
		return false
	# 旧场景只有 AABB 脚印;新场景用上面的精确 mesh 投影。
	if station_builder.has_meta("spawn_rects"):
		for r in station_builder.get_meta("spawn_rects"):
			if p.x > r.position.x and p.x < r.end.x and p.z > r.position.y and p.z < r.end.y:
				return true
		return false
	for z in station_builder.spawn_zones:
		if p.x > z.position.x + 1.8 and p.x < z.end.x - 1.8 and p.z > z.position.y + 1.8 and p.z < z.end.y - 1.8:
			return true
	return false


func _weighted_spawn_zone() -> Rect2:
	var weights := station_builder.spawn_zone_weights
	if weights.size() != station_builder.spawn_zones.size():
		return station_builder.spawn_zones[_rng.randi() % station_builder.spawn_zones.size()]
	var total := 0.0
	for w in weights:
		total += w
	var pick := _rng.randf() * total
	for i in station_builder.spawn_zones.size():
		pick -= weights[i]
		if pick <= 0.0:
			return station_builder.spawn_zones[i]
	return station_builder.spawn_zones.back()

## 每回合随机热点圆心(M5 hotspot 工况):p_seed 的算术哈希,逐位可在 Python
## 复现(spec 2026-08-10 §2.2;两无理数常量错相,勿改,Python 端同源)。
func _hotspot_center(p_seed: int) -> Vector2:
	var r := station_builder.hotspot_region
	var cx := r.position.x + fposmod(float(p_seed) * 0.61803398875, 1.0) * r.size.x
	var cz := r.position.y + fposmod(float(p_seed) * 0.41421356237, 1.0) * r.size.y
	return Vector2(cx, cz)

## 2026-11-28 用户设定(网格热点):出生分量 kind="hot_block" —— 热点区(场景
## HotZone 盒的 footprint,或分量自带 rect)按 rows x cols 等分,每回合取其中
## 紧邻的 block_rows x block_cols 块作为唯一人流热点区。行 0 = z 最小(俯视图
## 上方),列 0 = x 最小(左)。块左上角格坐标由回合种子的算术哈希决定(黄金比
## 低差序列:可选位置共 n 个时,种子 0..n 遍历全部位置,长程均匀),不消耗
## _rng 流;Python 端 hot_block_rect() 逐位同源(勿改常数)。
func _hot_block_rect(component: Dictionary) -> Rect2:
	var base: Rect2 = Rect2()
	if component.has("rect"):
		var r: Array = component["rect"]
		base = Rect2(r[0], r[1], r[2] - r[0], r[3] - r[1])
	elif station_builder.has_meta("hot_rect"):
		base = station_builder.get_meta("hot_rect")
	if not base.has_area():
		push_warning("crowd_manager: hot_block 分量无热点区可用,退回出生域")
		base = station_builder.get_meta("spawn_domain") \
				if station_builder.has_meta("spawn_domain") else Rect2(-40, -35, 80, 70)
	var rows: int = maxi(int(component.get("rows", 5)), 1)
	var cols: int = maxi(int(component.get("cols", 3)), 1)
	var brow: int = clampi(int(component.get("block_rows", 2)), 1, rows)
	var bcol: int = clampi(int(component.get("block_cols", 2)), 1, cols)
	var n_pos: int = (rows - brow + 1) * (cols - bcol + 1)
	var idx: int = mini(int(fposmod(float(_hot_block_seed) * 0.61803398875, 1.0)
			* float(n_pos)), n_pos - 1)
	var row0: int = floori(float(idx) / float(cols - bcol + 1))
	var col0: int = idx % (cols - bcol + 1)
	return Rect2(base.position.x + base.size.x * float(col0) / float(cols),
			base.position.y + base.size.y * float(row0) / float(rows),
			base.size.x * float(bcol) / float(cols),
			base.size.y * float(brow) / float(rows))

# ---- 运营模式(2026-10-20):车次事件驱动的出生/吸收/收尸 ----

## 每帧:推进运营时钟,按"聚集期进度比例"补出生各车次旅客。
func _ops_process(delta: float) -> void:
	if _dispatch == null:
		if not get_tree().get_nodes_in_group("interactive_检票闸机").is_empty():
			_dispatch = _TrainDispatch.new()
			_dispatch.clock_rate = ops_clock_rate
			_dispatch.only_train = ops_only_train
			add_child(_dispatch)
			_dispatch.setup()
			_ops_spawned.clear()
			boarded_count = 0
			missed_count = 0
		return
	_dispatch.tick(delta)
	if not _dispatch.trains.is_empty():
		_ops_spawn(delta)


## 到场曲线(2026-10-20 用户裁决:不考虑晚到旅客):全部乘客服从
## 聚集窗内线性到齐——检票开始(T-20 始发/T-10 过路)时刻条带内即
## 停满整趟定员×上座率(16编 ≈ 954 人,A/B 各半 ≈ 477,条带 14×12m
## 每侧 @2人/m² 容 ~336,溢出部分沿条带外缘扩展),检票窗只放行。
func _arrival_frac(t: Dictionary, m: float) -> float:
	var g: float = t["gather"]
	var c: float = t["checkin"]
	if m <= g:
		return 0.0
	if m < c:
		return (m - g) / maxf(1.0, c - g)
	return 1.0


func _ops_spawn(delta: float) -> void:
	var m: float = _dispatch.ops_min
	for t in _dispatch.events_in("gather"):
		var key: String = "%s@%d" % [t["train"], t["gate"]]
		var target: float = maxf(1.0, float(t["pax"]) * ops_pax_scale)
		var due := int(target * _arrival_frac(t, m) - float(_ops_spawned.get(key, 0)))
		if due <= 0:
			continue
		due = mini(due, 3)  # 每车次每帧 ≤3,防压缩时钟瞬时爆量
		for i in range(due):
			if alive_count >= max_pedestrians:
				return
			_spawn_boarding(t)
			_ops_spawned[key] = int(_ops_spawned.get(key, 0)) + 1


## 条带采样出生:横向 lane 中心高斯(σ=3.5),纵向均匀;吸附 navmesh +
## 拒绝障碍(复用 _in_seat_core);落点失败退回条带中心。
func _spawn_boarding(t: Dictionary) -> void:
	var scene := pedestrian_scene if tier != "m" else pedestrian_scene_m
	if scene == null:
		scene = pedestrian_scene
	var side := str(t["ab"])
	if side == "BOTH":
		side = "A" if _rng.randf() < float(t["a_split"]) else "B"
	var strip: Rect2 = _dispatch.strip_for(int(t["gate"]), side)
	var pos := Vector3(strip.get_center().x, 1.0, strip.get_center().y)
	var lateral_x := strip.size.x <= strip.size.y   # 竖条带(东西端):横向=z
	for k in range(8):
		var cand := Vector3(
			_rng.randfn(strip.get_center().x, 3.5) if not lateral_x
					else _rng.randf_range(strip.position.x, strip.end.x), 1.0,
			_rng.randfn(strip.get_center().y, 3.5) if lateral_x
					else _rng.randf_range(strip.position.y, strip.end.y))
		cand.x = clampf(cand.x, strip.position.x, strip.end.x)
		cand.z = clampf(cand.z, strip.position.y, strip.end.y)
		if _in_seat_core(cand):
			continue
		var snapped := NavigationServer3D.map_get_closest_point(
				get_world_3d().navigation_map, cand)
		if snapped != Vector3.ZERO and snapped.y <= 0.35 and not _in_seat_core(snapped):
			pos = snapped
			break
		pos = Vector3(cand.x, 0.0, cand.z)
	var p: Pedestrian = scene.instantiate()
	add_child(p)
	p.global_position = pos
	p.ped_id = _total_spawned
	p.setup(_rng, tier)
	p.begin_boarding(t, side, _dispatch)
	alive_count += 1
	_total_spawned += 1


## 检票中(含赶车半速放行)的车次:其开放侧闸机条 = 吸收区(速率恒为
## flow×时钟压缩)。候选 = 乘车态、本闸机、在条内、已到检票阶段的旅客,
## 按接近度放行。时钟压缩下检票窗的 sim 秒很短,纯按"停止检票即关门"
## 会产生大量来不及走到闸机的漏车(实测 29%)——赶车段按半速率继续放行。
func _ops_absorb(delta: float) -> void:
	if _dispatch == null:
		return
	var rate: float = ops_gate_flow_per_min * float(_dispatch.clock_rate) / 60.0
	for t in _dispatch.events_in("checkin") + _dispatch.events_in("rush"):
		var scale := 1.0 if _dispatch.phase_of(t, _dispatch.ops_min) == "checkin" else 0.5
		var sides := ["A", "B"] if str(t["ab"]) == "BOTH" else [str(t["ab"])]
		for side in sides:
			var ts: Dictionary = _dispatch.turnstile_for(int(t["gate"]), side)
			if ts.is_empty():
				continue
			var r: Rect2 = ts["rect"].grow(0.4)
			var key: String = "%s@%s" % [ts["name"], t["train"]]
			var owed: float = float(_gate_accum.get(key, 0.0)) + rate * scale * delta
			while owed >= 1.0:
				var best: Pedestrian = null
				var best_d := 1e12
				for p in get_children():
					if not (p is Pedestrian) or p.is_queued_for_deletion() \
							or not p.boarding or p.b_ts_name != str(ts["name"]):
						continue
					if _dispatch.ops_min < float(p.b_train.get("checkin", 0.0)):
						continue
					if p.global_position.x < r.position.x or p.global_position.x > r.end.x \
							or p.global_position.z < r.position.y or p.global_position.z > r.end.y:
						continue
					var d: float = p.global_position.distance_to(ts["pos"])
					if d < best_d:
						best_d = d
						best = p
				if best == null:
					break
				owed -= 1.0
				boarded_count += 1
				alive_count -= 1
				best.b_done = "boarded"
				best.queue_free()
			_gate_accum[key] = minf(owed, 2.0)


## 开车仍未通过闸机的乘车旅客 = 漏车,周期收尸。
func _ops_reap_missed() -> void:
	if _dispatch == null:
		return
	for c in get_children():
		if not (c is Pedestrian) or c.is_queued_for_deletion() or not c.boarding:
			continue
		if _dispatch.ops_min >= float(c.b_train.get("dep_min", 0.0)):
			missed_count += 1
			alive_count -= 1
			c.b_done = "missed"
			c.queue_free()


## 疏散触发:全部乘车态切回疏散行为——初始分布 = 当前非均质候车分布。
func begin_evac_from_ops() -> void:
	for c in get_children():
		if c is Pedestrian and c.boarding and not c.is_queued_for_deletion():
			c.stop_boarding()


func ops_clock_label() -> String:
	if _dispatch == null:
		return "--:--"
	return _dispatch.hhmm(_dispatch.ops_min)


func ops_stats() -> Dictionary:
	return {"clock": ops_clock_label(), "alive": alive_count,
			"boarded": boarded_count, "missed": missed_count,
			"gather": _dispatch.events_in("gather").size() if _dispatch else 0,
			"checkin": _dispatch.events_in("checkin").size() if _dispatch else 0}

## 纯可视化:在地板上高亮本回合选中的 hot_block(2×2 块,半透明填充 + 四边亮橙框)。
## 无碰撞、不参与导航,不影响出生采样与随机数流;STATION_HOTSPOT_HIGHLIGHT=0 可关闭。
func _update_hot_block_highlight() -> void:
	var highlight := get_node_or_null("HotBlockHighlight") as Node3D
	var found: Dictionary = {}
	if station_builder != null and station_builder.has_meta("spawn_components"):
		for comp in station_builder.get_meta("spawn_components"):
			if comp.get("kind") == "hot_block":
				found = comp
				break
	if found.is_empty() or OS.get_environment("STATION_HOTSPOT_HIGHLIGHT") == "0":
		if highlight != null:
			highlight.visible = false
		return
	var br := _hot_block_rect(found)
	if highlight == null:
		highlight = Node3D.new()
		highlight.name = "HotBlockHighlight"
		var fill_mat := StandardMaterial3D.new()
		fill_mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		fill_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		fill_mat.albedo_color = Color(1.0, 0.28, 0.08, 0.22)
		var fill := MeshInstance3D.new()
		fill.name = "Fill"
		fill.material_override = fill_mat
		highlight.add_child(fill)
		var edge_mat := StandardMaterial3D.new()
		edge_mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		edge_mat.albedo_color = Color(1.0, 0.45, 0.08, 1.0)
		for edge_name in ["EdgeN", "EdgeS", "EdgeW", "EdgeE"]:
			var edge := MeshInstance3D.new()
			edge.name = edge_name
			edge.material_override = edge_mat
			highlight.add_child(edge)
		add_child(highlight)
	var fill_node := highlight.get_node("Fill") as MeshInstance3D
	var fill_box := BoxMesh.new()
	fill_box.size = Vector3(br.size.x, 0.04, br.size.y)
	fill_node.mesh = fill_box
	fill_node.position = Vector3(br.get_center().x, 0.04, br.get_center().y)
	const T := 0.45
	var n_box := BoxMesh.new()
	n_box.size = Vector3(br.size.x + T, 0.08, T)
	(highlight.get_node("EdgeN") as MeshInstance3D).mesh = n_box
	(highlight.get_node("EdgeN") as MeshInstance3D).position = Vector3(br.get_center().x, 0.06, br.position.y)
	(highlight.get_node("EdgeS") as MeshInstance3D).mesh = n_box
	(highlight.get_node("EdgeS") as MeshInstance3D).position = Vector3(br.get_center().x, 0.06, br.end.y)
	var w_box := BoxMesh.new()
	w_box.size = Vector3(T, 0.08, br.size.y + T)
	(highlight.get_node("EdgeW") as MeshInstance3D).mesh = w_box
	(highlight.get_node("EdgeW") as MeshInstance3D).position = Vector3(br.position.x, 0.06, br.get_center().y)
	(highlight.get_node("EdgeE") as MeshInstance3D).mesh = w_box
	(highlight.get_node("EdgeE") as MeshInstance3D).position = Vector3(br.end.x, 0.06, br.get_center().y)
	highlight.visible = true
	print("[hot-block] seed=%d block_rect=%s" % [_hot_block_seed, br])

func _prepopulate(p_seed: int) -> void:
	if ops_mode:
		return  # 运营模式:人群由车次事件流式出生,不做 t=0 饱和预填
	_spawn_hash.clear()
	_hot_block_seed = p_seed
	_update_hot_block_highlight()
	if SimParams.FD_ENABLED:
		_dens_timer = SimParams.FD_DENSITY_PERIOD
		_rebuild_density_grid()
	if station_builder.has_hotspot:
		_spawn_circle_active = true
		_spawn_circle_center = _hotspot_center(p_seed)
		_spawn_circle_r = station_builder.hotspot_radius
		_spawn_circle_frac = station_builder.hotspot_fraction
	var target := spawn_total if spawn_total > 0 else max_pedestrians
	while _total_spawned < target and alive_count < max_pedestrians:
		_spawn_one()  # t=0 saturated: burst scenario prepopulates the cohort

func _physics_process(delta: float) -> void:
	if station_builder == null or station_builder.spawn_zones.is_empty():
		return
	# 2026-11-29（沙箱实验）：密度网格改在物理帧里按固定步长刷新。原来放在 _process（渲染帧）
	# 里按真实时间刷新，刷新时刻与回合起点的关系每次运行不同，行人查到的密度就会有
	# 帧级差异 —— 这是"关掉避让后仍有毫米级差异"的来源。
	if SimParams.FD_ENABLED:
		_dens_timer -= delta
		if _dens_timer <= 0.0:
			_dens_timer = SimParams.FD_DENSITY_PERIOD
			_rebuild_density_grid()
	_absorb(delta)
	if ops_mode:
		_ops_absorb(delta)
		_ops_reap_t -= delta
		if _ops_reap_t <= 0.0:
			_ops_reap_t = 0.5
			_ops_reap_missed()
	_join_timer -= delta
	if _join_timer <= 0.0:
		_join_timer = SimParams.QUEUE_JOIN_SCAN_PERIOD
		_scan_joins()
	if _dbg_enabled:
		_dbg_accum += delta
		if _dbg_accum >= 10.0:
			_dbg_accum = 0.0
			_dbg_dump_state()
	if HybridAvoidance.ENABLED:
		if _hyb == null:
			_hyb = HybridAvoidance.new()
			_hyb.call("build", self)
		_hyb.call("step", self, delta)
	elif SfmAvoidance.ENABLED:
		if _sfm == null:
			_sfm = SfmAvoidance.new()
			_sfm.call("build", self)
		_sfm.call("step", self, delta)

func _dbg_dump_state() -> void:
	if _dbg_path == "":
		return
	var f := FileAccess.open(_dbg_path, FileAccess.READ_WRITE if FileAccess.file_exists(_dbg_path) else FileAccess.WRITE)
	if f == null:
		return
	f.seek_end()
	var tick := Time.get_ticks_msec() / 1000.0
	f.store_line(JSON.stringify({"ev": "tick", "t": tick, "spawned": _total_spawned,
		"alive": alive_count, "evacuated": evacuated_count}))
	for p in get_children():
		if p is Pedestrian and not p.is_queued_for_deletion():
			f.store_line(JSON.stringify({"ev": "ped", "t": tick, "id": p.ped_id,
				"x": p.global_position.x, "z": p.global_position.z,
				"target": p.target_exit_id, "queued": p.is_queued,
				"running": p.is_running, "speed": p.speed}))
	f.close()

func _exit_width(m: Marker3D) -> float:
	return float(m.get_meta("exit_width", SimParams.EXIT_WIDTH_DEFAULT))

# ---- RP6(2026-09-28): mid-egress exit closure(仅 --exit-closure 启用) ----
## 关门 = exit_width meta 置 0(吸收/观测/reward 全链自动归零,下游 live
## 掩码按 width>0 亦自动正确);同时把目标为该门的行人(含在队者)强制
## 回 SEEK 重找牌。_closed_exits 保存原宽以便 reopen;reset() 恢复全开。
var _closed_exits: Dictionary = {}   # exit_id -> original width

func set_exit_closed(eid: String, closed: bool) -> void:
	for m in get_tree().get_nodes_in_group("exit_zones"):
		if m.get_meta("exit_id") == eid:
			if closed and not _closed_exits.has(eid):
				_closed_exits[eid] = _exit_width(m)
				m.set_meta("exit_width", 0.0)
				_retarget_pedestrians(eid)
			elif not closed and _closed_exits.has(eid):
				m.set_meta("exit_width", _closed_exits[eid])
				_closed_exits.erase(eid)
			return

func _retarget_pedestrians(eid: String) -> void:
	for p in exit_queues.get(eid, []):
		if is_instance_valid(p):
			p.on_exit_closed()
	exit_queues[eid] = []
	for p in get_children():
		if p is Pedestrian and not p.is_queued and p.target_exit_id == eid:
			p.on_exit_closed()

## Rate-limited absorption: each exit drains its FIFO head at
## width × SPECIFIC_FLOW persons/s. Absorption is the ONLY evacuation path.
func _absorb(delta: float) -> void:
	for m in get_tree().get_nodes_in_group("exit_zones"):
		var eid: String = m.get_meta("exit_id")
		var q: Array = exit_queues.get(eid, [])
		# 容量节流器:两种吸收路径(队首 FIFO / 门口挤压)共用同一 owed,
		# 总速率恒为 width × SPECIFIC_FLOW,绝不超设计容量。
		# 2026-10-17:出口可带 exit_absorb_rate 元数据(人/秒)直接定义吸收速率;
		# 未设置时回退 width × SPECIFIC_FLOW。
		var rate := float(m.get_meta("exit_absorb_rate", -1.0))
		if rate < 0.0:
			rate = _exit_width(m) * SimParams.SPECIFIC_FLOW
		var owed: float = _absorb_accum.get(eid, 0.0) + rate * delta
		if q.is_empty():
			# B6(2026-09-06) 门口挤压兜底(flag: STATION_DOOR_PRESSURE,默认 0=关):
			# 队列空但 DOOR_PRESSURE 米内有目标为本出口的行人时,吸收最近者。
			# 治"门袋 RVO 死锁"——拥挤人群在 2 m 入队区外对称互让静止成死锁。
			# 真实对应:被人挤到门口的人直接出门,不需要"正式排队"。
			# B8 修正(2026-09-07):初版漏挂容量节流(每物理帧 1 人 = 最高 60/s,
			# 超设计 ~40x,顺带抽空队列 → 排队读数恒零 → 出口头/inv_acc 崩)。
			# 现走同一 owed 节流:速率恒为设计容量,只是"免排队"。
			if _door_pressure > 0.0 and owed >= 1.0:
				var best: Pedestrian = null
				var best_d := _door_pressure
				for p in get_children():
					if p is Pedestrian and not p.is_queued_for_deletion() \
							and not p.is_queued and p.target_exit_id == eid:
						var dv := Vector2(p.global_position.x - m.global_position.x,
								p.global_position.z - m.global_position.z)
						var dd: float
						if _door_wide_join:
							# 宽门:横向超出门宽的部分 + 纵向超出 1 m 的部分
							var w2 := float(m.get_meta("exit_width", SimParams.EXIT_WIDTH_DEFAULT))
							var ax2 := str(m.get_meta("exit_axis", "x")) == "x"
							var dl2 := absf(dv.x) if ax2 else absf(dv.y)
							var dn2 := absf(dv.y) if ax2 else absf(dv.x)
							dd = maxf(dl2 - w2 * 0.5, 0.0) + maxf(dn2 - 1.0, 0.0)
						else:
							dd = dv.length()
						if dd < best_d:
							best_d = dd
							best = p
				if best != null:
					owed -= 1.0
					_evacuate(best)
			_absorb_accum[eid] = minf(owed, 1.0)  # 空门不囤积容量
			continue
		while owed >= 1.0 and not q.is_empty():
			owed -= 1.0
			var head: Pedestrian = q.pop_front()
			_evacuate(head)
		_absorb_accum[eid] = owed

func _evacuate(p: Pedestrian) -> void:
	evacuated_count += 1
	alive_count -= 1
	evacuated_per_exit[p.target_exit_id] = evacuated_per_exit.get(p.target_exit_id, 0) + 1
	p.queue_free()

## FIFO join scan (QUEUE_JOIN_SCAN_PERIOD cadence).
## 2026-11-07 用户裁决:行人进入出口绿色门区(exit_zone_rect,含 1m 缓冲)即算
## 排队——绿区是单向区,进入者不可能再回到大厅;不再要求 target 匹配与
## 内半侧(高密度下溢出到门外侧的人曾被拒绝入队,790 人卡死门外的教训)。
## 入队时把 target_exit_id 对齐为实际所在出口,吸收/计数按真实出口守恒。
func _scan_joins() -> void:
	# 入队区扩大后(2026-11-29,12 m 带状)不能按场景树序入队——否则 12 m 外的人
	# 会排在门口的人前面、先被放行。每口先收集候选,按"到门的距离,再按 ped_id"
	# 排序后入队:离门近 = 队列靠前,保持物理排队语义;平手用 ped_id 保证确定性。
	var cands := {}
	for p in get_children():
		if not (p is Pedestrian) or p.is_queued_for_deletion() or p.is_queued:
			continue
		for m in get_tree().get_nodes_in_group("exit_zones"):
			var eid: String = m.get_meta("exit_id")
			if _in_door_region(p, m) or _touches_queue(p, eid):
				if not cands.has(eid):
					cands[eid] = []
				var d: float = Vector2(p.global_position.x, p.global_position.z).distance_to(
						Vector2(m.global_position.x, m.global_position.z))
				(cands[eid] as Array).append([d, p.get("ped_id"), p])
				break
	for eid in cands:
		var lst: Array = cands[eid]
		lst.sort_custom(func(a, b): return a[0] < b[0] if a[0] != b[0] else a[1] < b[1])
		if not exit_queues.has(eid):
			exit_queues[eid] = []
		for e in lst:
			var q: Pedestrian = e[2]
			if q.target_exit_id != eid:
				q.target_exit_id = eid   # 从这个口出去,计数按真实出口
			(exit_queues[eid] as Array).append(q)
			q.is_queued = true

# 2026-10-17 复刻虹桥默认开启:门宽数十米时 marker 2 m 半圆只覆盖门线
# 中点,宽门两端永远无法入队(人挤在门口却队列恒空,即吸收停滞)。
# env STATION_DOOR_WIDE_JOIN="0" 可回退旧行为。
var _door_wide_join: bool = OS.get_environment("STATION_DOOR_WIDE_JOIN") != "0"

func _in_door_region(p: Pedestrian, m: Marker3D) -> bool:
	# 2026-11-29 用户裁决:入队区 = 绿区向站厅内延伸 12 m + 门外 2 m(station_builder 存的
	# exit_queue_rect);布局没给 zone/未开新口径时走下面的旧逻辑。
	if m.has_meta("exit_queue_rect"):
		var qr: Rect2 = m.get_meta("exit_queue_rect")
		return qr.has_point(Vector2(p.global_position.x, p.global_position.z))
	if m.has_meta("exit_zone_rect"):
		var r: Rect2 = m.get_meta("exit_zone_rect")
		# 2026-11-07 用户裁决:绿区是单向区,进入(含被挤过门线到外侧)即算排队,
		# 缓冲放大到 2m 覆盖门外聚集带;不再检查内半侧。
		return r.grow(2.0).has_point(Vector2(p.global_position.x, p.global_position.z))
	var d := Vector2(p.global_position.x - m.global_position.x,
	                 p.global_position.z - m.global_position.z)
	# 无绿区矩形的出口:门线段 ± 半径(2026-10-17 宽门口径),内外侧都算——
	# 同上,单向区语义下不拒绝外侧。
	var w := float(m.get_meta("exit_width", SimParams.EXIT_WIDTH_DEFAULT))
	var along_x := str(m.get_meta("exit_axis", "x")) == "x"
	var dl := absf(d.x) if along_x else absf(d.y)
	var dn := absf(d.y) if along_x else absf(d.x)
	return dl <= w * 0.5 + 0.5 and dn <= SimParams.DOOR_REGION_RADIUS

# ponytail: contact chaining checks only the queue TAIL (last 10) — congestion
# grows outward from the tail, so this covers the spill; upgrade to a full
# O(n·q) scan or spatial hash only if profiling ever bites.
func _touches_queue(p: Pedestrian, eid: String) -> bool:
	var q: Array = exit_queues.get(eid, [])
	# B6(2026-09-06):触碰链窗口默认尾 10;env STATION_QUEUE_CHAIN="full"
	# 或正整数可放大/放开(实测长队+门口 2 m 区外的站立者会漏入队,
	# 2026-09-06-straggler-defect-fix.md 的 14 人 west 站立群)。
	var from: int = 0 if _chain_tail <= 0 else maxi(0, q.size() - _chain_tail)
	for i in range(from, q.size()):
		var o: Pedestrian = q[i]
		if not is_instance_valid(o) or o.is_queued_for_deletion():
			continue
		if Vector2(p.global_position.x, p.global_position.z).distance_to(
				Vector2(o.global_position.x, o.global_position.z)) <= SimParams.QUEUE_CONTACT_RADIUS:
			return true
	return false

## Reset for a fresh RL episode: clear pedestrians and counters, reseed.
## Pedestrian nodes are freed via queue_free (end of frame); counts are zeroed
## immediately so episode bookkeeping is correct on the same call.
func reset(p_seed: int) -> void:
	for c in get_children():
		if c is Pedestrian:
			c.queue_free()
	# RP6:新 episode 全开(恢复被关门的原宽,再清账本)
	for eid in _closed_exits.keys():
		set_exit_closed(str(eid), false)
	evacuated_count = 0
	alive_count = 0
	_spawn_circle_active = false
	evacuated_per_exit.clear()
	_total_spawned = 0
	_spawn_budget = 0.0
	_rng.seed = p_seed
	exit_queues.clear()
	_absorb_accum.clear()
	_join_timer = 0.0
	if station_builder != null and station_builder.spawn_mode == "burst":
		# 先把 effective spawn zones 设好(background/圆形配置),再判挂起——
		# 否则挂起路径下 spawn_zones 为空,_physics_process 的空检查会永远
		# 挡住补跑。
		if station_builder.has_hotspot:
			# 2026-09-10 规格:圆形热点(极坐标均匀)+ 全场均匀,见成员变量注释。
			_spawn_circle_active = true
			_spawn_circle_center = _hotspot_center(p_seed)
			_spawn_circle_r = station_builder.hotspot_radius
			_spawn_circle_frac = station_builder.hotspot_fraction
			station_builder.spawn_zones = [station_builder.background_zone]
			station_builder.spawn_zone_weights = [1.0]
		# G-A 补强(2026-09-10):烘焙同步是异步的,RPC reset 早点到时 map 尚未
		# 同步,哨兵路径会把热点溢出采样原样放到墙外(实测 203 人出界)。强制
		# 同步后再撒人,保证 map_get_closest_point 拿到真 navmesh。
		NavigationServer3D.map_force_update(get_world_3d().navigation_map)
		_prepopulate(p_seed)
