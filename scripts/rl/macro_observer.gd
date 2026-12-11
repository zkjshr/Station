class_name MacroObserver extends Node
## Assembles the zoned macro-state observation vector (spec 6.5 + expansion
## 2026-08-13). Dynamic block (per decision window): per-space density, per-exit
## queue, per-sign content one-hot, per-sign local crowd density, per-exit
## evacuated fraction, evacuated ratio, normalized time, per-exit measured
## throughput (Δevac/window), per-space target-intent distribution, per-space
## mean speed, gate-line flow. Static structure block (cached at setup): per
## sign one row of [x,z, navmesh-dist to each exit, space one-hot, dist to
## every sign, layout-default target]. Layout fixed sorted ids; see spec
## 2026-08-13-obs-feature-expansion.md for offsets.
## density_lo (per-sign local density block) keeps its position so reward_terms /
## per_agent_rewards stay untouched.

var _crowd: CrowdManager
var _builder: StationBuilder  # 场地尺寸来源(observe_cells 网格范围)
var _last_evac_per_exit: Dictionary = {}  # exit_id -> evacuated at last reward_terms call
var _start_queue_per_exit: Dictionary = {}  # exit_id -> queue length at this window's start
var _obs_evac_per_exit: Dictionary = {}  # exit_id -> evacuated at last observe (throughput delta)
var _gate_side: Dictionary = {}  # ped instance_id -> side(-1 platform / +1 hall) at window start
var _static_rows: Array = []  # per-sign static row (cached; layout is fixed)
var _gate_z: float = -10.0
# -- observe_cells() 网格通道(WM 设计 v2 §2.2)-----------------------------------
var _grid: Dictionary = {}                       # {nx, nz, cell, ox, oz};空 = 未建
var _cell_walkable: PackedFloat32Array = PackedFloat32Array()  # 静态,按 iz*nx+ix
var _cell_connect: PackedFloat32Array = PackedFloat32Array()  # 静态,每单元 2 个:[东,北]
var _cells_evac_per_exit: Dictionary = {}        # 本通道独立的吞吐快照,不与 observe() 抢

func setup(crowd: CrowdManager, builder: StationBuilder = null) -> void:
	_crowd = crowd
	_builder = builder

## Node 入树后才可访问 get_tree()(episode_controller.add_child 触发):静态结构
## 行与 gate 线在此构建。布局固定,episode 间不重建。
func _ready() -> void:
	rebind_layout()

func rebind_layout() -> void:
	_static_rows = _build_static_rows()
	_gate_z = _gate_line_z()
	_grid.clear()
	_cell_walkable = PackedFloat32Array()
	_cell_connect = PackedFloat32Array()
	_cells_evac_per_exit.clear()

func obs_size() -> int:
	var ns := _space_ids().size()
	var ne := _exit_ids().size()
	var n_signs := _sign_ids().size()
	var dynamic := ns + ne + n_signs * ne + n_signs + ne + 2 + ne + ns * ne + ns + 2
	return dynamic + n_signs * (2 + ne + ns + n_signs + 1)

## obs 里各块的起始下标。**唯一真源**:偏移量必须由写 obs 的这一侧报出来。
##
## 2026-08-15 实测:RulePolicy 靠 obs_size 反推 n_spaces,在 obs 于 2026-08-13
## 扩展后算出 162(真实值 2),把每牌静态结构块当队列读 —— 那些位在 episode 内是
## 常量,于是 8 块牌每步都选同一出口,最短队列启发式退化成 all_to_one。同一类
## 病史上还出过 density_lo 事故。凡是要按偏移量取 obs 的消费者都读这里。
func obs_offsets() -> Dictionary:
	var ns := _space_ids().size()
	var ne := _exit_ids().size()
	var n_signs := _sign_ids().size()
	return {
		"n_spaces": ns, "n_exits": ne, "n_signs": n_signs,
		"space_density_lo": 0,
		"exit_queue_lo": ns,
		"sign_onehot_lo": ns + ne,
		"sign_density_lo": ns + ne + n_signs * ne,
		"exit_evac_lo": ns + ne + n_signs * ne + n_signs,
		"obs_size": obs_size(),
	}

func observe(sim_time: float) -> Array:
	var exit_ids := _exit_ids()
	var counts := _space_counts()
	var obs: Array = []
	for sid in _space_ids():
		obs.append(counts.get(sid, 0) / maxf(_space_area(sid), 1.0))
	for eid in exit_ids:
		obs.append(float(_queue_length(eid)) / maxf(float(_crowd.max_pedestrians), 1.0))
	var signs := _sign_nodes_sorted()
	for s in signs:  # per-sign content one-hot (当前指向的出口)
		for eid in exit_ids:
			obs.append(1.0 if s.target_exit == eid else 0.0)
	var peds := _pedestrians()
	for s in signs:  # per-sign local density (人/m² within SIGN_VIEW_DISTANCE)
		obs.append(_sign_local_density(s.global_position, peds))
	var total := float(_crowd.evacuated_count + _crowd.alive_count)
	for eid in exit_ids:  # per-exit evacuated fraction (M5 load-balance signal)
		obs.append(float(_crowd.evacuated_per_exit.get(eid, 0)) / maxf(total, 1.0))
	obs.append(_crowd.evacuated_count / maxf(total, 1.0))
	obs.append(sim_time / SimParams.effective_max_episode_time())
	# -- expansion 2026-08-13: dynamic -------------------------------------------------
	for eid in exit_ids:  # measured throughput Δevac per window
		var cur := float(_crowd.evacuated_per_exit.get(eid, 0))
		obs.append((cur - float(_obs_evac_per_exit.get(eid, 0))) / maxf(total, 1.0))
		_obs_evac_per_exit[eid] = cur
	var intents := {}  # sid -> {eid: count}
	var speed_sum := {}  # sid -> Σspeed
	var speed_n := {}  # sid -> count
	for p in peds:
		var sid := Semantics.locate(p.global_position)
		if sid == "":
			continue
		if not intents.has(sid):
			intents[sid] = {}
			speed_sum[sid] = 0.0
			speed_n[sid] = 0
		intents[sid][p.target_exit_id] = intents[sid].get(p.target_exit_id, 0) + 1
		speed_sum[sid] += p.speed
		speed_n[sid] += 1
	var space_ids := _space_ids()
	for sid in space_ids:  # per-space target-intent distribution (ns×ne)
		var d: Dictionary = intents.get(sid, {})
		var n := float(speed_n.get(sid, 0))
		for eid in exit_ids:
			obs.append(float(d.get(eid, 0)) / maxf(n, 1.0))
	for sid in space_ids:  # per-space mean speed
		obs.append(speed_sum.get(sid, 0.0) / maxf(float(speed_n.get(sid, 0)), 1.0))
	var g_fwd := 0.0
	var g_back := 0.0
	for p in peds:  # gate-line crossings (z flips across _gate_z)
		var now := 1.0 if p.global_position.z > _gate_z else -1.0
		var old: float = _gate_side.get(p.get_instance_id(), 0.0)
		if old == -1.0 and now == 1.0:
			g_fwd += 1.0
		elif old == 1.0 and now == -1.0:
			g_back += 1.0
	obs.append(g_fwd / maxf(float(_crowd.max_pedestrians), 1.0))
	obs.append(g_back / maxf(float(_crowd.max_pedestrians), 1.0))
	# -- expansion: static structure block (cached) ----------------------------------
	for row in _static_rows:
		for v in row:
			obs.append(v)
	return obs

# =============================================================================
# 网格状态通道 observe_cells()(WM 设计 v2 §2.2,F2)
#
# 与 observe() 完全独立、互不影响:observe() 的 204 维扁平通道逐字节不变,MAPPO
# 的 model-free 基线 ckpt 因此全部保留。本通道服务世界模型,是**场景通用**的——
# 空间离散化由场地包围盒自动网格化得出,不依赖任何手工划的语义分区。
#
# 返回命名数组的 Dictionary(不是靠偏移量解析的扁平数组)。旧的扁平 obs 因偏移
# 量漂移吃过亏(density_lo 事故),这里用自描述结构。
#
# 单元边长恒定 GRID_CELL_SIZE(米),**绝不缩放**:密度是每单位面积的量,缩放会
# 改变一个像素的物理含义、跨场景不可比。不同场地尺寸 → 不同 nx/nz,由 Python
# 侧向最大画布 padding(加画布掩码通道)。
# =============================================================================

const GRID_CELL_SIZE: float = 5.0  # m,单元边长(固定物理尺度)
## 可通行度用子采样的**连续占比**,不是单元中心的布尔判定:5 m 单元只测中心时,
## 墙内的中心点到 navmesh 最近点也就半个墙厚(~0.2 m),任何 >0.2 m 的容差都会
## 判成可通行 —— 实测整张图 walkable 恒为 1.0,通道零信息量(2026-08-15)。
## 改成每单元 4×4 子采样、容差远小于子采样间距(5/4=1.25 m),得到 [0,1] 的
## 可通行面积占比。这同时修正了密度:密度必须除以**可通行**面积,否则半堵的
## 单元读数只有真实拥挤度的一半。
const _GRID_SUBSAMPLE: int = 4        # 每单元每轴子采样点数
const _GRID_WALKABLE_TOL: float = 0.5  # m,子采样点到 navmesh 最近点的容差

func observe_cells(sim_time: float) -> Dictionary:
	_ensure_grid()
	var exit_ids := _exit_ids()
	var ne := exit_ids.size()
	var nx := int(_grid["nx"])
	var nz := int(_grid["nz"])
	var n_cells := nx * nz
	var cell: float = _grid["cell"]
	var cell_area := cell * cell
	var count := PackedFloat32Array(); count.resize(n_cells)
	var density := PackedFloat32Array(); density.resize(n_cells)
	var speed := PackedFloat32Array(); speed.resize(n_cells)
	var vx := PackedFloat32Array(); vx.resize(n_cells)
	var vz := PackedFloat32Array(); vz.resize(n_cells)
	var intent := PackedFloat32Array(); intent.resize(n_cells * ne)
	for p in _pedestrians():
		var ci := _cell_index(p.global_position)
		if ci < 0:
			continue
		count[ci] += 1.0
		var v: Vector3 = p.last_velocity
		vx[ci] += v.x
		vz[ci] += v.z
		speed[ci] += Vector2(v.x, v.z).length()
		var ei := exit_ids.find(p.target_exit_id)
		if ei >= 0:
			intent[ci * ne + ei] += 1.0
	for ci in range(n_cells):
		var n := count[ci]
		# 除可通行面积:半堵的单元里 10 个人比空旷单元里 10 个人更拥挤。
		# 下限 1 个子采样格,避免 walkable==0 时除零。
		var w := maxf(_cell_walkable[ci], 1.0 / float(_GRID_SUBSAMPLE * _GRID_SUBSAMPLE))
		density[ci] = n / (cell_area * w)
		if n > 0.0:
			vx[ci] /= n
			vz[ci] /= n
			speed[ci] /= n
			for ei in range(ne):
				intent[ci * ne + ei] /= n
	var total := float(_crowd.evacuated_count + _crowd.alive_count)
	var ex_rows: Array = []
	for e in _exit_nodes_sorted():
		var eid: String = e.get_meta("exit_id")
		var cur := float(_crowd.evacuated_per_exit.get(eid, 0))
		var thr := (cur - float(_cells_evac_per_exit.get(eid, 0))) / maxf(total, 1.0)
		_cells_evac_per_exit[eid] = cur
		ex_rows.append([e.global_position.x, e.global_position.z,
			_exit_width(eid),
			float(_queue_length(eid)) / maxf(float(_crowd.max_pedestrians), 1.0),
			cur / maxf(total, 1.0), thr])
	var peds := _pedestrians()
	var sg_rows: Array = []
	var sg_targets: Array = []
	for s in _sign_nodes_sorted():
		sg_rows.append([s.global_position.x, s.global_position.z,
			sin(s.global_rotation.y), cos(s.global_rotation.y),
			_sign_local_density(s.global_position, peds)])
		sg_targets.append(exit_ids.find(s.target_exit))  # ← F1:每块牌的当前动作
	return {
		"grid": _grid,
		"exit_ids": exit_ids,
		"sign_ids": _sign_ids(),
		"density": density, "speed": speed, "vx": vx, "vz": vz,
		"intent": intent,                 # n_cells × ne,行主序(与 exit_ids 同序)
		"walkable": _cell_walkable,       # 静态
		"connect": _cell_connect,        # 静态,每单元 [东,北] 邻接连通度
		"exits": ex_rows,                 # [x, z, width, queue_frac, evac_frac, throughput]
		"signs": sg_rows,                 # [x, z, sin_yaw, cos_yaw, local_density]
		"sign_targets": sg_targets,       # 每块牌当前指向的出口下标(-1 = 未指向)
		"evacuated_ratio": _crowd.evacuated_count / maxf(total, 1.0),
		"time_norm": sim_time / SimParams.effective_max_episode_time(),
	}


## 网格懒构建:navmesh 在 builder.build() 后一个物理帧才对 NavigationServer 可见,
## 故推到首次 observe_cells() 而不是 _ready()。布局固定,只建一次。
func _ensure_grid() -> void:
	if not _grid.is_empty():
		return
	var size := Vector2(80.0, 60.0)
	if _builder != null and _builder.floor_size.length() > 0.0:
		size = _builder.floor_size
	var nx := int(ceil(size.x / GRID_CELL_SIZE))
	var nz := int(ceil(size.y / GRID_CELL_SIZE))
	_grid = {"nx": nx, "nz": nz, "cell": GRID_CELL_SIZE,
		"ox": -size.x * 0.5, "oz": -size.y * 0.5,
		"size_x": size.x, "size_z": size.y}
	_cell_walkable = PackedFloat32Array()
	_cell_walkable.resize(nx * nz)
	var nav_map: RID = _crowd.get_world_3d().navigation_map
	var sub := _GRID_SUBSAMPLE
	var step := GRID_CELL_SIZE / float(sub)
	var per_cell := float(sub * sub)
	for iz in range(nz):
		for ix in range(nx):
			var base := _cell_center(ix, iz) - Vector3(GRID_CELL_SIZE, 0.0, GRID_CELL_SIZE) * 0.5
			var hit := 0.0
			for sz in range(sub):
				for sx in range(sub):
					var q := base + Vector3((float(sx) + 0.5) * step, 0.0,
						(float(sz) + 0.5) * step)
					var near := NavigationServer3D.map_get_closest_point(nav_map, q)
					# 只比水平距离:navmesh 有厚度/高度偏移,y 差会假性放大距离。
					if Vector2(q.x - near.x, q.z - near.z).length() <= _GRID_WALKABLE_TOL:
						hit += 1.0
			_cell_walkable[iz * nx + ix] = hit / per_cell
	_build_cell_connect(nav_map, nx, nz)


## 邻接连通度:对每个单元的东/北两个方向,问"从这个单元中心走到邻居中心,要
## 绕多远"。权重 = 直线距离 / navmesh 路径长度,∈(0,1],不可达为 0。
##
## 为什么不用可通行面积当边权:墙很薄,占的**面积**可以忽略(实测整张图
## walkable 恒 ~0.995),但它切断的是**连通性** —— 两个相邻单元的可通行面积都
## 是满的,人却过不去。面积测不到切口,绕行比能。这才是 R-GCN 要的拓扑。
## 只在建网格时算一次(nx*nz*2 ≈ 768 次寻路),布局不变就不重算。
func _build_cell_connect(nav_map: RID, nx: int, nz: int) -> void:
	_cell_connect = PackedFloat32Array()
	_cell_connect.resize(nx * nz * 2)
	for iz in range(nz):
		for ix in range(nx):
			var a := NavigationServer3D.map_get_closest_point(nav_map, _cell_center(ix, iz))
			for dir in range(2):  # 0 = 东(+x), 1 = 北(+z)
				var jx := ix + (1 if dir == 0 else 0)
				var jz := iz + (0 if dir == 0 else 1)
				if jx >= nx or jz >= nz:
					continue  # 越界留 0
				var b := NavigationServer3D.map_get_closest_point(nav_map, _cell_center(jx, jz))
				var straight := Vector2(b.x - a.x, b.z - a.z).length()
				var path := NavigationServer3D.map_get_path(nav_map, a, b, true)
				var w := 0.0
				if path.size() >= 2 and straight > 1e-3:
					var plen := 0.0
					for i in range(1, path.size()):
						plen += path[i].distance_to(path[i - 1])
					w = clampf(straight / maxf(plen, 1e-3), 0.0, 1.0)
				elif straight <= 1e-3:
					w = 1.0
				_cell_connect[(iz * nx + ix) * 2 + dir] = w

func _cell_center(ix: int, iz: int) -> Vector3:
	var cell: float = _grid["cell"]
	return Vector3(float(_grid["ox"]) + (float(ix) + 0.5) * cell, 0.0,
		float(_grid["oz"]) + (float(iz) + 0.5) * cell)

## 行主序下标 iz*nx+ix;落在场地外返回 -1。
func _cell_index(pos: Vector3) -> int:
	var cell: float = _grid["cell"]
	var ix := int(floor((pos.x - float(_grid["ox"])) / cell))
	var iz := int(floor((pos.z - float(_grid["oz"])) / cell))
	var nx := int(_grid["nx"])
	var nz := int(_grid["nz"])
	if ix < 0 or iz < 0 or ix >= nx or iz >= nz:
		return -1
	return iz * nx + ix

## Reward shaping terms (M5 C-line): imbalance = coefficient of variation of
## per-exit UTILIZATION (actual absorption rate over nominal capacity
## width*specific_flow), not head-count queue CV. util_e = Δevac_e /
## (width_e × SPECIFIC_FLOW × DECISION_PERIOD) over this decision window.
func reward_terms() -> Dictionary:
	var counts := _space_counts()
	var rho_peak := 0.0
	for sid in _space_ids():
		var d: float = counts.get(sid, 0) / maxf(_space_area(sid), 1.0)
		rho_peak = maxf(rho_peak, d)
	var queues := []
	var avail := 0.0
	for eid in _exit_ids():
		var cap_e: float = _exit_width(eid) * SimParams.SPECIFIC_FLOW * SimParams.DECISION_PERIOD
		avail += minf(cap_e, float(_start_queue_per_exit.get(eid, 0)))
	var utils := []
	for eid in _exit_ids():
		queues.append(float(_queue_length(eid)))
		var cap: float = _exit_width(eid) * SimParams.SPECIFIC_FLOW * SimParams.DECISION_PERIOD
		var d_evac: float = float(_crowd.evacuated_per_exit.get(eid, 0) - _last_evac_per_exit.get(eid, 0))
		utils.append(d_evac / maxf(cap, 0.01))
	for eid in _exit_ids():
		_last_evac_per_exit[eid] = _crowd.evacuated_per_exit.get(eid, 0)
	return {"rho_peak": rho_peak, "imbalance": _cv(utils), "queue_lengths": queues, "utils": utils, "avail": avail}

## Reset the per-exit evacuation snapshot on episode reset (episode boundary:
## crowd_manager.evacuated_per_exit is zeroed by crowd reset, so the snapshot
## must zero too or the first step's delta goes negative).
func reset_snapshots() -> void:
	_last_evac_per_exit.clear()
	for eid in _exit_ids():
		_last_evac_per_exit[eid] = 0
	for eid in _exit_ids():
		_start_queue_per_exit[eid] = 0
	_obs_evac_per_exit.clear()
	for eid in _exit_ids():
		_obs_evac_per_exit[eid] = 0
	_cells_evac_per_exit.clear()
	for eid in _exit_ids():
		_cells_evac_per_exit[eid] = 0
	_gate_side.clear()

## Snapshot queue lengths at the start of a decision window; reward_terms reads
## these for the policy-independent capacity baseline (avail). Also records the
## gate-line side of each pedestrian for the window-end crossing count.
func snapshot_step_start() -> void:
	for eid in _exit_ids():
		_start_queue_per_exit[eid] = _queue_length(eid)
	_gate_side.clear()
	for p in _pedestrians():
		_gate_side[p.get_instance_id()] = 1.0 if p.global_position.z > _gate_z else -1.0

func _exit_width(exit_id: String) -> float:
	for m in get_tree().get_nodes_in_group("exit_zones"):
		if m.get_meta("exit_id") == exit_id:
			return float(m.get_meta("exit_width", SimParams.EXIT_WIDTH_DEFAULT))
	return SimParams.EXIT_WIDTH_DEFAULT

static func _cv(xs: Array) -> float:  # std / max(mean, 1)
	if xs.is_empty():
		return 0.0
	var mean := 0.0
	for x in xs:
		mean += x
	mean /= xs.size()
	var var_ := 0.0
	for x in xs:
		var_ += (x - mean) * (x - mean)
	var_ /= xs.size()
	return sqrt(var_) / maxf(mean, 1.0)

func _pedestrians() -> Array:
	var out := []
	for c in _crowd.get_children():
		if c is Pedestrian and not c.is_queued_for_deletion():
			out.append(c)
	return out

func _space_counts() -> Dictionary:
	var counts := {}
	for p in _pedestrians():
		var sid := Semantics.locate(p.global_position)
		if sid != "":
			counts[sid] = counts.get(sid, 0) + 1
	return counts

func _queue_length(exit_id: String) -> int:
	return _crowd.exit_queues.get(exit_id, []).size()

func _space_area(space_id: String) -> float:
	var obj := Semantics.get_object(space_id)
	if obj == null:
		return 1.0
	var poly: PackedVector2Array = obj.properties.get("polygon", PackedVector2Array())
	return absf(_polygon_area(poly))

static func _polygon_area(poly: PackedVector2Array) -> float:
	var a := 0.0
	var n := poly.size()
	for i in n:
		var j := (i + 1) % n
		a += poly[i].x * poly[j].y - poly[j].x * poly[i].y
	return a * 0.5

func _space_ids() -> Array:
	var ids := []
	for obj in Semantics.filter("Space"):
		ids.append(obj.semantic_id)
	ids.sort()
	return ids

func _exit_ids() -> Array:
	var ids := []
	for m in get_tree().get_nodes_in_group("exit_zones"):
		ids.append(m.get_meta("exit_id"))
	ids.sort()
	return ids

func _exit_nodes_sorted() -> Array:
	var exits := get_tree().get_nodes_in_group("exit_zones")
	exits.sort_custom(func(a, b): return String(a.get_meta("exit_id")) < String(b.get_meta("exit_id")))
	return exits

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

func _sign_nodes_sorted() -> Array:
	var signs := get_tree().get_nodes_in_group("evac_signs")
	signs.sort_custom(func(a, b): return String(a.name) < String(b.name))
	return signs

## 牌 sign_pos 的 SIGN_VIEW_DISTANCE 半径(XZ 平面)内行人数 / πR²(人/m²)。
## peds 由 observe 一次性取出,避免每牌重复遍历人群。
func _sign_local_density(sign_pos: Vector3, peds: Array) -> float:
	var r := SimParams.SIGN_VIEW_DISTANCE
	var n := 0
	var sp := Vector2(sign_pos.x, sign_pos.z)
	for p in peds:
		if Vector2(p.global_position.x, p.global_position.z).distance_to(sp) <= r:
			n += 1
	return float(n) / (PI * r * r)

## Static structure block: one row per sign (sorted) with
## [x/100, z/100, navmesh-dist to each exit /100, space one-hot, dist to each
## sign /100, layout-default target index /ne]. Cached at setup; the layout is
## fixed across episodes. Navmesh distance via NavigationServer3D path length.
func _build_static_rows() -> Array:
	var signs := _sign_nodes_sorted()
	var exits := _exit_nodes_sorted()
	var exit_ids := _exit_ids()
	var space_ids := _space_ids()
	var nav_map: RID = _crowd.get_world_3d().navigation_map
	var n := signs.size()
	var pos: Array = []
	for s in signs:
		pos.append(Vector3(s.global_position.x, 0.0, s.global_position.z))
	var rows: Array = []
	for i in range(n):
		var row: Array = []
		var sp: Vector3 = pos[i]
		row.append(clampf(sp.x / 100.0, -1.0, 1.0))
		row.append(clampf(sp.z / 100.0, -1.0, 1.0))
		for e in exits:
			var ep := Vector3(e.global_position.x, 0.0, e.global_position.z)
			row.append(clampf(_path_len(nav_map, sp, ep) / 100.0, 0.0, 1.0))
		var sid := Semantics.locate(sp)
		for s_id in space_ids:
			row.append(1.0 if s_id == sid else 0.0)
		for j in range(n):
			row.append(clampf(sp.distance_to(pos[j]) / 100.0, 0.0, 1.0))
		var def_e: String = signs[i].target_exit  # layout default at setup (RL not applied yet)
		row.append(float(exit_ids.find(def_e)) / maxf(float(exit_ids.size()), 1.0))
		rows.append(row)
	return rows

func _path_len(nav_map: RID, from_pos: Vector3, to_pos: Vector3) -> float:
	var path := NavigationServer3D.map_get_path(nav_map, from_pos, to_pos, true)
	var len := 0.0
	for i in range(path.size() - 1):
		len += path[i].distance_to(path[i + 1])
	return len

## gate 线 z 坐标:优先取 ticket_gates marker(布局驱动),回退 platform 多边形上界。
func _gate_line_z() -> float:
	var gates := get_tree().get_nodes_in_group("ticket_gates")
	if not gates.is_empty():
		return (gates[0] as Node3D).global_position.z
	var p := Semantics.get_object("space_1_platform")
	if p != null:
		var poly: PackedVector2Array = p.properties.get("polygon", PackedVector2Array())
		var z := -INF
		for pt in poly:
			z = maxf(z, pt.y)
		if z > -INF:
			return z
	return -10.0
