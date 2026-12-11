class_name DemoHUD extends CanvasLayer
## Three-arm visual-demo HUD (spec 2026-08-10 §2): policy name + live metrics
## + sn/sq/oracle switch buttons. PROCESS_MODE_ALWAYS: the episode tree is
## paused between decision steps, buttons must stay clickable then.

@export var crowd_manager: CrowdManager
@export var episode_controller: Node  # EpisodeController; reads _sim_time
## headed 演示专用(2026-08-15):burst 布局的 _process 不 trickle 出生,人只在
## reset() 里一次性预填充,而 reset 的唯一调用者是 RPC(训练侧)——headed 空跑场地
## 永远是空的。开启后进场自动撒一批 cohort。默认 false:station_train.tscn 不设此
## 项,训练行为逐字节不变(Python 自己 RPC reset)。
@export var autostart_cohort: bool = false
## headless 下也建 UI。仅测试用;场景里一律不设(训练靠此早退省掉整套 Control 树)。
@export var headless_ui: bool = false

var requested_policy: String = ""

const REFRESH_PERIOD := 0.25  # s wall-clock metric refresh throttle

var _policy_name: String = ""
var _seed: int = -1
var _center: Array = []
var _policy_label: Label
var _info_label: Label
var _metrics_label: Label
var _ops_label: Label
var _refresh_accum := 0.0
## 目的地连线开关(headed 目验,2026-09-14):开 = 每 agent 位置 → 当前导航
## 目的地画一条青色渐隐线,目的地处画黄色小柱。3D 世界节点挂 Station 根。
var _show_dest: bool = false
var _dest_lines: MeshInstance3D
## A* 路径显示(2026-10-18):总开关 + 右侧列表选中过滤(-1 = 全部)。
var _astar_master := false
var _filter_ped: int = -1
var _agent_list: ItemList
var _agent_panel: PanelContainer
var _list_sig: int = -1
## 自动最近出口模式(2026-10-18):出生即朝最近出口,跳过 SEEK 游荡。
var _auto_nearest := false


func _set_wedges_visible(on: bool) -> void:
	for s in get_tree().get_nodes_in_group("evac_signs"):
		s.set_wedges_visible(on)


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	add_to_group("demo_hud")
	if DisplayServer.get_name() == "headless" and not headless_ui:
		return  # 训练:不建 UI(set_info/take_requested 仍可安全调用,_refresh 自带 null 早退)
	if OS.get_environment("STATION_HEADED") == "1":
		_overhead_view()  # 有头采集(2026-09-10):俯视机位 + 保留 HUD,仅不自启
	_build_ui()
	_refresh()
	if autostart_cohort:
		# headless 一律不自启:测试/训练由外部(测试脚本 / Python RPC)驱动 reset,
		# 自启会与之竞争并覆盖种子。同 pedestrian.gd 头顶标签的 headed-only 口径。
		# 双保险(2026-10-18 自动出口"没生效"排查):默认 meta 不依赖按钮
		# toggled 信号——外部工具改脚本时编辑器可能仍挂旧缓存,信号顺序
		# 语义失效;这里对演示场景直写,spawn 侧只认 meta。
		if crowd_manager != null:
			crowd_manager.set_meta("auto_nearest_exit", true)
		_autostart()


## 有头采集目验(2026-09-10):默认进厅即顶视(臂长按厅跨度自适应,跟随厅心锚点),
## V 键一键切回原追尾视角(SpringArm 14m 跟 Player)。只影响 STATION_HEADED=1。
var _cam_anchor: Node3D
var _cam_saved := {}
var _view_overhead := false

func _overhead_view() -> void:
	var cam := get_node_or_null("../OrbitalCamera")
	if cam == null or crowd_manager == null or crowd_manager.station_builder == null:
		return
	var arm: SpringArm3D = cam.get_node("SpringArm")
	var cam3d: Camera3D = arm.get_node("Camera")
	_cam_saved = {"target": cam.target_to_follow, "len": arm.spring_length,
			"rx": arm.rotation.x, "pos": arm.position,
			"proj": cam3d.projection, "size": cam3d.size, "fov": cam3d.fov}
	var half: Vector2 = crowd_manager.station_builder.floor_size * 0.5
	if _cam_anchor == null:
		_cam_anchor = Node3D.new()
		_cam_anchor.name = "OverheadAnchor"
		_cam_anchor.position = Vector3(0, 1.0, 0)
		add_child(_cam_anchor)
	_apply_overhead(cam, max(half.x, half.y) * 2.0)
	_view_overhead = true

func _apply_overhead(cam: Node3D, span: float) -> void:
	var arm: SpringArm3D = cam.get_node("SpringArm")
	cam.target_to_follow = _cam_anchor
	# 正摄影像:严格 nadir(-90 度)+ 正交投影,尺寸按厅长宽与视口纵横比取包络
	arm.rotation.x = -PI / 2
	arm.position = Vector3.ZERO
	arm.spring_length = span * 0.7 + 10.0
	var cam3d: Camera3D = arm.get_node("Camera")
	var aspect: float = 1.78
	var vp := get_viewport()
	if vp != null:
		var vs := vp.get_visible_rect().size
		if vs.y > 0.0:
			aspect = vs.x / vs.y
	var h_span: float = max(half_x(), half_y()) * 2.0 + 8.0
	var v_span: float = min(half_x(), half_y()) * 2.0 + 8.0
	cam3d.projection = Camera3D.PROJECTION_ORTHOGONAL
	cam3d.size = max(v_span, h_span / aspect)

func half_x() -> float:
	return crowd_manager.station_builder.floor_size.x * 0.5 if (
			crowd_manager != null and crowd_manager.station_builder != null) else 40.0

func half_y() -> float:
	return crowd_manager.station_builder.floor_size.y * 0.5 if (
			crowd_manager != null and crowd_manager.station_builder != null) else 15.0

func _toggle_view() -> void:
	var cam := get_node_or_null("../OrbitalCamera")
	if cam == null or _cam_saved.is_empty():
		return
	var arm: SpringArm3D = cam.get_node("SpringArm")
	var cam3d: Camera3D = arm.get_node("Camera")
	if _view_overhead:
		cam.target_to_follow = _cam_saved["target"]
		arm.spring_length = _cam_saved["len"]
		arm.rotation.x = _cam_saved["rx"]
		arm.position = _cam_saved["pos"]
		cam3d.projection = _cam_saved["proj"]
		cam3d.size = _cam_saved["size"]
		cam3d.fov = _cam_saved["fov"]
	elif crowd_manager != null and crowd_manager.station_builder != null:
		var half: Vector2 = crowd_manager.station_builder.floor_size * 0.5
		_apply_overhead(cam, max(half.x, half.y) * 2.0)
	_view_overhead = not _view_overhead
	print("demo_hud: view -> ", "overhead" if _view_overhead else "chase")

func _input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo 			and event.keycode == KEY_V:
		_toggle_view()


## 等 navmesh 首次同步后再撒人:spawn 取样走 NavigationServer3D.map_get_closest_point,
## bake 未同步时会把人投到原点堆叠。两帧即够(与 tests/test_evac_smoke.gd 同口径)。
func _autostart() -> void:
	await get_tree().physics_frame
	await get_tree().physics_frame
	# navmap 就绪门(2026-10-18):iteration<2 时 map_get_closest_point 恒返回
	# 原点,出生全走 ZERO 哨兵 = 裸候选直出(编辑器侧"座椅内出生"根因;
	# 无头 --script 验证时 reset 在 frame60 故未暴露)。
	if crowd_manager != null:
		for i in range(600):
			if NavigationServer3D.map_get_iteration_id(
					crowd_manager.get_world_3d().navigation_map) >= 2:
				break
			await get_tree().physics_frame
	_respawn()


func _respawn() -> void:
	if crowd_manager != null:
		crowd_manager.reset(crowd_manager.seed)
		# 重置后重挂当前策略(本拍未入队;动态臂由 _process 周期接管)
		if _active_policy != "":
			_apply_policy.call_deferred(_active_policy)


func _build_ui() -> void:
	var panel := PanelContainer.new()
	panel.position = Vector2(10, 10)
	add_child(panel)
	var vb := VBoxContainer.new()
	panel.add_child(vb)
	var hb := HBoxContainer.new()
	vb.add_child(hb)
	for spec in [["sn 静态最近", "sn"], ["sq 最短队列", "sq"], ["oracle 全知绕行", "oracle"], ["dispatch 中央调度", "dispatch"]]:
		var key: String = spec[1]  # 循环体内局部拷贝,避免闭包捕获陷阱
		var b := Button.new()
		b.text = spec[0]
		b.pressed.connect(func(): _on_policy_pressed(key))
		hb.add_child(b)
	# 关闭仿真(2026-10-14 用户需求:有头目验模式一键退出)
	var qb := Button.new()
	qb.text = "关闭仿真"
	qb.pressed.connect(func(): get_tree().quit())
	hb.add_child(qb)
	if autostart_cohort:
		# 演示场景专属:重撒同 seed 的 cohort,看一遍完整疏散过程。训练场景不建此钮。
		var rb := Button.new()
		rb.text = "重置人群"
		rb.pressed.connect(_respawn)
		hb.add_child(rb)
	var hb2 := HBoxContainer.new()
	vb.add_child(hb2)
	var tb := Button.new()
	tb.toggle_mode = true
	tb.text = "目的地连线"
	tb.toggled.connect(_set_dest_lines_on)
	hb2.add_child(tb)
	# 可见范围显示开关(2026-09-14 用户裁决:可见范围数值按规范资料口径固定,
	# 开关只控场景中楔形可视化显示与否,不改任何行为参数)。
	var rb2 := Button.new()
	rb2.toggle_mode = true
	rb2.button_pressed = true
	rb2.text = "可见范围显示"
	rb2.toggled.connect(_set_wedges_visible)
	hb2.add_child(rb2)
	# A* 路径总开关(2026-10-18):开 = 右侧出现 agent 列表;未选(«全部»)
	# 显示全体路径,选中某 agent 只显示其 A* 路径。
	var ab := Button.new()
	ab.toggle_mode = true
	ab.text = "A*路径"
	ab.toggled.connect(_set_astar_paths_on)
	hb2.add_child(ab)
	# 自动最近出口(默认仅演示场景开;置 pressed 会发 toggled 信号写 meta,
	# 训练场景缺省 false 不触发,行为逐位不变)。
	var nb := Button.new()
	nb.toggle_mode = true
	nb.text = "自动最近出口"
	nb.toggled.connect(_set_auto_nearest_on)
	# connect 之后再置 pressed:toggled 信号才有监听者,meta 才会写入。
	if autostart_cohort:
		nb.set_pressed_no_signal(false)
		nb.button_pressed = true
	hb2.add_child(nb)
	# 运营模式(2026-10-20):车次时刻表驱动——乘车旅客按检票口条带聚集,
	# 闸机按速率吞吐;疏散按钮触发时全体切回疏散(初始分布=当前非均质)。
	var ob := Button.new()
	ob.toggle_mode = true
	ob.text = "运营模式"
	ob.toggled.connect(_set_ops_mode_on)
	hb2.add_child(ob)
	_ops_label = Label.new()
	_ops_label.add_theme_font_size_override("font_size", 15)
	vb.add_child(_ops_label)
	# 右侧 agent 列表面板(总开关开启时可见)。
	_agent_list = ItemList.new()
	_agent_list.select_mode = ItemList.SELECT_SINGLE
	_agent_list.allow_reselect = true
	_agent_list.custom_minimum_size = Vector2(230, 520)
	_agent_list.item_selected.connect(_on_agent_selected)
	_agent_panel = PanelContainer.new()
	_agent_panel.name = "AgentListPanel"
	_agent_panel.add_child(_agent_list)
	add_child(_agent_panel)
	var vs := get_viewport().get_visible_rect().size
	_agent_panel.position = Vector2(vs.x - 250.0, 10.0)
	_agent_panel.visible = false
	_policy_label = Label.new()
	_policy_label.add_theme_font_size_override("font_size", 22)
	vb.add_child(_policy_label)
	_info_label = Label.new()
	vb.add_child(_info_label)
	_metrics_label = Label.new()
	vb.add_child(_metrics_label)


## Python 经 ui_sync 推入:当前策略名/seed/热点圆心(其余指标本地读)。
func set_info(policy: String, seed: int, center: Array) -> void:
	_policy_name = policy
	_seed = seed
	_center = center
	_refresh()


## 读出并清空切换请求(RPC 每步拉一次)。
func take_requested() -> String:
	var r := requested_policy
	requested_policy = ""
	return r


func _process(delta: float) -> void:
	_refresh_accum += delta
	if _refresh_accum >= REFRESH_PERIOD:
		_refresh_accum = 0.0
		_refresh()
	if _astar_master and _agent_list != null:
		_rebuild_agent_list()
	if _show_dest:
		_rebuild_dest_lines()
	# 本地策略:动态臂(sq/oracle/dispatch)周期重算(交互有头无 Python 轮询,
	# requested_policy 的 RPC 通道保持兼容,两路并存)。
	if _active_policy != "" and _active_policy != "sn":
		_policy_timer += delta
		if _policy_timer >= POLICY_REFRESH:
			_policy_timer = 0.0
			_apply_policy(_active_policy)


## 本地策略应用(2026-09-14):interactive 有头没有 Python RPC 轮询,四个
## 策略按钮原先是"死"的(requested_policy 无人消费)。按下即在本地生效;
## sq/oracle 每 POLICY_REFRESH 秒重算,dispatch 走 CentralDispatcher。
var _active_policy: String = ""
var _policy_timer: float = 0.0
var _dispatcher: CentralDispatcher
const POLICY_REFRESH := 6.0  # s,动态策略重算周期(= 宏窗)

func _on_policy_pressed(key: String) -> void:
	_active_policy = key
	_policy_name = {"sn": "sn 静态最近", "sq": "sq 最短队列",
		"oracle": "oracle 全知绕行", "dispatch": "dispatch 中央调度"}[key]
	if _dispatcher == null:
		_dispatcher = CentralDispatcher.new()
		_dispatcher.crowd_manager = crowd_manager
		add_child(_dispatcher)
	_apply_policy(key)
	_refresh()

func _apply_policy(key: String) -> void:
	if crowd_manager == null or crowd_manager.station_builder == null:
		return
	var signs := get_tree().get_nodes_in_group("evac_signs")
	match key:
		"sn":
			for s in signs:
				(s as EvacSign).set_target_exit(_nearest_exit_id(s))
		"sq":
			var eid := _shortest_queue_exit()
			if eid != "":
				for s in signs:
					(s as EvacSign).set_target_exit(eid)
		"oracle":
			_apply_oracle(signs)
		"dispatch":
			if _dispatcher != null:
				_dispatcher.reassign()

func _nearest_exit_id(node: Node3D) -> String:
	var best_d := INF
	var best := ""
	var exits: Dictionary = crowd_manager.station_builder.exits
	for eid in exits:
		var m: Node3D = exits[eid]
		var d := Vector2(node.global_position.x - m.global_position.x,
				node.global_position.z - m.global_position.z).length()
		if d < best_d:
			best_d = d
			best = eid
	return best

func _shortest_queue_exit() -> String:
	var best_n := INF
	var best_d := INF
	var best := ""
	var exits: Dictionary = crowd_manager.station_builder.exits
	for eid in exits:
		var m: Node3D = exits[eid]
		var n: int = crowd_manager.exit_queues.get(eid, []).size()
		var d := Vector2(m.global_position.x, m.global_position.z).length()
		if n < best_n or (n == best_n and d < best_d):
			best_n = n
			best_d = d
			best = eid
	return best

func _apply_oracle(signs: Array) -> void:
	## 全知绕行(hotspot_policies.OracleDetourPolicy 同语义):热点最近出口
	## 视为过载,覆盖该出口的牌改指最宽的其余出口;圆心公式与 Godot 侧逐位同源。
	var b := crowd_manager.station_builder
	if not b.has_hotspot:
		for s in signs:
			(s as EvacSign).set_target_exit(_nearest_exit_id(s))
		return
	var r: Rect2 = b.hotspot_region
	var cx := r.position.x + fposmod(float(crowd_manager.seed) * 0.61803398875, 1.0) * r.size.x
	var cz := r.position.y + fposmod(float(crowd_manager.seed) * 0.41421356237, 1.0) * r.size.y
	var overloaded := ""
	var old := INF
	var spare := ""
	var spare_w := -1.0
	var exits: Dictionary = b.exits
	for eid in exits:
		var m: Node3D = exits[eid]
		var wd := float(m.get_meta("exit_width", SimParams.EXIT_WIDTH_DEFAULT))
		var dc := Vector2(m.global_position.x - cx, m.global_position.z - cz).length()
		if dc < old:
			old = dc
			overloaded = eid
		if wd > spare_w:
			spare_w = wd
			spare = eid
	for s in signs:
		var ne := _nearest_exit_id(s)
		(s as EvacSign).set_target_exit(spare if ne == overloaded else ne)



## A* 路径总开关(2026-10-18):开 = 右侧 agent 列表可见;«全部» = 显示
## 全体路径,选中某 agent = 只显示其路径。总开关状态写 CrowdManager
## meta("path_debug"),reset 重撒的新 agent 在 _ready 里继承总开关。
func _set_astar_paths_on(on: bool) -> void:
	_astar_master = on
	if crowd_manager != null:
		crowd_manager.set_meta("path_debug", on)
	if _agent_panel != null:
		_agent_panel.visible = on
	if on:
		_list_sig = -1
		_rebuild_agent_list()
	_apply_astar_debug()


func _apply_astar_debug() -> void:
	if crowd_manager == null:
		return
	for c in crowd_manager.get_children():
		if c is Pedestrian and not c.is_queued_for_deletion():
			var nav: NavigationAgent3D = c.get_node_or_null("NavigationAgent3D")
			if nav != null:
				nav.debug_enabled = _astar_master 					and (_filter_ped < 0 or c.ped_id == _filter_ped)


## 右侧 agent 列表:cohort 变化(_total_spawned 变更 = reset/补撒)时重建,
## 选择跨重建保持;选中项已消散则回退 «全部»。
func _rebuild_agent_list() -> void:
	if _agent_list == null or crowd_manager == null:
		return
	var sig: int = crowd_manager._total_spawned
	if sig == _list_sig:
		return
	_list_sig = sig
	var sel := _filter_ped
	var found := false
	_agent_list.clear()
	_agent_list.add_item("«全部»")
	_agent_list.set_item_metadata(0, -1)
	for c in crowd_manager.get_children():
		if c is Pedestrian and not c.is_queued_for_deletion():
			_agent_list.add_item("Ped %d %s" % [c.ped_id, c.target_exit_id])
			var i := _agent_list.item_count - 1
			_agent_list.set_item_metadata(i, c.ped_id)
			if c.ped_id == sel:
				found = true
				_agent_list.select(i)
	if not found:
		_filter_ped = -1
		_agent_list.select(0)
	_apply_astar_debug()


func _on_agent_selected(index: int) -> void:
	var v: Variant = _agent_list.get_item_metadata(index)
	_filter_ped = int(v) if v != null else -1
	_apply_astar_debug()


## 自动最近出口(2026-10-18 用户需求):开 = 出生即朝最近出口移动(复用
## B6 兜底机制,目标经哈希链采样保持可复现),跳过 60 s SEEK 游荡;
## 对已在场无目标者立即补派。
func _set_auto_nearest_on(on: bool) -> void:
	_auto_nearest = on
	if crowd_manager == null:
		return
	crowd_manager.set_meta("auto_nearest_exit", on)
	if on:
		# 运营模式:乘车态整体切疏散(初始分布 = 当前非均质候车分布)。
		if crowd_manager.ops_mode:
			crowd_manager.begin_evac_from_ops()
		for c in crowd_manager.get_children():
			if c is Pedestrian and not c.is_queued_for_deletion() 					and str(c.target_exit_id) == "":
				c._fallback_to_nearest_exit()


## 运营模式开关:开 = TrainDispatch 挂载、按时刻表流式出生乘车旅客;
## 关 = 停时钟,已出生旅客保持当前行为(可再开,或切疏散)。
func _set_ops_mode_on(on: bool) -> void:
	if crowd_manager == null:
		return
	crowd_manager.ops_mode = on


## 目的地连线:位置 → 当前导航目的地(nav target,可能是探索点/楔内点/出口)。
## 每帧重建 ImmediateMesh(1000 人 × 2 顶点,量级可忽略);线沿程渐隐指示方向。
func _set_dest_lines_on(on: bool) -> void:
	_show_dest = on
	if _show_dest and _dest_lines == null:
		_dest_lines = MeshInstance3D.new()
		_dest_lines.name = "DestLines"
		_dest_lines.mesh = ImmediateMesh.new()
		var mat := StandardMaterial3D.new()
		mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		mat.vertex_color_use_as_albedo = true
		mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		_dest_lines.material_override = mat
		var root := get_parent()  # Station 根(3D 世界);HUD 是 CanvasLayer 不能挂 3D
		if root is Node3D:
			root.add_child(_dest_lines)
		else:
			push_error("demo_hud: 父节点非 3D,目的地连线不可用")
			_show_dest = false
	if _dest_lines != null:
		_dest_lines.visible = _show_dest


func _rebuild_dest_lines() -> void:
	if _dest_lines == null or crowd_manager == null:
		return
	var im: ImmediateMesh = _dest_lines.mesh
	im.clear_surfaces()
	im.surface_begin(Mesh.PRIMITIVE_LINES)
	for c in crowd_manager.get_children():
		if not (c is Pedestrian) or c.is_queued_for_deletion():
			continue
		var p: Pedestrian = c
		var a: Vector3 = p.global_position + Vector3(0, 1.2, 0)
		var d: Vector3 = p._nav.target_position
		d.y = 0.3
		# 线色 = 目标出口的标签色(marker meta "exit_color",builder 写入);
		# 无目标(SEEK 游荡)用灰。
		var col := Color(0.55, 0.55, 0.55, 0.5)
		var m: Marker3D = null
		if crowd_manager.station_builder != null:
			m = crowd_manager.station_builder.exits.get(p.target_exit_id)
		if m != null and m.has_meta("exit_color"):
			col = m.get_meta("exit_color")
		im.surface_set_color(Color(col.r, col.g, col.b, 0.75))
		im.surface_add_vertex(a)
		im.surface_set_color(Color(col.r, col.g, col.b, 0.12))
		im.surface_add_vertex(d)
		# 目的点小柱(与目标出口同色,顶视下也清晰)
		im.surface_set_color(Color(col.r, col.g, col.b, 0.9))
		im.surface_add_vertex(d)
		im.surface_set_color(Color(col.r, col.g, col.b, 0.9))
		im.surface_add_vertex(d + Vector3(0, 0.9, 0))
	im.surface_end()


func _refresh() -> void:
	if _policy_label == null or crowd_manager == null:
		return
	_policy_label.text = "策略: %s" % (_policy_name if _policy_name != "" else "—")
	var c := ""
	if _center.size() == 2:
		c = "(%.1f, %.1f)" % [_center[0], _center[1]]
	_info_label.text = "seed: %d  热点: %s  sim_t: %.1fs" % [_seed, c, _sim_time()]
	var total := crowd_manager.evacuated_count + crowd_manager.alive_count
	var ratio := 0.0
	if total > 0:
		ratio = float(crowd_manager.evacuated_count) / float(total)
	var lines := ["疏散: %d/%d (%.1f%%)  存活: %d" % [
		crowd_manager.evacuated_count, total, ratio * 100.0,
		crowd_manager.alive_count]]
	# 逐出口队列(动态遍历实际出口,按 gate 编号序;旧硬编码方位名已废)
	if crowd_manager.station_builder != null:
		var ids: Array = crowd_manager.station_builder.exits.keys()
		ids.sort()
		for eid in ids:
			lines.append("%s 队列: %d" % [eid,
				crowd_manager.exit_queues.get(eid, []).size()])
	_metrics_label.text = "\n".join(lines)
	if _ops_label != null:
		if crowd_manager.ops_mode:
			var s: Dictionary = crowd_manager.ops_stats()
			_ops_label.text = "运营 %s | 聚集车次 %d 检票 %d | 在场 %d 上车 %d 漏车 %d" % [
				s["clock"], s["gather"], s["checkin"], s["alive"], s["boarded"], s["missed"]]
		else:
			_ops_label.text = ""


func _sim_time() -> float:
	if episode_controller != null and "_sim_time" in episode_controller:
		return float(episode_controller._sim_time)
	return 0.0
