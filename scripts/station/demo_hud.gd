class_name DemoHUD extends CanvasLayer
## Visual-demo HUD: policy name + live metrics + sn/sq/oracle switch buttons.
## PROCESS_MODE_ALWAYS: the episode tree is paused between decision steps,
## buttons must stay clickable then.

@export var crowd_manager: CrowdManager
@export var episode_controller: Node  # EpisodeController; reads _sim_time
## headed 演示专用:开启后进场等待 navmesh 同步并自动预铺一批 cohort。
## 默认 false:训练/采集由 Python RPC reset 驱动,不自动撒人。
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
var _refresh_accum := 0.0
## 目的地连线开关(headed 目验):开 = 每 agent 位置 → 当前导航目的地画一条渐隐线。
var _show_dest: bool = false
var _dest_lines: MeshInstance3D
## A* 路径显示:总开关 + 右侧列表选中过滤(-1 = 全部)。
var _astar_master := false
var _filter_ped: int = -1
var _agent_list: ItemList
var _agent_panel: PanelContainer
var _list_sig: int = -1
## 自动最近出口模式(对照开关,默认关):开 = 出生即朝最近出口,跳过读牌。
var _auto_nearest := false
var _population_spin: SpinBox
var _seed_spin: SpinBox
var _hot_block_option: OptionButton


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	add_to_group("demo_hud")
	if DisplayServer.get_name() == "headless" and not headless_ui:
		return  # 训练:不建 UI(set_info/take_requested 仍可安全调用,_refresh 自带 null 早退)
	_build_ui()
	_refresh()
	if autostart_cohort:
		# 默认走标识牌引导:关闭自动最近出口,应用静态最近(sn)牌指向。
		_active_policy = "sn"
		_policy_name = "sn 静态最近"
		if crowd_manager != null:
			crowd_manager.set_meta("auto_nearest_exit", false)
		_autostart()


## 等 navmesh 首次同步后再撒人:spawn 取样走 NavigationServer3D.map_get_closest_point,
## bake 未同步时会把人投到原点堆叠。
func _autostart() -> void:
	await get_tree().physics_frame
	await get_tree().physics_frame
	if crowd_manager != null:
		for i in range(600):
			if NavigationServer3D.map_get_iteration_id(
					crowd_manager.get_world_3d().navigation_map) >= 2:
				break
			await get_tree().physics_frame
	_respawn()


func _apply_population() -> void:
	if crowd_manager == null or _population_spin == null:
		return
	crowd_manager.max_pedestrians = int(_population_spin.value)
	crowd_manager.spawn_total = int(_population_spin.value)
	crowd_manager.seed = int(_seed_spin.value)
	crowd_manager.hot_block_override = _hot_block_option.selected
	_seed = crowd_manager.seed
	_respawn()

func _respawn() -> void:
	if crowd_manager != null:
		crowd_manager.reset(crowd_manager.seed)
		# 重置后重挂当前策略(本拍未入队;动态策略由 _process 周期接管)
		_apply_policy.call_deferred(_active_policy if _active_policy != "" else "sn")


func _build_ui() -> void:
	var panel := PanelContainer.new()
	panel.position = Vector2(10, 10)
	add_child(panel)
	var vb := VBoxContainer.new()
	panel.add_child(vb)
	var population_row := HBoxContainer.new()
	vb.add_child(population_row)
	var population_label := Label.new()
	population_label.text = "人数"
	population_row.add_child(population_label)
	_population_spin = SpinBox.new()
	_population_spin.min_value = 1
	_population_spin.max_value = 10000
	_population_spin.step = 1
	_population_spin.value = crowd_manager.spawn_total
	population_row.add_child(_population_spin)
	var seed_label := Label.new()
	seed_label.text = " seed"
	population_row.add_child(seed_label)
	_seed_spin = SpinBox.new()
	_seed_spin.min_value = 0
	_seed_spin.max_value = 1000000000
	_seed_spin.step = 1
	_seed_spin.value = crowd_manager.seed
	population_row.add_child(_seed_spin)
	var hot_label := Label.new()
	hot_label.text = " HotZone"
	population_row.add_child(hot_label)
	_hot_block_option = OptionButton.new()
	for index in range(8):
		_hot_block_option.add_item("热点块 %d" % (index + 1), index)
	var initial_block := crowd_manager.hot_block_override
	if initial_block < 0:
		initial_block = mini(int(fposmod(float(crowd_manager.seed) * 0.61803398875, 1.0) * 8.0), 7)
	_hot_block_option.select(initial_block)
	population_row.add_child(_hot_block_option)
	var population_apply := Button.new()
	population_apply.text = "应用人数/热点/种子"
	population_apply.pressed.connect(_apply_population)
	population_row.add_child(population_apply)
	var hb := HBoxContainer.new()
	vb.add_child(hb)
	for spec in [["sn 静态最近", "sn"], ["sq 最短队列", "sq"], ["oracle 全知绕行", "oracle"]]:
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
	# A* 路径总开关:开 = 右侧出现 agent 列表;未选(«全部»)显示全体路径,
	# 选中某 agent 只显示其 A* 路径。
	var ab := Button.new()
	ab.toggle_mode = true
	ab.text = "A*路径"
	ab.toggled.connect(_set_astar_paths_on)
	hb2.add_child(ab)
	# 自动最近出口(对照开关,默认关 = 听牌模式)。
	var nb := Button.new()
	nb.toggle_mode = true
	nb.text = "自动最近出口"
	nb.toggled.connect(_set_auto_nearest_on)
	nb.set_pressed_no_signal(false)
	hb2.add_child(nb)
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
	# 本地策略:动态策略(sq/oracle)周期重算(交互有头无 Python 轮询,
	# requested_policy 的 RPC 通道保持兼容,两路并存)。
	if _active_policy != "" and _active_policy != "sn":
		_policy_timer += delta
		if _policy_timer >= POLICY_REFRESH:
			_policy_timer = 0.0
			_apply_policy(_active_policy)


## 本地策略应用:interactive 有头没有 Python RPC 轮询,按下即在本地生效;
## sq/oracle 每 POLICY_REFRESH 秒重算。
var _active_policy: String = ""
var _policy_timer: float = 0.0
const POLICY_REFRESH := 6.0  # s,动态策略重算周期(= 宏窗)

func _on_policy_pressed(key: String) -> void:
	_active_policy = key
	_policy_name = {"sn": "sn 静态最近", "sq": "sq 最短队列",
		"oracle": "oracle 全知绕行"}[key]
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
	## 全知绕行(hotspot_policies.OracleDetourPolicy 同语义):当前 2×2 热点块中心
	## 最近的出口视为过载,覆盖该出口的牌改指最宽的其余出口。
	var b := crowd_manager.station_builder
	if not b.has_meta("hot_rect"):
		for s in signs:
			(s as EvacSign).set_target_exit(_nearest_exit_id(s))
		return
	var r: Rect2 = b.get_meta("hot_rect")
	var cx := r.position.x + r.size.x * 0.5
	var cz := r.position.y + r.size.y * 0.5
	if crowd_manager.has_meta("spawn_components"):
		for comp in crowd_manager.station_builder.get_meta("spawn_components"):
			if comp.get("kind") == "hot_block":
				var br: Rect2 = crowd_manager._hot_block_rect(comp)
				cx = br.get_center().x
				cz = br.get_center().y
				break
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
		for c in crowd_manager.get_children():
			if c is Pedestrian and not c.is_queued_for_deletion() 					and str(c.target_exit_id) == "":
				c._fallback_to_nearest_exit()


## 目的地连线:位置 → 当前导航目的地(nav target,可能是探索点/牌前点/出口)。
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
	var hot_text: String = "块 %d" % (_hot_block_option.selected + 1) if _hot_block_option != null else ""
	_info_label.text = "seed: %d  热点: %s  sim_t: %.1fs" % [crowd_manager.seed, hot_text, _sim_time()]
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
			lines.append("%s FIFO队列: %d  8m待入队: %d" % [eid,
				crowd_manager.exit_queues.get(eid, []).size(),
				crowd_manager.exit_waiting_count(eid)])
	_metrics_label.text = "\n".join(lines)


func _sim_time() -> float:
	if episode_controller != null and "_sim_time" in episode_controller:
		return float(episode_controller._sim_time)
	return 0.0
