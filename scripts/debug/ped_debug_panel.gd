class_name PedDebugPanel extends CanvasLayer
## 调试面板:右侧可折叠角色 ID 列表 + 全部实时属性。纯只读观测,不改任何逻辑。
## 头顶 ID 标签由 Pedestrian.setup 创建(group "ped_debug_label"),F3 在此统一切换。
##
## 门控口径变更(用户决策 2026-08-15):原 spec/plan 要求"只挂 station.tscn、
## station_train.tscn 一律不碰、不加运行时判断",靠场景文件分离做 headed-only。
## 现改为**单场景 + 运行时门控**:面板挂进 station_train.tscn(唯一维护的场景),
## headless(训练)直接早退不建 UI/Timer → 训练零开销;headed 才有界面。
## 勿再按旧约束把本节点从 station_train.tscn 摘除。

const REFRESH_SEC := 0.5

## headless 下也建 UI。仅测试用(headless 跑但要断言行/灰显/搜索),场景里一律不设。
@export var headless_ui: bool = false

var _mgr: CrowdManager
var _rows: Dictionary = {}      # ped_id -> row VBoxContainer
var _panel: PanelContainer
var _title: Label
var _search: LineEdit
var _list: VBoxContainer        # ScrollContainer 内的行容器
var _scroll: ScrollContainer
var _timer: Timer
var _labels_visible := true

func _ready() -> void:
	if DisplayServer.get_name() == "headless" and not headless_ui:
		return  # 训练:不建 UI、不起 Timer,零开销
	if _mgr == null:
		_mgr = get_parent().get_node_or_null("CrowdManager")
	_build_ui()
	_timer = Timer.new()
	_timer.wait_time = REFRESH_SEC
	_timer.timeout.connect(refresh)
	add_child(_timer)
	_timer.start()

## 测试/手动绑定;headed 下 _ready 已自动解析 CrowdManager。
func bind(mgr: CrowdManager) -> void:
	_mgr = mgr

func _build_ui() -> void:
	_panel = PanelContainer.new()
	# 右缘停靠全高、向左伸出 320px(显式锚/偏移;勿用 CENTER_RIGHT preset——它会把
	# left/right 锚都钉到右缘,offset 0→320 导致整个面板推出屏幕右缘,2026-08-15 实证)。
	_panel.anchor_left = 1.0
	_panel.anchor_right = 1.0
	_panel.anchor_top = 0.0
	_panel.anchor_bottom = 1.0
	_panel.offset_left = -320
	_panel.offset_right = 0
	_panel.offset_top = 0
	_panel.offset_bottom = 0
	add_child(_panel)
	var vb := VBoxContainer.new()
	_panel.add_child(vb)
	_title = Label.new()
	_title.text = "Pedestrians"
	vb.add_child(_title)
	_search = LineEdit.new()
	_search.placeholder_text = "输入 ID 回车跳转"
	_search.text_submitted.connect(_on_search_submitted)
	vb.add_child(_search)
	_scroll = ScrollContainer.new()
	_scroll.size_flags_vertical = Control.SIZE_EXPAND_FILL
	vb.add_child(_scroll)
	_list = VBoxContainer.new()
	_list.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_scroll.add_child(_list)

## 0.5s 定时器驱动:同步行、灰显沉底、刷新计数与展开详情。
func refresh() -> void:
	if _mgr == null or _list == null:
		return  # 未绑定,或 headless 早退未建 UI
	var alive := {}
	for c in _mgr.get_children():
		if c is Pedestrian:
			alive[c.ped_id] = c
	# episode reset 探测:某个"已疏散"行的 pid 又活了 → id 复用,清空重建。
	for pid in alive:
		if _rows.has(pid) and _rows[pid].get_meta("evacuated", false):
			_rebuild(alive)
			_apply_label_visibility()
			_update_title(alive.size())
			return
	for pid in alive:
		if not _rows.has(pid):
			_add_row(pid)
	for pid in _rows.keys():
		var row: VBoxContainer = _rows[pid]
		if alive.has(pid):
			if row.get_meta("expanded", false):
				(row.get_child(1) as Label).text = _detail_text(alive[pid])
		elif not row.get_meta("evacuated", false):
			_mark_evacuated(row)
	_apply_label_visibility()  # 连续流后出生行人头顶标签也压到当前 F3 开关态
	_update_title(alive.size())

func _rebuild(alive: Dictionary) -> void:
	for pid in _rows:
		_rows[pid].queue_free()
	_rows.clear()
	for pid in alive:
		_add_row(pid)

func _add_row(pid: int) -> void:
	var row := VBoxContainer.new()
	row.set_meta("pid", pid)
	row.set_meta("evacuated", false)
	row.set_meta("expanded", false)
	var btn := Button.new()
	btn.text = "#%d" % pid
	btn.alignment = HORIZONTAL_ALIGNMENT_LEFT
	btn.pressed.connect(_on_row_pressed.bind(row))
	row.add_child(btn)
	var detail := Label.new()
	detail.visible = false
	detail.add_theme_font_size_override("font_size", 12)
	row.add_child(detail)
	_list.add_child(row)
	_rows[pid] = row

func _on_row_pressed(row: VBoxContainer) -> void:
	if row.get_meta("evacuated", false):
		return
	var expanded: bool = not row.get_meta("expanded", false)
	row.set_meta("expanded", expanded)
	var detail := row.get_child(1) as Label
	detail.visible = expanded

func _mark_evacuated(row: VBoxContainer) -> void:
	row.set_meta("evacuated", true)
	row.set_meta("expanded", false)
	row.modulate = Color(0.5, 0.5, 0.5, 0.7)
	(row.get_child(0) as Button).disabled = true
	(row.get_child(1) as Label).visible = false
	_list.move_child(row, _list.get_child_count() - 1)  # 沉底

func _on_search_submitted(text: String) -> void:
	if not text.is_valid_int():
		return
	var pid := text.to_int()
	if not _rows.has(pid):
		return
	var row: VBoxContainer = _rows[pid]
	_scroll.ensure_control_visible(row)  # 滚动定位
	row.modulate = Color(1, 0.85, 0.4)   # 高亮
	var tw := create_tween()
	tw.tween_interval(0.6)
	var restore := Color(0.5, 0.5, 0.5, 0.7) if row.get_meta("evacuated", false) else Color.WHITE
	tw.tween_property(row, "modulate", restore, 0.4)

func _set_labels_visible(v: bool) -> void:
	_labels_visible = v
	_apply_label_visibility()

func _apply_label_visibility() -> void:
	for l in get_tree().get_nodes_in_group("ped_debug_label"):
		l.visible = _labels_visible

func _unhandled_input(event: InputEvent) -> void:
	if _panel == null:
		return  # headless 早退:无 UI 可切
	if event is InputEventKey and event.pressed and not event.echo:
		if event.keycode == KEY_F3:
			_set_labels_visible(not _labels_visible)
		elif event.keycode == KEY_F4:
			_panel.visible = not _panel.visible

func _update_title(alive_n: int) -> void:
	_title.text = "Pedestrians  %d/%d" % [alive_n, _rows.size()]

func _detail_text(p: Pedestrian) -> String:
	var state: String = ["SEEK", "APPROACH", "GUIDED"][p._sign_state]
	var appr := "null"
	if p._approach_sign != null:
		appr = String(p._approach_sign.name)
	return "state=%s running=%s queued=%s forced=%s\nexit=%s nav_finished=%s\npos=%s speed=%.2f tier=%s\nnav_target=%s approach=%s cooldown=%.2f" % [
		state, p.is_running, p.is_queued, p.forced,
		p.target_exit_id, p._nav.is_navigation_finished(),
		p.global_position, p.speed, p._tier,
		p._nav.target_position, appr, p._sign_cooldown]
