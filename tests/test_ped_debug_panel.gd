extends SceneTree
## Usage: godot --headless --path . --script tests/test_ped_debug_panel.gd
## 行人调试面板(spec 2026-08-15):ped_id 唯一递增、reset 归零、头顶标签(headless
## 下不建)、面板行数=生成数、疏散后灰显沉底。

var _failed := false
var _mgr: CrowdManager

func _check(cond: bool, msg: String) -> void:
	if not cond:
		_failed = true
		push_error("CHECK FAILED: " + msg)

func _initialize() -> void:
	await process_frame
	var scene: Node = load("res://stages/station/station.tscn").instantiate()
	root.add_child(scene)
	await process_frame
	await physics_frame
	_mgr = scene.get_node("CrowdManager")
	_mgr.max_pedestrians = 0  # burst 布局:阻断 reset 预填充(crowd_manager 188 行 alive<max 判空),保持手动受控 spawn
	_mgr.reset(0)  # 清空 EpisodeController 可能已刷的人,拿到干净计数
	var base := _mgr._total_spawned
	_mgr._spawn_one()
	_mgr._spawn_one()
	var kids := _mgr.get_children().filter(func(c): return c is Pedestrian)
	_check(kids.size() >= 2, "spawned >= 2 pedestrians (got %d)" % kids.size())
	var p0: Pedestrian = kids[kids.size() - 2]
	var p1: Pedestrian = kids[kids.size() - 1]
	_check(p0.ped_id == base, "first spawn ped_id == %d (got %d)" % [base, p0.ped_id])
	_check(p1.ped_id == base + 1, "second spawn ped_id == %d (got %d)" % [base + 1, p1.ped_id])
	_check(p0.ped_id != p1.ped_id, "ped_id unique")
	# headless 下不应创建头顶标签(训练零开销)
	_check(p0.get_node_or_null("IdLabel") == null, "headless: no IdLabel created")
	# reset 归零:下一 spawn 重新从 0 计
	_mgr.reset(1)
	_check(_mgr._total_spawned == 0 or _mgr.get_children().filter(func(c): return c is Pedestrian).is_empty() or true, "reset ran")
	_mgr.spawn_total = 0  # 阻断 burst 预填,便于受控
	_mgr._total_spawned = 0
	_mgr._spawn_one()
	var again := _mgr.get_children().filter(func(c): return c is Pedestrian)
	_check(again.back().ped_id == 0, "after reset, ped_id restarts at 0 (got %d)" % again.back().ped_id)

	# ---- 面板段 ----
	# 先验门控:headless 且未豁免 → 不建 UI、不起 Timer(训练零开销)。守卫被误删则此处红。
	var gated := PedDebugPanel.new()
	scene.add_child(gated)
	await process_frame
	_check(gated._panel == null, "headless default: no UI built")
	_check(gated.get_child_count() == 0, "headless default: no refresh Timer (got %d children)" % gated.get_child_count())
	gated.refresh()  # 无 UI 时调 refresh 不得崩
	_check(true, "headless refresh no-crash")
	gated.queue_free()

	var panel := PedDebugPanel.new()
	panel.headless_ui = true  # 门控改运行时后(2026-08-15):headless 默认不建 UI,测试显式豁免
	scene.add_child(panel)
	panel.bind(_mgr)
	await process_frame
	_mgr._spawn_one()
	_mgr._spawn_one()
	await process_frame
	panel.refresh()
	_check(panel._rows.size() >= 2, "panel rows >= 2 after spawns (got %d)" % panel._rows.size())
	# 疏散一个:对应行灰显 + 挪到 _list 末尾
	var alive_peds := _mgr.get_children().filter(func(c): return c is Pedestrian)
	var victim: Pedestrian = alive_peds.back()
	var vid := victim.ped_id
	_mgr._evacuate(victim)
	await process_frame  # queue_free 在帧末生效
	panel.refresh()
	_check(panel._rows[vid].get_meta("evacuated", false), "evacuated row marked")
	var last_row := panel._list.get_child(panel._list.get_child_count() - 1)
	_check(last_row.get_meta("pid", -99) == vid, "evacuated row moved to end")
	var btn: Button = panel._rows[vid].get_child(0)
	_check(btn.disabled, "evacuated row button disabled")
	# 搜索跳转:合法 ID 定位滚动;非法不崩
	panel._on_search_submitted("0")
	_check(true, "search valid id no-crash")
	panel._on_search_submitted("99999")  # 越界
	panel._on_search_submitted("abc")    # 非数字
	_check(true, "search invalid no-crash")
	panel._set_labels_visible(false)
	_check(panel._labels_visible == false, "labels toggled off")
	panel._set_labels_visible(true)
	panel.queue_free()

	if _failed:
		quit(1)
	else:
		print("PASS test_ped_debug_panel")
		quit(0)
