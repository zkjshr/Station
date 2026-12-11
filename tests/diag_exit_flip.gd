extends SceneTree
## 只读诊断(不进 run_all.sh):统计 target_exit 改道次数与疏散数。
## 用法: godot --headless --path . --script tests/diag_exit_flip.gd -- --seeds 1,2,3
## 目的:量化"取消读牌朝向限制"后的振荡代价——读牌机会变多 → 30m 内多块指向不同
## 出口的牌都可读 → decide_exit 取遍历序第一块不同的 → 来回改道,疏散效率下降。
## time_scale 固定 1.0:放大 delta 会改变每帧位移与决策比例,污染改道计数。

const RUN_UNTIL := 180.0

func _initialize() -> void:
	Engine.time_scale = 1.0
	var seeds: Array = [12345]
	var args := OS.get_cmdline_user_args()
	for i in args.size():
		if args[i] == "--seeds" and i + 1 < args.size():
			seeds = []
			for s in args[i + 1].split(","):
				seeds.append(int(s))
	var scene: Node = load("res://stages/station/station_train.tscn").instantiate()
	root.add_child(scene)
	# 等 navmesh 首次同步:map_get_closest_point 在同步前返回 (0,0,0),而 spawn 取样
	# 靠它 —— 抢跑会把整队人堆在原点(实测需 10 帧,2 帧是竞态)。
	var nav_map: RID = root.get_world_3d().navigation_map
	for i in 120:
		await physics_frame
		if NavigationServer3D.map_get_closest_point(nav_map, Vector3(30, 0, 10)).length() > 0.001:
			break
	var mgr: Node = scene.get_node("CrowdManager")
	for sd in seeds:
		await _run_one(mgr, int(sd))
	quit(0)

func _run_one(mgr: Node, sd: int) -> void:
	mgr.reset(sd)
	var flips := {}       # ped -> 改道次数
	var last := {}        # ped -> 上一次的 target_exit_id
	var never := {}       # ped -> 是否从未拿到出口
	var sim := 0.0
	var step := 1.0 / float(Engine.physics_ticks_per_second)  # SceneTree 无 get_physics_process_delta_time
	while sim < RUN_UNTIL:
		await physics_frame
		sim += step
		for c in mgr.get_children():
			if not (c is Pedestrian):
				continue
			var e: String = c.target_exit_id
			if not last.has(c):
				last[c] = e
				flips[c] = 0
			elif last[c] != e:
				last[c] = e
				if not e.is_empty():
					flips[c] = int(flips[c]) + 1
	var vals: Array = []
	var no_exit := 0
	for c in flips:
		vals.append(int(flips[c]))
		if String(last[c]).is_empty():
			no_exit += 1
	vals.sort()
	var total := 0
	for v in vals:
		total += int(v)
	var over20 := 0
	for v in vals:
		if int(v) > 20:
			over20 += 1
	print("seed=%d  t=%.0fs  疏散=%d  在场=%d  跟踪人数=%d" % [
		sd, RUN_UNTIL, mgr.evacuated_count, mgr.alive_count, vals.size()])
	print("  改道次数: 人均=%.1f  中位=%d  最高=%d  >20次=%d 人  从未拿到出口=%d 人" % [
		(float(total) / max(1, vals.size())), (vals[vals.size() / 2] if vals.size() > 0 else 0),
		(vals[-1] if vals.size() > 0 else 0), over20, no_exit])
