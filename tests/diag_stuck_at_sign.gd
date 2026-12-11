extends SceneTree
## 诊断:找出"真的一动不动"的行人(按真实位移筛,不看 nav 状态),逐条拆解读牌判定。
## Usage: /Applications/Godot.app/Contents/MacOS/Godot --headless --path . \
##          --script tests/diag_stuck_at_sign.gd -- --rpc-port 11009
## 只读诊断,不改任何逻辑。

var _sim := 0.0
var _mgr: CrowdManager
var _reported := false
var _pos_hist: Dictionary = {}   # ped_id -> Array[Vector3](每 1 sim-s 一个点)
var _hist_t := 0.0

const RUN_UNTIL := 150.0
const SEED := 12345
const WINDOW := 20        # 位移窗口:最近 20 个采样点(=20 sim-s)
const STILL_EPS := 1.0    # 20s 内净位移 < 1m 视为"一动不动"

func _initialize() -> void:
	# time_scale 必须 1.0:放大 delta 会让每帧位移变大,低速卡死/窄缝挤压被掩盖。
	Engine.time_scale = 1.0
	var scene: Node = load("res://stages/station/station_train.tscn").instantiate()
	root.add_child(scene)
	# 等 NavigationServer 首次同步 —— map_get_closest_point 在同步前返回 (0,0,0),
	# 而 reset() 的 spawn 取样正靠它;抢跑会把整队人堆在原点。
	var nav_map: RID = root.get_world_3d().navigation_map
	var probe := Vector3(30, 0, 10)
	var synced := false
	for i in 120:
		await physics_frame
		var got: Vector3 = NavigationServer3D.map_get_closest_point(nav_map, probe)
		if got.length() > 0.001:
			print("navmesh 同步于第 %d 帧 (探针 %s → %s)" % [i + 1, _v(probe), _v(got)])
			synced = true
			break
	if not synced:
		print("!! navmesh 120 帧内未同步")
	_mgr = scene.get_node("CrowdManager")
	_probe_sign_reachability()
	_mgr.reset(SEED)
	print("tier=%s seed=%d spawned=%d" % [_mgr.tier, SEED, _mgr._total_spawned])
	_check_spawn_spread()

## spawn 是否真的散开(而非全堆原点)
func _check_spawn_spread() -> void:
	var at_origin := 0
	var minx := 1e9
	var maxx := -1e9
	var n := 0
	for c in _mgr.get_children():
		if c is Pedestrian:
			n += 1
			var pos: Vector3 = c.global_position
			if Vector2(pos.x, pos.z).length() < 0.5:
				at_origin += 1
			minx = minf(minx, pos.x)
			maxx = maxf(maxx, pos.x)
	print("spawn 分布检查: %d 人, 原点 0.5m 内=%d, x 范围=[%.1f, %.1f]" % [n, at_origin, minx, maxx])


## 牌位置是否被烘焙成 navmesh 障碍:map_get_closest_point 偏移越大,洞越大。
func _probe_sign_reachability() -> void:
	var nav_map: RID = _mgr.get_world_3d().navigation_map
	print("\n=== 牌位置可达性探针(nav target 就设在这些点上)===")
	for s in _mgr.get_tree().get_nodes_in_group("evac_signs"):
		var want: Vector3 = s.global_position
		var got: Vector3 = NavigationServer3D.map_get_closest_point(nav_map, want)
		var off := Vector2(got.x - want.x, got.z - want.z).length()
		print("  %s 目标=(%.1f,%.1f) navmesh最近可行点=(%.2f,%.2f) 偏移=%.3fm%s" % [
			s.name, want.x, want.z, got.x, got.z, off,
			"  ← 牌被挖成障碍" if off > 0.05 else ""])

func _process(delta: float) -> bool:
	_sim += delta
	if _sim - _hist_t >= 1.0:
		_hist_t = _sim
		_sample_pos()
	if _sim < RUN_UNTIL or _reported:
		return false
	_reported = true
	_report()
	quit(0)
	return true

func _sample_pos() -> void:
	for c in _mgr.get_children():
		if not (c is Pedestrian) or c.is_queued_for_deletion():
			continue
		var p: Pedestrian = c
		if not _pos_hist.has(p.ped_id):
			_pos_hist[p.ped_id] = []
		var arr: Array = _pos_hist[p.ped_id]
		arr.append(p.global_position)
		if arr.size() > WINDOW:
			arr.pop_front()

func _report() -> void:
	var peds: Array = []
	for c in _mgr.get_children():
		if c is Pedestrian and not c.is_queued_for_deletion():
			peds.append(c)
	print("\n=== t=%.0f sim-s alive=%d evacuated=%d ===" % [_sim, _mgr.alive_count, _mgr.evacuated_count])

	# 按真实位移筛"一动不动"者
	var still: Array = []
	var still_queued := 0
	for p in peds:
		var arr: Array = _pos_hist.get(p.ped_id, [])
		if arr.size() < WINDOW:
			continue
		var span := 0.0
		for i in range(1, arr.size()):
			span = maxf(span, (arr[i] as Vector3).distance_to(arr[0]))
		if span < STILL_EPS:
			if p.is_queued:
				still_queued += 1   # 排队站着是正确行为
			else:
				still.append(p)
	print("在场 %d 人 | 最近 %d sim-s 内位移<%.1fm:排队中=%d(正常) / **未排队=%d(异常)**" % [
		peds.size(), WINDOW, STILL_EPS, still_queued, still.size()])

	if still.is_empty():
		print("  未发现非排队的静止者。")
	else:
		var ids: Array = []
		for p in still:
			ids.append("#%d" % p.ped_id)
		print("  异常静止者: %s" % ", ".join(ids))
		for i in mini(4, still.size()):
			_dissect(still[i])

func _dissect(p: Pedestrian) -> void:
	var state: String = ["SEEK", "APPROACH", "GUIDED"][p._sign_state]
	print("\n--- ped #%d state=%s exit=%s queued=%s forced=%s cd=%.2f speed=%.2f" % [
		p.ped_id, state, repr_str(p.target_exit_id), p.is_queued, p.forced,
		p._sign_cooldown, p.speed])
	print("    pos=%s navT=%s d2navT=%.3f nav_finished=%s is_running=%s nav_vel=%s" % [
		_v(p.global_position), _v(p._nav.target_position),
		p.global_position.distance_to(p._nav.target_position),
		p._nav.is_navigation_finished(), p.is_running, _v(p._nav.velocity)])
	var appr := "null"
	if p._approach_sign != null:
		appr = "%s(d=%.2f)" % [p._approach_sign.name,
			p.global_position.distance_to(p._approach_sign.global_position)]
	print("    approach_sign=%s  nav_target 是否等于某块牌的位置: %s" % [appr, _navt_is_sign(p)])

	var eye := p.global_position + Vector3(0, 1.5, 0)
	var forward := -p._model.global_transform.basis.z
	print("    model_forward=%s" % _v(forward))
	var rows: Array = []
	for s in p.get_tree().get_nodes_in_group("evac_signs"):
		rows.append([p.global_position.distance_to(s.global_position), s])
	rows.sort_custom(func(a, b): return a[0] < b[0])
	for i in mini(3, rows.size()):
		var d: float = rows[i][0]
		var s = rows[i][1]
		var to_sign: Vector3 = s.global_position + Vector3(0, 2.5, 0) - eye
		to_sign.y = 0.0
		var hdist := to_sign.length()
		var fwd := forward
		fwd.y = 0.0
		fwd = fwd.normalized()
		var ang := 999.0
		var facing := 0.0
		if hdist > 0.0001:
			ang = rad_to_deg(fwd.angle_to(to_sign.normalized()))
			var sf: Vector3 = -s.global_transform.basis.z
			sf.y = 0.0
			facing = sf.normalized().dot(-to_sign.normalized())
		print("      %s target=%-11s d=%6.2f hdist=%6.2f 角度=%6.1f°(限%.0f) facing=%+.4f(需abs>0) cone=%s vis=%s differs=%s in_ctrl=%s → 采纳=%s" % [
			s.name, s.target_exit, d, hdist, ang, SimParams.SIGN_VIEW_HALF_ANGLE_DEG,
			facing, s.is_in_view_cone(eye, forward), p._sign_visible(s, eye, forward),
			s.target_exit != p.target_exit_id, d <= SimParams.SIGN_CONTROL_RADIUS,
			(p._sign_visible(s, eye, forward) and s.target_exit != p.target_exit_id
				and d <= SimParams.SIGN_CONTROL_RADIUS)])
	# 周围拥堵度:1.5m 内还有几个人(判断是不是被人堵死而非逻辑卡死)
	var near := 0
	for o in _mgr.get_children():
		if o is Pedestrian and o != p and not o.is_queued_for_deletion():
			if o.global_position.distance_to(p.global_position) < 1.5:
				near += 1
	print("    1.5m 内其他行人=%d (拥堵死锁判据)" % near)

func _navt_is_sign(p: Pedestrian) -> String:
	for s in p.get_tree().get_nodes_in_group("evac_signs"):
		if p._nav.target_position.distance_to(s.global_position) < 0.5:
			return "是 → %s" % s.name
	return "否"

func _v(v: Vector3) -> String:
	return "(%.1f, %.1f)" % [v.x, v.z]

func repr_str(s: String) -> String:
	return "\"\"" if s == "" else s
