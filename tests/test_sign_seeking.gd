extends SceneTree
## Usage: godot --headless --path . --script tests/test_sign_seeking.gd
## Sign-seeking state machine (spec 2026-08-13): no visible sign -> SEEK random
## 5m-point walk; visible but outside control radius -> APPROACH nearest; inside
## 30m control radius -> GUIDED (read sign, adopt target). forced/queued skip it.

var _failed := false
var _mgr: CrowdManager
var _ped: Pedestrian
var _sign: EvacSign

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
	_mgr.spawn_total = 0  # 不自动刷人群;测试手动放行人
	# 藏起场景原有牌,避免干扰受控验证(受控牌放在远侧)
	for s in get_nodes_in_group("evac_signs"):
		s.global_position = Vector3(0, 0, 500)
	# 受控牌:face -Z(默认朝向,指向 z 减小方向),目标 exit_south_a
	_sign = EvacSign.new()
	_sign.name = "ctrl_sign"
	_sign.target_exit = "exit_south"  # hotspot_wide 出口 id(无 _a 后缀)
	scene.add_child(_sign)
	_sign.global_position = Vector3(0, 0, 200)  # 初始 200m 外,绝对不可见
	# 行人:手动放入,位置/朝向可控。ped 在 (0,0,0),rotation.y=PI → forward=+Z,
	# 朝向牌所在方向(z 增);牌 face -Z 的可见侧是 z 减小侧,故 ped 面向牌正面。
	_ped = load("res://scenes/pedestrian.tscn").instantiate()
	var rng := RandomNumberGenerator.new()
	rng.seed = 7
	_mgr.add_child(_ped)  # 先进树触发 @onready,再 setup(否则 _nav 为 nil)
	_ped.setup(rng, "s")
	_ped.global_position = Vector3(0, 0, 0)
	_ped._model.global_rotation.y = PI
	await physics_frame

	# A) 无可见牌 -> SEEK(随机探索,保持 SEEK)
	_sign.global_position = Vector3(0, 0, 200)  # 远在发现距离外
	_ped._decide()
	_check(_ped._sign_state == Pedestrian.SignState.SEEK,
		"A) no visible sign -> SEEK (got %d)" % _ped._sign_state)
	# 探索已选随机点(距离触发):nav target 落在当前位置 5m 内
	var tgt: Vector3 = _ped._nav.target_position
	_check(tgt.distance_to(Vector3(0, 0, 0)) <= SimParams.EXPLORE_STEP_RADIUS + 0.5,
		"A) SEEK picks a random point within %dm (got dist=%.1f)" % [SimParams.EXPLORE_STEP_RADIUS, tgt.distance_to(Vector3(0, 0, 0))])

	# B) 牌可见但在可读楔形外(20m<dist<40m)-> APPROACH 朝牌走(2026-09-14
	#    裁决:R7"楔形外读牌=0"按字面验收,视距读牌关,恢复 spec 2026-08-13
	#    状态机:看见牌走近,楔形内才获知出口)。
	#    hotspot_wide 有对称柱子阵列(x=±20/±50,z∈{-5,15});牌放 x=15(<柱左缘19.25),
	#    (15,0,28),dist=sqrt(15²+28²)=31.8 ∈(20,40),视线 x≤15 不碰柱、避开遮挡。
	var b_pos := Vector3(15, 0, 28)
	_sign.global_position = b_pos
	_sign.look_at(Vector3(_ped.global_position.x, b_pos.y, _ped.global_position.z))  # 牌 face(-Z)转向 ped
	_ped._model.look_at(Vector3(b_pos.x, _ped._model.global_position.y, b_pos.z))  # ped forward 看向牌
	_ped._decide()
	_check(_ped._sign_state == Pedestrian.SignState.APPROACH,
		"B) visible-but-outside-wedge -> APPROACH (got %d)" % _ped._sign_state)
	_check(_ped._approach_sign == _sign, "B) approaching the nearest visible sign")
	# R7 裁决链(2026-09-14):APPROACH 目标 = 牌轴上朝行人一侧的楔内点
	# (距牌 2.5 m),不是牌位——径直走向牌位会停在牌侧面(楔形外)永不读。
	var to_ped := _ped.global_position - b_pos
	to_ped.y = 0.0
	var expect_stand := b_pos + to_ped.normalized() * 2.5
	_check(_ped._nav.target_position.distance_to(expect_stand) < 0.6,
		"B) nav target = on-axis in-wedge stand point 2.5m from sign (got dist=%.2f)" % _ped._nav.target_position.distance_to(expect_stand))

	# C) 进入可读楔形(<=20m、板轴±30°)-> GUIDED + 读牌(采纳 exit_south)
	var c_pos := Vector3(9, 0, 12)  # dist=15 <= 20,视线 x≤9 不碰柱
	_sign.global_position = c_pos
	_sign.look_at(Vector3(_ped.global_position.x, c_pos.y, _ped.global_position.z))
	_ped._model.look_at(Vector3(c_pos.x, _ped._model.global_position.y, c_pos.z))
	_ped._sign_cooldown = 0.0
	_ped._decide()
	_check(_ped._sign_state == Pedestrian.SignState.GUIDED,
		"C) inside read wedge -> GUIDED (got %d)" % _ped._sign_state)
	_check(_ped.target_exit_id == "exit_south", "C) GUIDED adopts the sign target")
	_check(_ped._approach_sign == null, "C) approach target cleared in GUIDED")

	# D) forced 豁免:不再找牌/读牌(状态冻结,不改道)
	_ped.forced = true
	var state_before := _ped._sign_state
	_ped._decide()
	_check(_ped._sign_state == state_before, "D) forced skips the state machine")

	# E) queued 豁免
	_ped.forced = false
	_ped.is_queued = true
	_ped._sign_state = Pedestrian.SignState.SEEK
	_ped._decide()
	_check(_ped._sign_state == Pedestrian.SignState.SEEK, "E) queued skips the state machine")

	# F) spawn 不分配疏散口(2026-08-14):新刷行人 target_exit_id="" 且处于 SEEK,
	#    nav target 是自我位置(不指向任何远处出口)-> SEEK 随机探索首拍即触发。
	_mgr.station_builder.spawn_zones = [Rect2(-5, -5, 10, 10)]
	_mgr.station_builder.spawn_zone_weights = [1.0]
	var before := _mgr.get_child_count()
	_mgr._spawn_one()
	_check(_mgr.get_child_count() == before + 1, "F) spawn adds one pedestrian")
	var fresh := _mgr.get_child(_mgr.get_child_count() - 1) as Pedestrian
	_check(fresh != null, "F) spawned node is a Pedestrian")
	if fresh != null:
		_check(fresh.target_exit_id == "", "F) fresh spawn has NO exit assigned (got '%s')" % fresh.target_exit_id)
		_check(fresh._sign_state == Pedestrian.SignState.SEEK, "F) fresh spawn starts in SEEK")
		_check(fresh._nav.target_position.distance_to(fresh.global_position) < 1.0,
			"F) nav target is self (not a far exit), dist=%.2f" % fresh._nav.target_position.distance_to(fresh.global_position))

	# G) 纯找牌无兜底(2026-08-14):SEEK 超过原 30s 超时仍保持 SEEK、target 仍 ""
	#    DECISION_INTERVAL=0.5s,循环 70 拍 ≈ 35s > 旧 EXPLORE_TIMEOUT=30s。
	_sign.global_position = Vector3(0, 0, 500)  # 受控牌藏起来,绝无可见牌
	_ped.forced = false
	_ped.is_queued = false
	_ped._sign_state = Pedestrian.SignState.SEEK
	_ped.target_exit_id = ""
	for i in 70:
		_ped._decide()
	_check(_ped._sign_state == Pedestrian.SignState.SEEK,
		"G) no fallback: still SEEK after 70 ticks (got %d)" % _ped._sign_state)
	_check(_ped.target_exit_id == "", "G) no fallback: still no exit assigned")

	# H) 死锁回归(2026-08-15):GUIDED 里读不到牌且已站定 -> 退回 SEEK 重新探索。
	#    原来 GUIDED 是吸收态,8-14 删 EXPLORE_TIMEOUT 后失去唯一逃逸路径,行人停在
	#    牌下永久静止(实测 16/168)。这里造出该处境:GUIDED + 无出口 + nav 已完成。
	#    注意断言的是"退回 SEEK",不是"自动分配出口"——无兜底口径不变。
	_ped._sign_state = Pedestrian.SignState.GUIDED
	_ped.target_exit_id = ""
	_ped._nav.target_position = _ped.global_position  # 站定:is_navigation_finished()
	for _f in 10:
		await physics_frame
		if _ped._nav.is_navigation_finished():
			break
	_ped._decide()
	_check(_ped._sign_state == Pedestrian.SignState.SEEK,
		"H) GUIDED with no exit + arrived -> escapes back to SEEK (got %d)" % _ped._sign_state)
	_check(_ped.target_exit_id == "", "H) escape does NOT assign an exit (no-fallback intact)")

	# I) 读牌与朝向无关(2026-08-15 取消朝向限制;2026-09-10 起读牌区 = 板轴
	#    ±30° 双面楔形,20 m)。行人站在楔形内、完全背对牌(在视锥外),断言仍
	#    能读到——死锁回归守护:走到牌下站定后朝向冻结,读牌不得依赖朝向。
	_sign.global_position = Vector3(0, 0, 3)  # 行人在板轴延长线上,楔形内
	_sign.look_at(Vector3(0, 0, -10))  # 板轴 -Z:楔形覆盖 ±30°(绕 ±Z 线)
	_ped._sign_state = Pedestrian.SignState.GUIDED
	_ped.target_exit_id = ""
	_ped._sign_cooldown = 0.0
	# forward = -basis.z;赋 rotation.y = atan2(A.x, A.z)+PI 使 forward = +A/|A|。
	# 取 A = +X → forward 指向 +X,与牌方向(0,0,1)成 90°,彻底在视锥外。
	_ped._model.global_rotation.y = atan2(1.0, 0.0) + PI
	var fwd := -_ped._model.global_transform.basis.z
	var to_sign := (Vector3(0, 0, 3) - _ped.global_position).normalized()
	var ang := rad_to_deg(Vector3(fwd.x, 0, fwd.z).normalized().angle_to(to_sign))
	_check(ang > SimParams.SIGN_VIEW_HALF_ANGLE_DEG,
		"I) precondition: pedestrian faces away from the sign (angle=%.1f° > %.0f°)" % [ang, SimParams.SIGN_VIEW_HALF_ANGLE_DEG])
	_check(not _sign.is_in_view_cone(_ped.global_position + Vector3(0, 1.5, 0), fwd),
		"I) precondition: sign is OUTSIDE the view cone")
	_ped._decide()
	_check(_ped.target_exit_id == "exit_south",
		"I) facing away still reads the sign (distance-only, got '%s')" % _ped.target_exit_id)

	# J) 最近牌为准(2026-09-14 用户裁决):可读牌多块时,采纳距离最近者的
	#    目标,而非场景顺序第一块目标不同的牌。近牌 exit_west(1.5 m)对远牌
	#    exit_south(3 m),两块楔内可达 -> 采纳 exit_west。
	var sign2 := EvacSign.new()
	sign2.name = "ctrl_sign2"
	sign2.target_exit = "exit_west"
	scene.add_child(sign2)
	sign2.global_position = Vector3(0, 0, 1.5)
	sign2.look_at(Vector3(0, 0, -10))
	_sign.global_position = Vector3(0, 0, 3)
	_sign.look_at(Vector3(0, 0, -10))
	_ped._sign_state = Pedestrian.SignState.GUIDED
	_ped.target_exit_id = ""
	_ped._sign_cooldown = 0.0
	_ped._decide()
	_check(_ped.target_exit_id == "exit_west",
		"J) nearest readable sign wins (got '%s')" % _ped.target_exit_id)

	_sign.global_position = Vector3(0, 0, 500)
	sign2.global_position = Vector3(0, 0, 500)
	_ped._sign_state = Pedestrian.SignState.APPROACH
	_ped._approach_sign = _sign
	_ped.target_exit_id = ""
	_ped._approach_blind_t = 0.0
	_ped._nav.target_position = _ped.global_position
	await physics_frame
	_ped._decide()
	_check(_ped._sign_state == Pedestrian.SignState.SEEK,
		"K) APPROACH finished outside the read wedge returns to SEEK")
	_check(_ped._approach_sign == null, "K) stale approach target cleared")

	_ped._sign_state = Pedestrian.SignState.GUIDED
	_ped.target_exit_id = "exit_south"
	_ped._nav.target_position = _ped.global_position
	await physics_frame
	_ped._decide()
	_check(_ped._nav.target_position.distance_to(_ped.global_position) > 1.0,
		"L) GUIDED finished far from its exit replans toward the exit")

	if _failed:
		quit(1)
	else:
		print("PASS test_sign_seeking")
		quit(0)
