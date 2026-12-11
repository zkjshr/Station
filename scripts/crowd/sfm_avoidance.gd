extends RefCounted
## 社会力避让原型（沙箱实验，2026-11-29）—— 用来替换 Godot 内置的 RVO 避让。
## Helbing & Molnár (1995) / Helbing, Farkas & Vicsek (2000) 的标准形式（按单位质量）：
##   dv_i/dt = (v_i^0 e_i^0 - v_i)/tau + sum_j f_ij + f_iW
##   f_ij = A exp[(r_ij - d_ij)/B] n_ij + k g(r_ij - d_ij) n_ij + kappa g(r_ij - d_ij) dv^t_ji t_ij
## v_i^0 e_i^0 = 行人自己想走的速度（找牌/导航给出的方向 × 密度律给出的速度），沿用项目原有逻辑。
## 行人间成对计算一次（作用力 = 反作用力）；墙用碰撞网格在 SLICE_Y 高度的截面线段，
## 逐人求到最近线段的精确距离和法线；全部按固定顺序（场景树序）累加、半隐式欧拉积分。
## 不调用引擎的避让服务器。环境变量 STATION_AVOID=sfm 打开；其他值 = 原来的 RVO。
## 注意：本脚本故意不用 class_name、不写 Pedestrian 类型，避免与 pedestrian.gd 形成循环引用；
## 由 pedestrian.gd / crowd_manager.gd 用 preload 引入。

static var ENABLED: bool = OS.get_environment("STATION_AVOID") in ["sfm", "hybrid"]   # hybrid 时只借用它的墙数据

# ---- 参数（按单位质量；文献常用值，沙箱里可用环境变量临时覆盖）----
var tau: float = _envf("STATION_SFM_TAU", 0.5)          # 加速时间 s
var a_ped: float = _envf("STATION_SFM_A", 2.1)          # 行人间心理斥力强度 m/s^2
var b_ped: float = _envf("STATION_SFM_B", 0.30)         # 行人间斥力作用范围 m
var a_wall: float = _envf("STATION_SFM_AW", 2.1)        # 墙面斥力强度 m/s^2
var b_wall: float = _envf("STATION_SFM_BW", 0.15)       # 墙面斥力作用范围 m
var r_wall: float = _envf("STATION_SFM_RW", 0.30)       # 墙面斥力的参考距离 m: 距墙 d 时斥力 = a_wall*exp[(r_wall-d)/b_wall]
var k_body: float = _envf("STATION_SFM_K", 1500.0)      # 身体接触弹簧 s^-2 (= 1.2e5 kg/s^2 / 80 kg)
var kappa: float = _envf("STATION_SFM_KAPPA", 2000.0)   # 滑动摩擦 s^-1/m，另有库仑上限 mu * 法向力
var mu: float = 0.3
var v_max: float = _envf("STATION_SFM_VMAX", 2.0)       # 速度上限 m/s
## STATION_SFM_CAPWANT=1：速度上限改用"该行人自己的期望速度"（不被别人挤得超速），否则用 v_max。
var cap_want: bool = OS.get_environment("STATION_SFM_CAPWANT") == "1"
## STATION_SFM_JITTER=1：原地不动超过 1 s 的人，期望方向按确定性规则左右交替偏 35°（破死结；只用编号和计时，不用随机数）。
var jitter: bool = OS.get_environment("STATION_SFM_JITTER") == "1"
var a_max: float = _envf("STATION_SFM_AMAX", 60.0)       # 加速度上限 m/s^2
const RADIUS: float = 0.4        # 与 NAV_AGENT_RADIUS 一致
const CUT: float = 2.0           # 行人间相互作用的截断距离 m
const SCELL: float = 2.0         # 邻居网格 / 墙线段网格的边长 m
const LOOKUP: float = 1.5        # 线段登记到网格时外扩的距离 m（>= 墙力作用范围）
const SLICE_Y: float = 0.3       # 取碰撞网格在这个高度的截面当"墙"（0.45 m 高的座椅面也算）

var _empty: PackedInt32Array = PackedInt32Array()
# 墙线段（世界坐标 xz）与网格
var _sx: PackedFloat64Array = PackedFloat64Array()
var _sz: PackedFloat64Array = PackedFloat64Array()
var _ex: PackedFloat64Array = PackedFloat64Array()
var _ez: PackedFloat64Array = PackedFloat64Array()
var _grid: Dictionary = {}
var _stamp: PackedInt32Array = PackedInt32Array()
var _stamp_v: int = 0
var _dbg_t: float = 0.0
var _dbg_clock: float = 0.0


static func _envf(k: String, d: float) -> float:
	var v := OS.get_environment(k)
	return clampf(v.to_float(), 0.0, 1e6) if v != "" else d


## 取所有碰撞体的三角网格，在 y = SLICE_Y 平面上切出线段，登记进网格。
func build(cm: Node) -> void:
	var sb: Node = cm.get("station_builder")
	var seen: Dictionary = {}
	var segs: Array = []
	for body in sb.get_children():
		if not (body is StaticBody3D) or not body.has_meta("source_aabb"):
			continue
		for cs in body.get_children():
			if not (cs is CollisionShape3D):
				continue
			var sh: Shape3D = cs.shape
			if not (sh is ConcavePolygonShape3D):
				continue
			var faces: PackedVector3Array = sh.get_faces()
			var t: Transform3D = cs.global_transform
			for i in range(0, faces.size(), 3):
				var a: Vector3 = t * faces[i]
				var b: Vector3 = t * faces[i + 1]
				var c: Vector3 = t * faces[i + 2]
				var p0 := Vector2.ZERO
				var p1 := Vector2.ZERO
				var cnt := 0
				for e in [[a, b], [b, c], [c, a]]:
					var ya: float = (e[0] as Vector3).y - SLICE_Y
					var yb: float = (e[1] as Vector3).y - SLICE_Y
					if (ya > 0.0 and yb > 0.0) or (ya < 0.0 and yb < 0.0):
						continue
					if absf(ya - yb) < 1e-9:
						continue
					var s: float = ya / (ya - yb)
					var q: Vector3 = (e[0] as Vector3).lerp((e[1] as Vector3), s)
					if cnt == 0:
						p0 = Vector2(q.x, q.z)
					else:
						p1 = Vector2(q.x, q.z)
					cnt += 1
				if cnt == 2 and p0.distance_squared_to(p1) > 1e-8:
					var key := "%d_%d_%d_%d" % [roundi(minf(p0.x, p1.x) * 1000.0), roundi(minf(p0.y, p1.y) * 1000.0),
							roundi(maxf(p0.x, p1.x) * 1000.0), roundi(maxf(p0.y, p1.y) * 1000.0)]
					if not seen.has(key):
						seen[key] = true
						segs.append([p0.x, p0.y, p1.x, p1.y])
	_grid.clear()
	for i in segs.size():
		var s: Array = segs[i]
		_sx.append(s[0]); _sz.append(s[1]); _ex.append(s[2]); _ez.append(s[3])
		var x0 := int(floor((minf(s[0], s[2]) - LOOKUP) / SCELL)); var x1 := int(floor((maxf(s[0], s[2]) + LOOKUP) / SCELL))
		var z0 := int(floor((minf(s[1], s[3]) - LOOKUP) / SCELL)); var z1 := int(floor((maxf(s[1], s[3]) + LOOKUP) / SCELL))
		for gx in range(x0, x1 + 1):
			for gz in range(z0, z1 + 1):
				var k := Vector2i(gx, gz)
				# 注意：不能写 (grid[k] as PackedInt32Array).append(i) —— 从字典里取出的是副本，
				# 追加不会写回（2026-11-29 踩坑：每格只剩第一个人/第一条线段）。必须取出-追加-写回。
				var lst: PackedInt32Array = _grid[k] if _grid.has(k) else PackedInt32Array()
				lst.append(i)
				_grid[k] = lst
	_stamp.resize(_sx.size())
	print("[sfm] 墙线段 %d 条（碰撞体截面 y=%.2f），网格 %d 格；参数 tau=%.2f A=%.2f B=%.2f A_wall=%.2f B_wall=%.2f r_wall=%.2f k=%.0f kappa=%.0f v_max=%.2f" % [
		_sx.size(), SLICE_Y, _grid.size(), tau, a_ped, b_ped, a_wall, b_wall, r_wall, k_body, kappa, v_max])


## 每个物理帧调用一次：先同步取所有人的位置/速度，按树序成对累加行人力，再加墙力，积分并交给行人的移动函数。
## 行人节点在这里一律按动态类型访问（原因见文件头）。
func step(cm: Node, delta: float) -> void:
	var peds: Array = []
	for c in cm.get_children():
		if c is Node3D and c.get("ped_id") != null and not c.is_queued_for_deletion():
			peds.append(c)
	var n := peds.size()
	if n == 0:
		return
	var px := PackedFloat64Array(); px.resize(n)
	var pz := PackedFloat64Array(); pz.resize(n)
	var vx := PackedFloat64Array(); vx.resize(n)
	var vz := PackedFloat64Array(); vz.resize(n)
	var fx := PackedFloat64Array(); fx.resize(n)
	var fz := PackedFloat64Array(); fz.resize(n)
	var moving := PackedByteArray(); moving.resize(n)
	var grid: Dictionary = {}
	for i in n:
		var p: Node3D = peds[i]
		var pos: Vector3 = p.global_position
		var vel: Vector3 = p.get("last_velocity")
		px[i] = pos.x; pz[i] = pos.z
		vx[i] = vel.x; vz[i] = vel.z
		var mv: bool = p.get("_sfm_move")
		moving[i] = 1 if mv else 0
		if mv:
			var want: Vector3 = p.get("_sfm_want")
			if jitter:
				var sp0: float = sqrt(vx[i] * vx[i] + vz[i] * vz[i])
				var slow: float = p.get("_sfm_slow")
				slow = slow + delta if sp0 < 0.15 else 0.0
				p.set("_sfm_slow", slow)
				if slow > 1.0:
					var sgn: float = 1.0 if (int(p.get("ped_id")) * 7 + int(slow * 2.0)) % 2 == 0 else -1.0
					want = want.rotated(Vector3.UP, sgn * 0.61)
			fx[i] = (want.x - vx[i]) / tau
			fz[i] = (want.z - vz[i]) / tau
		else:
			fx[i] = 0.0; fz[i] = 0.0
		var key := Vector2i(int(floor(pos.x / SCELL)), int(floor(pos.z / SCELL)))
		var lst: PackedInt32Array = grid[key] if grid.has(key) else PackedInt32Array()
		lst.append(i)
		grid[key] = lst
	# 行人间：每对只算一次（j > i），作用力 = 反作用力
	var r2: float = 2.0 * RADIUS
	var cut2: float = CUT * CUT
	for i in n:
		var ci := int(floor(px[i] / SCELL))
		var cj := int(floor(pz[i] / SCELL))
		for gx in range(ci - 1, ci + 2):
			for gz in range(cj - 1, cj + 2):
				var arr: PackedInt32Array = grid.get(Vector2i(gx, gz), _empty)
				for k in arr.size():
					var j: int = arr[k]
					if j <= i:
						continue
					var dx: float = px[i] - px[j]
					var dz: float = pz[i] - pz[j]
					var d2: float = dx * dx + dz * dz
					if d2 >= cut2:
						continue
					var d: float = sqrt(d2)
					if d < 1e-4:
						d = 1e-4
						dx = 1e-4 if (i % 2) == 0 else -1e-4
						dz = 0.0
					var nx: float = dx / d
					var nz: float = dz / d
					var ov: float = r2 - d
					var f: float = a_ped * exp(ov / b_ped)
					var fxp: float = f * nx
					var fzp: float = f * nz
					if ov > 0.0:
						var fb: float = k_body * ov
						var dvt: float = (vx[j] - vx[i]) * (-nz) + (vz[j] - vz[i]) * nx     # 相对切向速度, t_ij = (-nz, nx)
						var fr: float = minf(kappa, mu * k_body / maxf(absf(dvt), 0.05)) * ov * dvt
						fxp += fb * nx - fr * nz
						fzp += fb * nz + fr * nx
					fx[i] += fxp; fz[i] += fzp
					fx[j] -= fxp; fz[j] -= fzp
	# 调试（STATION_SFM_DEBUG=1）：每 2 s 打印一次紧密对的情况
	if OS.get_environment("STATION_SFM_DEBUG") == "1":
		_dbg_t += delta
		if _dbg_t >= 2.0:
			_dbg_t = 0.0
			var nclose := 0; var shown := 0; var fmax := 0.0
			for i in n:
				for j in range(i + 1, n):
					var ddx: float = px[i] - px[j]; var ddz: float = pz[i] - pz[j]
					var dd: float = sqrt(ddx * ddx + ddz * ddz)
					if dd < 0.6:
						nclose += 1
						if shown < 3:
							shown += 1
							print("[sfm-dbg] 紧密对 i=%d j=%d d=%.2f | i: pos(%.2f,%.2f) v(%.2f,%.2f) want(%.2f,%.2f) mv=%d | j: pos(%.2f,%.2f) v(%.2f,%.2f) want(%.2f,%.2f) mv=%d | 合力 i a(%.1f,%.1f) j a(%.1f,%.1f)" % [
								i, j, dd, px[i], pz[i], vx[i], vz[i], (peds[i].get("_sfm_want") as Vector3).x, (peds[i].get("_sfm_want") as Vector3).z, moving[i],
								px[j], pz[j], vx[j], vz[j], (peds[j].get("_sfm_want") as Vector3).x, (peds[j].get("_sfm_want") as Vector3).z, moving[j], fx[i], fz[i], fx[j], fz[j]])
				fmax = maxf(fmax, sqrt(fx[i] * fx[i] + fz[i] * fz[i]))
			print("[sfm-dbg] t=%.1f n=%d 紧密对(<0.6 m)=%d 最大合力=%.1f" % [_dbg_clock, n, nclose, fmax])
		_dbg_clock += delta
	# 墙力 + 积分
	_stamp_v += 1
	for i in n:
		var ax: float = fx[i]
		var az: float = fz[i]
		if moving[i] == 1 and _sx.size() > 0:
			var arr: PackedInt32Array = _grid.get(Vector2i(int(floor(px[i] / SCELL)), int(floor(pz[i] / SCELL))), _empty)
			var best: float = 1e18
			var bqx: float = 0.0
			var bqz: float = 0.0
			for k in arr.size():
				var s: int = arr[k]
				if _stamp[s] == _stamp_v:
					continue
				_stamp[s] = _stamp_v
				var ax_: float = _sx[s]; var az_: float = _sz[s]
				var ux: float = _ex[s] - ax_; var uz: float = _ez[s] - az_
				var l2: float = ux * ux + uz * uz
				var tt: float = 0.0 if l2 < 1e-12 else clampf(((px[i] - ax_) * ux + (pz[i] - az_) * uz) / l2, 0.0, 1.0)
				var qx: float = ax_ + ux * tt; var qz: float = az_ + uz * tt
				var ddx: float = px[i] - qx; var ddz: float = pz[i] - qz
				var dd2: float = ddx * ddx + ddz * ddz
				if dd2 < best:
					best = dd2; bqx = qx; bqz = qz
			best = sqrt(best)
			if best < 1e8 and best > 1e-6:
				var nx: float = (px[i] - bqx) / best
				var nz: float = (pz[i] - bqz) / best
				var fw: float = a_wall * exp((r_wall - best) / b_wall)
				if best < RADIUS:
					fw += k_body * (RADIUS - best)
				ax += fw * nx
				az += fw * nz
		var am: float = sqrt(ax * ax + az * az)
		if am > a_max:
			ax *= a_max / am; az *= a_max / am
		var nvx: float = vx[i] + ax * delta
		var nvz: float = vz[i] + az * delta
		var sp: float = sqrt(nvx * nvx + nvz * nvz)
		var cap: float = v_max
		if cap_want and moving[i] == 1:
			var want: Vector3 = peds[i].get("_sfm_want")
			cap = maxf(want.length(), 0.05)
		if sp > cap:
			nvx *= cap / sp; nvz *= cap / sp
		if moving[i] == 0:
			nvx = 0.0; nvz = 0.0
		peds[i].call("_on_velocity_computed", Vector3(nvx, 0.0, nvz))


var _stamp_v2: int = 0
## 墙面斥力（给混合避让用）：到最近墙线段的距离 + 社会力形式的指数斥力（与 step() 里的口径相同）。
func wall_force(x: float, z: float) -> Vector2:
	if _sx.size() == 0:
		return Vector2.ZERO
	_stamp_v2 += 1
	var arr: PackedInt32Array = _grid.get(Vector2i(int(floor(x / SCELL)), int(floor(z / SCELL))), _empty)
	var best: float = 1e18
	var bqx: float = 0.0
	var bqz: float = 0.0
	for k in arr.size():
		var s: int = arr[k]
		if _stamp[s] == _stamp_v2:
			continue
		_stamp[s] = _stamp_v2
		var ax_: float = _sx[s]; var az_: float = _sz[s]
		var ux: float = _ex[s] - ax_; var uz: float = _ez[s] - az_
		var l2: float = ux * ux + uz * uz
		var tt: float = 0.0 if l2 < 1e-12 else clampf(((x - ax_) * ux + (z - az_) * uz) / l2, 0.0, 1.0)
		var qx: float = ax_ + ux * tt; var qz: float = az_ + uz * tt
		var ddx: float = x - qx; var ddz: float = z - qz
		var dd2: float = ddx * ddx + ddz * ddz
		if dd2 < best:
			best = dd2; bqx = qx; bqz = qz
	best = sqrt(best)
	if best < 1e8 and best > 1e-6:
		var nx: float = (x - bqx) / best
		var nz: float = (z - bqz) / best
		var fw: float = a_wall * exp((r_wall - best) / b_wall)
		if best < RADIUS:
			fw += k_body * (RADIUS - best)
		return Vector2(fw * nx, fw * nz)
	return Vector2.ZERO


## 点到最近碰撞体线段的距离（给混合避让判断"导航网格的哪条边界边背后真有墙"用）。
## 线段登记进网格时外扩了 LOOKUP，所以只查点所在的那一格就够。
func wall_dist(x: float, z: float) -> float:
	var arr: PackedInt32Array = _grid.get(Vector2i(int(floor(x / SCELL)), int(floor(z / SCELL))), _empty)
	var best: float = INF
	for k in arr.size():
		var s: int = arr[k]
		var ux: float = _ex[s] - _sx[s]; var uz: float = _ez[s] - _sz[s]
		var l2: float = ux * ux + uz * uz
		var tt: float = 0.0 if l2 < 1e-12 else clampf(((x - _sx[s]) * ux + (z - _sz[s]) * uz) / l2, 0.0, 1.0)
		var ddx: float = x - (_sx[s] + ux * tt); var ddz: float = z - (_sz[s] + uz * tt)
		best = minf(best, ddx * ddx + ddz * ddz)
	return sqrt(best)
