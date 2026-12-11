extends RefCounted
## 混合避让原型（沙箱实验，2026-11-29，第三版）—— Detour 式"候选速度采样打分" + 社会力。
## 人与人：按 Recast/Detour 的 DetourObstacleAvoidance.cpp（虚幻引擎 Detour Crowd 的同源实现）：
##   只看最近的 NN 个邻居（Detour 固定 6 个，STATION_HYB_NN=0 则看范围内全部），
##   围绕期望速度布候选速度（零速度 + ND 个方向 × 2 圈，第一圈对齐期望方向、第二圈偏半个角），
##   每个候选按 penalty = w_des·|v−期望|/vmax + w_cur·|v−当前|/vmax + w_side·side + w_toi·1/(0.1+tmin/horiz) 打分，
##   tmin = 用 RVO 互惠口径（相对速度 = 2v − 自己 − 对方）扫掠"两人半径之和"的圆得到的最早碰撞时间；
##   选 penalty 最小的候选，再把采样半径减半细化（DEPTH 层）。
##   预判半径 STATION_HYB_R（Detour 原版 = 人的半径 0.4）。半径太大时人流里人与人间距刚过 0.8 m，
##   任何朝前走的候选都算"马上撞"，而"停着"永远只扣 4.27 分，于是整群人原地抖（第二版实测）。
## 人与墙：照 Detour 的做法，把附近的墙段也送进打分：候选速度的射线 1 s 内会撞到墙就扣分
##   （isectRaySeg，命中时间 ×2 记入 tmin）。墙段 = 真实碰撞体截面（与社会力墙力同一份线段），
##   按各人所在一侧定向、并朝人这边平移 0.4 m（= 行人被射线挡住时离墙的距离）。
##   第二版用导航网格边界当墙，边界上有大量斜向的细三角形边和凹口，人被挤到边界外就被"墙"围住，弃用。
## 贴身：社会力口径 —— 人间心理斥力 + 身体接触弹簧与摩擦（STATION_SFM_A/B/K/KAPPA）+ 墙面指数斥力。
## 可选：Detour 的"分离"项（期望速度里加一份离邻居远的分量，STATION_HYB_SEP=权重，默认 0 = 不开）。
## 环境变量 STATION_AVOID=hybrid 打开。全部按场景树序计算，不用随机数。
## 调试：STATION_HYB_DBG="起始时刻-结束时刻:人编号,人编号" 每 10 物理帧打印这些人各个候选的得分。

const Sfm := preload("res://scripts/crowd/sfm_avoidance.gd")
static var ENABLED: bool = OS.get_environment("STATION_AVOID") == "hybrid"

var vel_bias: float = _envf("STATION_HYB_VELBIAS", 0.4)
var w_des: float = _envf("STATION_HYB_WDES", 2.0)
var w_cur: float = _envf("STATION_HYB_WCUR", 0.75)
var w_side: float = _envf("STATION_HYB_WSIDE", 0.75)
var w_toi: float = _envf("STATION_HYB_WTOI", 2.5)
var horiz: float = _envf("STATION_HYB_HORIZ", 2.5)
var depth_n: int = int(_envf("STATION_HYB_DEPTH", 5.0))   # 细化层数（Detour 原版 5）
var nd: int = int(_envf("STATION_HYB_ND", 7.0))          # 每圈方向数（Detour 原版 7）
var max_nn: int = int(_envf("STATION_HYB_NN", 6.0))      # 每人只看最近几个邻居（Detour 原版 6；0 = 范围内全部）
var r_toi: float = _envf("STATION_HYB_R", 0.4)           # 人间预判半径 m（碰撞圆半径 = 2×它）
var r_body: float = _envf("STATION_HYB_RB", 0.4)         # 身体接触半径 m（接触弹簧在间距 < 2×它 时起作用）
var use_wall: bool = OS.get_environment("STATION_HYB_WALL") != "0"
var sep_w: float = _envf("STATION_HYB_SEP", 0.0)         # 分离权重（Detour 示例取 1.0）
var sfp_a: float = _envf("STATION_SFM_A", 0.0)           # 人间心理斥力强度（默认 0 = 不开；纯社会力标定用 25）
var sfp_b: float = _envf("STATION_SFM_B", 0.08)          # 心理斥力作用范围 m
var tau: float = _envf("STATION_SFM_TAU", 0.1)
var k_body: float = 1500.0
var mu: float = 0.3
var a_max: float = 300.0
const NR: int = 2                 # 圈数（Detour 原版 adaptiveRings = 2）
const NB_R: float = 2.5           # 邻居范围 m
const RADIUS: float = 0.4         # 与 NAV_AGENT_RADIUS 一致（墙段平移量）
const SCELL: float = 2.5          # 邻居网格边长 m（>= 邻居范围）
const WALL_R: float = 1.6         # 多远的墙段送进打分 m（射线只看 1 s，速度 <= 1.6 m/s）
var sfm: RefCounted = null
var px := PackedFloat64Array(); var pz := PackedFloat64Array()
var vx := PackedFloat64Array(); var vz := PackedFloat64Array()
var wx := PackedFloat64Array(); var wz := PackedFloat64Array()
var nb: Array = []                # 每人的邻居（打分用，最多 max_nn 个）
var cl: Array = []                # 每人的贴身邻居（范围内全部，社会力用）
var _wseg: Array = []             # 每人附近的墙段（已定向、已平移）：[ax, az, bx, bz, 贴着?]×k
var _ws_cur: Array = []
var _empty: PackedInt32Array = PackedInt32Array()
var _dbg: Dictionary = _parse_dbg(OS.get_environment("STATION_HYB_DBG"))
var _dbg_t: float = -1.0
var _dbg_tick: int = 0


static func _envf(k: String, d: float) -> float:
	var v := OS.get_environment(k)
	return v.to_float() if v != "" else d


static func _parse_dbg(v: String) -> Dictionary:
	var out: Dictionary = {}
	if v == "":
		return out
	var parts: PackedStringArray = v.split(":")
	var tw: PackedStringArray = parts[0].split("-")
	out["t0"] = tw[0].to_float(); out["t1"] = tw[1].to_float()
	var ids: Array = []
	for q in parts[1].split(","):
		if q != "":
			ids.append(int(q))
	out["ids"] = ids
	return out


func build(cm: Node) -> void:
	sfm = Sfm.new()
	sfm.call("build", cm)
	print("[hybrid] Detour 式采样 %d 方向 × %d 圈 × %d 层, velBias %.2f w_des %.2f w_cur %.2f w_side %.2f w_toi %.2f horiz %.1f s; 每人最近 %d 个邻居（范围 %.1f m）; 预判半径 %.2f m, 接触半径 %.2f m; 墙段%s; 分离权重 %.2f; 人间心理斥力 A=%.1f B=%.2f; tau %.2f" % [
		nd, NR, depth_n, vel_bias, w_des, w_cur, w_side, w_toi, horiz, max_nn, NB_R, r_toi, r_body,
		"= 真实碰撞体截面（平移 %.1f m，%.1f m 内）" % [RADIUS, WALL_R] if use_wall else "不算（退回第一版）", sep_w, sfp_a, sfp_b, tau])


static func _d2(x: float, z: float, ax: float, az: float, bx: float, bz: float) -> float:
	var ux: float = bx - ax; var uz: float = bz - az
	var l2: float = ux * ux + uz * uz
	var tt: float = 0.0 if l2 < 1e-12 else clampf(((x - ax) * ux + (z - az) * uz) / l2, 0.0, 1.0)
	var dx: float = x - (ax + ux * tt); var dz: float = z - (az + uz * tt)
	return dx * dx + dz * dz


## Detour processSample：候选速度 (cx, cz) 的 penalty。minp = 本层目前的最小 penalty（提前退出用）。
func _penalty(cx: float, cz: float, i: int, vmax: float, minp: float) -> float:
	var vpen: float = w_des * sqrt((cx - wx[i]) * (cx - wx[i]) + (cz - wz[i]) * (cz - wz[i])) / vmax
	var vcpen: float = w_cur * sqrt((cx - vx[i]) * (cx - vx[i]) + (cz - vz[i]) * (cz - vz[i])) / vmax
	var minpen: float = minp - vpen - vcpen
	var tthr: float = (w_toi / minpen - 0.1) * horiz
	if tthr - horiz > -1e-6:
		return minp
	var tmin: float = horiz
	var side: float = 0.0
	var vxx: float = vx[i]; var vzz: float = vz[i]
	var list: PackedInt32Array = nb[i]
	var nn: int = list.size()
	var r2: float = 2.0 * r_toi
	for k in nn:
		var j: int = list[k]
		var dpx: float = px[j] - px[i]; var dpz: float = pz[j] - pz[i]
		var vabx: float = 2.0 * cx - vxx - vx[j]
		var vabz: float = 2.0 * cz - vzz - vz[j]
		var len: float = sqrt(dpx * dpx + dpz * dpz)
		if len < 1e-6:
			continue
		var dnx: float = dpx / len; var dnz: float = dpz / len
		var dvx: float = wx[j] - wx[i]; var dvz: float = wz[j] - wz[i]
		# prepare(): a = triArea(0, dp, dv) = dv.x*dp.z - dp.x*dv.z；a < 0.01 时 np = (-dp.z, dp.x)，否则 (dp.z, -dp.x)
		var a_tri: float = dvx * dnz - dnx * dvz
		var npx: float = -dnz if a_tri < 0.01 else dnz
		var npz: float = dnx if a_tri < 0.01 else -dnx
		side += clampf(minf((dnx * vabx + dnz * vabz) * 0.5 + 0.5, (npx * vabx + npz * vabz) * 2.0), 0.0, 1.0)
		# sweepCircleCircle（Detour 原式）
		var c: float = dpx * dpx + dpz * dpz - r2 * r2
		var a: float = vabx * vabx + vabz * vabz
		if a < 0.0001:
			continue
		var b: float = vabx * dpx + vabz * dpz
		var d: float = b * b - a * c
		if d < 0.0:
			continue
		var ia: float = 1.0 / a
		var rd: float = sqrt(d)
		var htmin: float = (b - rd) * ia
		var htmax: float = (b + rd) * ia
		if htmin < 0.0 and htmax > 0.0:
			htmin = -htmin * 0.5
		if htmin >= 0.0 and htmin < tmin:
			tmin = htmin
			if tmin < tthr:
				return minp
	if nn > 0:
		side /= float(nn)
	var nw: int = _ws_cur.size()
	for k in nw:
		var s: Array = _ws_cur[k]
		var hw: float
		if s[4] == 1:
			# 贴着墙：snorm = (-dz, dx) 指向墙那一侧；速度背离墙 → 不罚，否则算立即相撞
			if -s[3] * cx + (s[2] - s[0]) * cz < 0.0:
				continue
			hw = 0.0
		else:
			var vxs: float = s[2] - s[0]; var vzs: float = s[3] - s[1]
			var wxs: float = px[i] - s[0]; var wzs: float = pz[i] - s[1]
			var dd: float = cz * vxs - cx * vzs    # perp(u, v) = u.z*v.x - u.x*v.z
			if absf(dd) < 1e-6:
				continue
			dd = 1.0 / dd
			var tt: float = (vzs * wxs - vxs * wzs) * dd
			if tt < 0.0 or tt > 1.0:
				continue
			var ss: float = (cz * wxs - cx * wzs) * dd
			if ss < 0.0 or ss > 1.0:
				continue
			hw = tt * 2.0
		if hw < tmin:
			tmin = hw
			if tmin < tthr:
				return minp
	var spen: float = w_side * side
	var tpen: float = w_toi * (1.0 / (0.1 + tmin / horiz))
	return vpen + vcpen + spen + tpen


## Detour sampleVelocityAdaptive：采样图案对齐期望方向（第一圈 = 期望方向，第二圈 = 转 da/2）。
func _sample(i: int, vmax: float) -> Vector2:
	var dirx: float = wx[i]; var dirz: float = wz[i]
	var dl: float = sqrt(dirx * dirx + dirz * dirz)
	if dl > 1e-6:
		dirx /= dl; dirz /= dl
	var da: float = TAU / float(nd)
	var ca: float = cos(da); var sa: float = sin(da)
	var patx := PackedFloat64Array([0.0]); var patz := PackedFloat64Array([0.0])
	var half: float = da * 0.5
	var rx: float = dirx * cos(half) - dirz * sin(half)
	var rz: float = dirx * sin(half) + dirz * cos(half)
	for j in NR:
		var rr: float = float(NR - j) / float(NR)
		var bx0: float = rx * rr if (j % 2) == 1 else dirx * rr
		var bz0: float = rz * rr if (j % 2) == 1 else dirz * rr
		patx.append(bx0); patz.append(bz0)
		var l1x: float = bx0; var l1z: float = bz0
		var l2x: float = bx0; var l2z: float = bz0
		var k: int = 1
		while k < nd - 1:
			patx.append(l1x * ca + l1z * sa); patz.append(-l1x * sa + l1z * ca)
			patx.append(l2x * ca - l2z * sa); patz.append(l2x * sa + l2z * ca)
			l1x = patx[patx.size() - 2]; l1z = patz[patz.size() - 2]
			l2x = patx[patx.size() - 1]; l2z = patz[patz.size() - 1]
			k += 2
		if (nd & 1) == 0:
			patx.append(l2x * ca - l2z * sa); patz.append(l2x * sa + l2z * ca)
	var cr: float = vmax * (1.0 - vel_bias)
	var resx: float = wx[i] * vel_bias; var resz: float = wz[i] * vel_bias
	var vmax2: float = (vmax + 0.001) * (vmax + 0.001)
	for dpt in depth_n:
		var minp: float = INF
		var bx: float = 0.0; var bz: float = 0.0
		for k in patx.size():
			var cx: float = resx + patx[k] * cr
			var cz: float = resz + patz[k] * cr
			if cx * cx + cz * cz > vmax2:
				continue
			var pen: float = _penalty(cx, cz, i, vmax, minp)
			if pen < minp:
				minp = pen; bx = cx; bz = cz
		resx = bx; resz = bz
		cr *= 0.5
	return Vector2(resx, resz)


## 范围内的候选邻居里挑最近的 max_nn 个，按由近到远（Detour getNeighbours 的上限 6）。
func _nearest(i: int, cands: PackedInt32Array) -> PackedInt32Array:
	if max_nn <= 0 or cands.size() <= max_nn:
		return cands
	var bd := PackedFloat64Array(); bd.resize(max_nn)
	var bi := PackedInt32Array(); bi.resize(max_nn)
	var cnt: int = 0
	for k in cands.size():
		var j: int = cands[k]
		var dx: float = px[j] - px[i]; var dz: float = pz[j] - pz[i]
		var d2: float = dx * dx + dz * dz
		if cnt == max_nn and d2 >= bd[max_nn - 1]:
			continue
		var pos: int = cnt
		while pos > 0 and bd[pos - 1] > d2:
			if pos < max_nn:
				bd[pos] = bd[pos - 1]; bi[pos] = bi[pos - 1]
			pos -= 1
		bd[pos] = d2; bi[pos] = j
		cnt = mini(cnt + 1, max_nn)
	return bi


func step(cm: Node, delta: float) -> void:
	var peds: Array = []
	for c in cm.get_children():
		if c is Node3D and c.get("ped_id") != null and not c.is_queued_for_deletion():
			peds.append(c)
	var n := peds.size()
	if n == 0:
		return
	px.resize(n); pz.resize(n); vx.resize(n); vz.resize(n); wx.resize(n); wz.resize(n)
	var moving := PackedByteArray(); moving.resize(n)
	var grid: Dictionary = {}
	for i in n:
		var p: Node3D = peds[i]
		var pos: Vector3 = p.global_position
		var vel: Vector3 = p.get("last_velocity")
		var want: Vector3 = p.get("_sfm_want")
		px[i] = pos.x; pz[i] = pos.z; vx[i] = vel.x; vz[i] = vel.z; wx[i] = want.x; wz[i] = want.z
		moving[i] = 1 if p.get("_sfm_move") else 0
		var key := Vector2i(int(floor(pos.x / SCELL)), int(floor(pos.z / SCELL)))
		var lst: PackedInt32Array = grid[key] if grid.has(key) else PackedInt32Array()
		lst.append(i)
		grid[key] = lst
	# 邻居表：nb = 打分用的（最近 max_nn 个），cl = 范围内全部（社会力用）
	nb.resize(n); cl.resize(n)
	var nb_r2: float = NB_R * NB_R
	for i in n:
		var ci := int(floor(px[i] / SCELL)); var cj := int(floor(pz[i] / SCELL))
		var all := PackedInt32Array()
		for gx in range(ci - 1, ci + 2):
			for gz in range(cj - 1, cj + 2):
				var arr: PackedInt32Array = grid.get(Vector2i(gx, gz), _empty)
				for k in arr.size():
					var j: int = arr[k]
					if j == i:
						continue
					var ddx: float = px[i] - px[j]; var ddz: float = pz[i] - pz[j]
					if ddx * ddx + ddz * ddz <= nb_r2:
						all.append(j)
		cl[i] = all
		nb[i] = _nearest(i, all)
	# 附近墙段：社会力的碰撞体线段网格（登记时外扩 1.5 m，只查所在格），定向成"人在正侧"，朝人平移 RADIUS
	_wseg.resize(n)
	if use_wall:
		var wr2: float = WALL_R * WALL_R
		var sgrid: Dictionary = sfm.get("_grid")
		var sx: PackedFloat64Array = sfm.get("_sx"); var sz: PackedFloat64Array = sfm.get("_sz")
		var ex: PackedFloat64Array = sfm.get("_ex"); var ez: PackedFloat64Array = sfm.get("_ez")
		for i in n:
			var out: Array = []
			if moving[i] == 1:
				var arr: PackedInt32Array = sgrid.get(Vector2i(int(floor(px[i] / 2.0)), int(floor(pz[i] / 2.0))), _empty)
				for k in arr.size():
					var s: int = arr[k]
					var ax: float = sx[s]; var az: float = sz[s]; var bx: float = ex[s]; var bz: float = ez[s]
					# triArea(位置, a, b) = (pos-a).x*(b-a).z - (b-a).x*(pos-a).z < 0 → 自己在背面 → 换向
					if (px[i] - ax) * (bz - az) - (bx - ax) * (pz[i] - az) < 0.0:
						var tx: float = ax; ax = bx; bx = tx
						var tz: float = az; az = bz; bz = tz
					var ux: float = bx - ax; var uz: float = bz - az
					var l: float = sqrt(ux * ux + uz * uz)
					if l < 1e-9:
						continue
					# snorm = (-uz, ux)/|u| 指向墙那一侧；平移到人这一侧 = 减 RADIUS*snorm
					var ox: float = RADIUS * uz / l; var oz: float = -RADIUS * ux / l
					var a2x: float = ax + ox; var a2z: float = az + oz; var b2x: float = bx + ox; var b2z: float = bz + oz
					var d2: float = _d2(px[i], pz[i], a2x, a2z, b2x, b2z)
					if d2 > wr2:
						continue
					out.append([a2x, a2z, b2x, b2z, 1 if d2 < 0.0001 else 0])
			_wseg[i] = out
	else:
		for i in n:
			_wseg[i] = []
	var _ctrl: Node = cm.get_tree().get_first_node_in_group("episode_controller")
	_dbg_t = float(_ctrl.get("_sim_time")) if _ctrl != null else -1.0
	_dbg_tick += 1
	# 目标速度 + 积分
	for i in n:
		if moving[i] == 0:
			peds[i].call("_on_velocity_computed", Vector3.ZERO)
			continue
		if sep_w > 0.0 and nb[i].size() > 0:
			var sx: float = 0.0; var sz: float = 0.0
			for j in nb[i]:
				var ddx: float = px[i] - px[j]; var ddz: float = pz[i] - pz[j]
				var d2: float = ddx * ddx + ddz * ddz
				if d2 < 0.00001:
					continue
				var wgt: float = sep_w * (1.0 - d2 / nb_r2)
				var inv: float = wgt / sqrt(d2)
				sx += ddx * inv; sz += ddz * inv
			wx[i] += sx / float(nb[i].size()); wz[i] += sz / float(nb[i].size())
			var wl: float = sqrt(wx[i] * wx[i] + wz[i] * wz[i])
			var wmax: float = sqrt((peds[i].get("_sfm_want") as Vector3).length_squared())
			if wl > wmax and wl > 1e-9:
				wx[i] *= wmax / wl; wz[i] *= wmax / wl
		var vmax: float = maxf(sqrt(wx[i] * wx[i] + wz[i] * wz[i]), 0.05)
		var need_sample: bool = (nb[i] as PackedInt32Array).size() > 0 or _wseg[i].size() > 0
		var _dbg_on: bool = _dbg.has("t0") and _dbg_t >= _dbg["t0"] and _dbg_t < _dbg["t1"] and (_dbg_tick % 10) == 0 and int(peds[i].get("ped_id")) in _dbg["ids"]
		if _dbg_on:
			_ws_cur = _wseg[i]
			var p0: float = _penalty(0.0, 0.0, i, vmax, INF)
			var pw: float = _penalty(wx[i], wz[i], i, vmax, INF)
			var info: String = ""
			for j in nb[i]:
				info += " 邻%d(距%.2f 速%.2f)" % [peds[j].get("ped_id"), sqrt((px[j] - px[i]) * (px[j] - px[i]) + (pz[j] - pz[i]) * (pz[j] - pz[i])), sqrt(vx[j] * vx[j] + vz[j] * vz[j])]
			for s in _wseg[i]:
				info += " 墙(距%.2f%s)" % [sqrt(_d2(px[i], pz[i], s[0], s[1], s[2], s[3])), " 贴着" if s[4] == 1 else ""]
			print("DBG t=%.2f 人%d 位(%.2f,%.2f) 期望(%.2f,%.2f)|%.2f| 当前(%.2f,%.2f) pen零=%.3f pen期望=%.3f |%s" % [_dbg_t, peds[i].get("ped_id"), px[i], pz[i], wx[i], wz[i], vmax, vx[i], vz[i], p0, pw, info])
			_ws_cur = []
		var tv: Vector2 = _sample(i, vmax) if need_sample else Vector2(wx[i], wz[i])
		if _dbg_on:
			_ws_cur = _wseg[i]
			print("DBG    → 选(%.2f,%.2f) pen=%.3f 排队=%s" % [tv.x, tv.y, _penalty(tv.x, tv.y, i, vmax, INF), peds[i].get("is_queued")])
			_ws_cur = []
		var ax: float = (tv.x - vx[i]) / tau
		var az: float = (tv.y - vz[i]) / tau
		# 社会力（人间）：心理斥力 + 贴身弹簧与摩擦，每对算一次，只作用在自己身上（对方那一份在它自己的循环里算）
		var list: PackedInt32Array = cl[i]
		var rb2: float = 2.0 * r_body
		for k in list.size():
			var j: int = list[k]
			var ddx: float = px[i] - px[j]; var ddz: float = pz[i] - pz[j]
			var d: float = sqrt(ddx * ddx + ddz * ddz)
			if d >= 2.0 and sfp_a <= 0.0:
				continue
			if d < 1e-4:
				d = 1e-4; ddx = 1e-4 if (i % 2) == 0 else -1e-4; ddz = 0.0
			var nx: float = ddx / d; var nz: float = ddz / d
			var ov: float = rb2 - d
			if sfp_a > 0.0:
				var fp: float = sfp_a * exp(ov / sfp_b)
				ax += fp * nx; az += fp * nz
			if ov > 0.0:
				var f: float = k_body * ov
				var dvt: float = (vx[j] - vx[i]) * (-nz) + (vz[j] - vz[i]) * nx
				var fr: float = minf(2000.0, mu * k_body / maxf(absf(dvt), 0.05)) * ov * dvt
				ax += f * nx - fr * nz
				az += f * nz + fr * nx
		var w: Vector2 = sfm.call("wall_force", px[i], pz[i])
		ax += w.x; az += w.y
		var am: float = sqrt(ax * ax + az * az)
		if am > a_max:
			ax *= a_max / am; az *= a_max / am
		var nvx: float = vx[i] + ax * delta
		var nvz: float = vz[i] + az * delta
		var sp: float = sqrt(nvx * nvx + nvz * nvz)
		if sp > vmax:
			nvx *= vmax / sp; nvz *= vmax / sp
		peds[i].call("_on_velocity_computed", Vector3(nvx, 0.0, nvz))
