class_name TrainDispatch extends Node
## 车次时刻表驱动的检票口人群事件模型(2026-10-20)。
## 数据:hongqiao_gate_schedule.json(python 从 IP138 时刻表合成:
## 804 常规日车次 → 30 检票口贪心分配,16编双开A+B/8编单开,检票窗
## 始发前20分/过路前10分开始、开车前5分停止)。
## 几何:运行时从 "interactive_检票闸机" 组反查闸机条(名字已带
## 进站口NA·NB 编号)→ 聚集条带 = 闸机条向候车厅方向延伸,同号 A/B
## 两侧同时激活形成非均质分布。clock:ops 分钟,sim 秒 ×clock_rate 推进。

const SCHEDULE_PATH := "res://stages/rhino/hongqiao_gate_schedule.json"
const STRIP_LEN := 12.0     ## 条带向厅内延伸深度(m)
const STRIP_HALF_W := 7.0   ## 条带横向半宽(σ≈5m 的可视包络)
const LANE_OFF := 1.75      ## 块内双号 lane 偏移(偶号=东 lane +)

## 运营时钟加速:1 sim 秒 = clock_rate ops 秒(默认 60 → 1 分钟/秒)。
@export var clock_rate: float = 60.0
## 运营起始时刻(ops 分钟,默认 06:00)。
@export var start_min: float = 360.0
## 单趟演示:只保留该车次,时钟自动跳到其聚集窗前 3 分钟。
var only_train: String = ""

var ops_min: float = 0.0
var trains: Array = []
var _turnstiles := {}    ## 名字 -> {rect, pos, side, gates}
var _gate_idx := {}      ## "g<口>_<A/B>" -> 闸机记录
var _strips := {}        ## "g<口>_<A/B>" -> 聚集条带 Rect2


func setup() -> void:
	ops_min = start_min
	var f := FileAccess.open(SCHEDULE_PATH, FileAccess.READ)
	if f == null:
		push_error("TrainDispatch: 找不到 %s" % SCHEDULE_PATH)
		return
	var data: Dictionary = JSON.parse_string(f.get_as_text())
	trains = data.get("trains", [])
	if only_train != "":
		var kept: Array = []
		for t in trains:
			if str(t["train"]) == only_train:
				kept.append(t)
		trains = kept
		if not trains.is_empty():
			start_min = float(trains[0]["gather"]) - 3.0
	_collect_turnstiles()
	print("TrainDispatch: 车次 %d | 闸机 %d | 条带 %d | 时钟 %02d:%02d 起步"
			% [trains.size(), _turnstiles.size(), _strips.size(),
			int(start_min) / 60, int(start_min) % 60])


func tick(delta: float) -> void:
	ops_min += delta * clock_rate / 60.0


func hhmm(m: float) -> String:
	return "%02d:%02d" % [int(m) / 60 % 24, int(m) % 60]


## 车次在 ops 分钟 m 的阶段:"gather"/"checkin"/"rush"/""。
func phase_of(t: Dictionary, m: float) -> String:
	if t["gather"] <= m and m < t["checkin"]:
		return "gather"
	if t["checkin"] <= m and m < t["stop"]:
		return "checkin"
	if t["stop"] <= m and m < t["dep_min"]:
		return "rush"
	return ""


## 当前处于指定阶段的车次列表。
func events_in(phase: String, m: float = -1.0) -> Array:
	if m < 0.0:
		m = ops_min
	var out: Array = []
	for t in trains:
		if phase_of(t, m) == phase:
			out.append(t)
	return out


## 闸机记录(名字/rect/pos),g=口号 1..30,side="A"/"B"。
func turnstile_for(gate: int, side: String) -> Dictionary:
	return _gate_idx.get("g%d_%s" % [gate, side], {})


## 聚集条带(g=口号,side)。
func strip_for(gate: int, side: String) -> Rect2:
	return _strips.get("g%d_%s" % [gate, side], Rect2())


## 从场景闸机组建几何:北排条带向 +z(厅心),南排向 -z,东端向 -x,西端向 +x。
func _collect_turnstiles() -> void:
	for n in get_tree().get_nodes_in_group("interactive_检票闸机"):
		var mi: MeshInstance3D = n
		if mi.mesh == null:
			continue
		var a: AABB = mi.global_transform * mi.mesh.get_aabb()
		var r := Rect2(a.position.x, a.position.z, a.size.x, a.size.z)
		var nm := str(mi.name)                      # 如 进站口2A·3A / 进站口30B
		var side := "A" if nm.find("A") >= 0 else "B"
		var gates := _gates_of(nm)
		var rec := {"rect": r, "pos": Vector3(a.get_center().x, 0.0, a.get_center().z),
				"side": side, "name": nm, "gates": gates}
		_turnstiles[nm] = rec
		for g in gates:
			_gate_idx["g%d_%s" % [g, side]] = rec
			_strips["g%d_%s" % [g, side]] = _strip_of(r, g)
	# 双号块的条带按 lane 细分中心:偶号东 lane(+),奇号西 lane(-)
	# (在 _strip_of 内处理)。


func _gates_of(nm: String) -> Array:
	var out: Array = []
	for seg in nm.replace("进站口", "").split("·"):
		var num := ""
		for ch in seg:
			if ch.is_valid_int():
				num += ch
			else:
				break
		if num.is_valid_int():
			out.append(int(num))
	return out


func _strip_of(r: Rect2, gate: int) -> Rect2:
	var cx := r.get_center().x
	var cz := r.get_center().y
	# 块内 lane 中心修正(仅主排双号块)
	if gate >= 2 and gate <= 29:
		cx += LANE_OFF if gate % 2 == 0 else -LANE_OFF
	if r.size.x < r.size.y:
		# 东西端(条带竖向):东端向 -x,西端向 +x
		if cx > 0:
			return Rect2(r.position.x - STRIP_LEN, cz - STRIP_HALF_W,
					STRIP_LEN, STRIP_HALF_W * 2.0)
		return Rect2(r.end.x, cz - STRIP_HALF_W, STRIP_LEN, STRIP_HALF_W * 2.0)
	# 主排(条带横向):北排向 +z,南排向 -z
	if cz < 0:
		return Rect2(cx - STRIP_HALF_W, r.end.y, STRIP_HALF_W * 2.0, STRIP_LEN)
	return Rect2(cx - STRIP_HALF_W, r.position.y - STRIP_LEN,
			STRIP_HALF_W * 2.0, STRIP_LEN)
