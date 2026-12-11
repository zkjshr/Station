class_name WorldRPCServer extends Node
## Unified world-manipulation RPC: ONE TCP/NDJSON channel carrying scene-property
## edits, HUD sync, and the episode plane. Scene/HUD methods are answered inline;
## episode methods are delegated to the scene's EpisodeController (step is async).
## process_mode ALWAYS so the server keeps responding while the tree is paused.

var _server := TCPServer.new()
var _peers: Array[StreamPeerTCP] = []
var _buffers: Dictionary = {}  # peer -> String (partial line accumulator)
var _pending_peer: StreamPeerTCP = null  # single outstanding async episode step
var _pending_id: Variant = null
var _stuck_prev: Dictionary = {}  # ped_id -> Vector3(卡点探测快照)

func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	SimParams.TIME_SCALE = _resolve_time_scale()
	Engine.time_scale = SimParams.TIME_SCALE
	SimParams.MAX_EPISODE_TIME_OVERRIDE = _resolve_max_episode_time()
	SimParams.EXIT_CLOSURE_ENABLED = OS.get_cmdline_user_args().has("--exit-closure")
	var port := _resolve_port()
	var err := _server.listen(port)
	if err != OK:
		push_warning("WorldRPC: cannot listen on port %d (err %d)" % [port, err])
	else:
		print("WorldRPC: listening on %d" % port)

func _resolve_port() -> int:
	# Multi-instance: `-- --rpc-port N` (Godot user args come after `--`).
	var args := OS.get_cmdline_user_args()
	for i in args.size():
		if args[i] == "--rpc-port" and i + 1 < args.size():
			var v: String = args[i + 1]
			if v.is_valid_int():
				return int(v)
			push_warning("WorldRPC: ignoring non-integer --rpc-port value %r" % v)
	return SimParams.RPC_PORT

func _resolve_time_scale() -> float:
	# `-- --time-scale K` (user args after `--`). Default 1.0 = real-time.
	var args := OS.get_cmdline_user_args()
	for i in args.size():
		if args[i] == "--time-scale" and i + 1 < args.size():
			var v: String = args[i + 1]
			if v.is_valid_float():
				return maxf(float(v), 0.01)
			push_warning("WorldRPC: ignoring non-numeric --time-scale value %r" % v)
	return 1.0

func _resolve_max_episode_time() -> float:
	# `-- --max-episode-time S`(sim-秒)。>0 时预算=物理秒,与 time_scale 解耦。
	var args := OS.get_cmdline_user_args()
	for i in args.size():
		if args[i] == "--max-episode-time" and i + 1 < args.size():
			var v: String = args[i + 1]
			if v.is_valid_float():
				return maxf(float(v), 1.0)
			push_warning("WorldRPC: ignoring non-numeric --max-episode-time value %r" % v)
	return 0.0

func _process(_delta: float) -> void:
	while _server.is_connection_available():
		var peer := _server.take_connection()
		peer.set_no_delay(true)  # 关 Nagle:NDJSON 大响应分多段时与对端
		# 延迟 ACK 互锁,Windows 环回实测每步白等数百 ms(2026-10-22)
		_peers.append(peer)
		_buffers[peer] = ""
	for peer in _peers.duplicate():
		peer.poll()
		if peer.get_status() != StreamPeerTCP.STATUS_CONNECTED:
			_peers.erase(peer)
			_buffers.erase(peer)
			continue
		var avail: int = peer.get_available_bytes()
		if avail > 0:
			_buffers[peer] += peer.get_utf8_string(avail)
			_drain(peer)

func _drain(peer: StreamPeerTCP) -> void:
	var buf: String = _buffers[peer]
	var idx := buf.find("\n")
	while idx >= 0:
		var line := buf.substr(0, idx)
		buf = buf.substr(idx + 1)
		idx = buf.find("\n")
		if not line.strip_edges().is_empty():
			_handle_line(peer, line)
	_buffers[peer] = buf

func _handle_line(peer: StreamPeerTCP, line: String) -> void:
	var msg: Variant = JSON.parse_string(line)
	if not msg is Dictionary or not msg.has("method"):
		_send(peer, {"id": null, "error": "bad request"})
		return
	var id: Variant = msg.get("id")
	var method: String = String(msg["method"])
	var params: Dictionary = msg.get("params", {})
	match method:
		"set_property", "set_transform":
			_send(peer, {"id": id, "result": _scene_plane(method, params)})
		"describe", "reset", "observe", "scheduling_state", "step", "close_exit", "diag", "stuck_scan":
			_episode_plane(peer, id, method, params)
		"ui_sync":
			_send(peer, {"id": id, "result": _demo_hud_sync(params)})
		_:
			_send(peer, {"id": id, "error": "not implemented: %s" % method})

func _send(peer: StreamPeerTCP, obj: Dictionary) -> void:
	peer.put_data((JSON.stringify(obj) + "\n").to_utf8_buffer())

# --- Scene-manipulation plane (inline) ---

## Visual demo HUD sync (spec 2026-08-10 §3): Python pushes current policy
## name/seed/center; returns the user's one-click switch request ("" = none).
## Inline plane: safe while the episode tree is paused. No HUD (headless) = "".
func _demo_hud_sync(params: Dictionary) -> Dictionary:
	for hud in get_tree().get_nodes_in_group("demo_hud"):
		hud.set_info(String(params.get("policy", "")), int(params.get("seed", -1)),
			params.get("center", []))
		return {"requested": hud.take_requested()}
	return {"requested": ""}

func _scene_plane(method: String, params: Dictionary) -> Dictionary:
	var node := _node_for_id(String(params.get("id", "")))
	if node == null:
		return {"ok": false, "error": "unknown semantic id"}
	match method:
		"set_property":
			node.set(String(params.get("key", "")), params.get("value"))
		"set_transform":
			var pos: Array = params.get("pos", [0, 0, 0])
			var rot: Array = params.get("rot", [0, 0, 0])
			node.position = Vector3(pos[0], pos[1], pos[2])
			node.rotation = Vector3(rot[0], rot[1], rot[2])
	return {"ok": true}

func _node_for_id(semantic_id: String) -> Node3D:
	var obj := Semantics.get_object(semantic_id)
	if obj == null or obj.node_path == NodePath():
		return null
	return get_node_or_null(obj.node_path) as Node3D

# --- In-episode plane (describe/reset/observe inline; step async) ---

func _episode_plane(peer: StreamPeerTCP, id: Variant, method: String, params: Dictionary) -> void:
	var ctrl := _episode_controller()
	if ctrl == null:
		_send(peer, {"id": id, "error": "no episode controller in scene"})
		return
	match method:
		"describe":
			_send(peer, {"id": id, "result": ctrl.describe()})
		"stuck_scan":
			# 卡点探测(2026-10-24):两次调用间位移<0.5m 的行人聚簇(1m 格),
			# 每簇给 navmesh 最近距离 + 点穿刺到的碰撞体名(空气墙定位)。
			var cm2: Node = ctrl.crowd_manager
			if cm2 == null:
				_send(peer, {"id": id, "error": "no crowd manager"})
				return
			var snap: Dictionary = {}
			for p in cm2.get_children():
				if p is Node and p.get("_sign_state") != null:
					snap[int(p.get("ped_id"))] = p.get("global_position")
			if _stuck_prev.is_empty():
				_stuck_prev = snap
				_send(peer, {"id": id, "result": {"phase": "baseline", "n": snap.size()}})
				return
			var clusters: Dictionary = {}
			for pid in snap:
				if _stuck_prev.has(pid):
					var a: Vector3 = snap[pid]
					var b: Vector3 = _stuck_prev[pid]
					if a.distance_to(b) < 0.5:
						var key := "%d,%d" % [int(round(a.x)), int(round(a.z))]
						if not clusters.has(key):
							clusters[key] = {"n": 0, "x": a.x, "z": a.z, "moved": []}
						clusters[key]["n"] += 1
						clusters[key]["moved"].append(snappedf(a.distance_to(b), 0.01))
			_stuck_prev = snap
			# 残留明细(alive<=20 时逐人,定位终局卡人成因)
			var residue: Array = []
			if snap.size() <= 20:
				for p in cm2.get_children():
					if p is Node and p.get("_sign_state") != null:
						var ag: Node = p.get("_nav")
						residue.append({
							"id": int(p.get("ped_id")),
							"pos": [snappedf(p.global_position.x, 0.1),
									snappedf(p.global_position.z, 0.1)],
							"target": str(p.get("target_exit_id")),
							"queued": bool(p.get("is_queued")),
							"nav_fin": bool(ag.call("is_navigation_finished")) if ag != null else null,
						})
			var out: Array = []
			var nmap2: RID = get_tree().root.get_world_3d().navigation_map
			var space := get_tree().root.get_world_3d().direct_space_state
			for key in clusters:
				var c: Dictionary = clusters[key]
				if c["n"] < 2:
					continue
				var p3 := Vector3(c["x"], 0.5, c["z"])
				var cp := NavigationServer3D.map_get_closest_point(nmap2, p3)
				var pq := PhysicsPointQueryParameters3D.new()
				pq.position = Vector3(c["x"], 1.0, c["z"])
				pq.collide_with_areas = false
				var hits := space.intersect_point(pq, 4)
				var cols: Array = []
				for h in hits:
					var col: Node = h.get("collider")
					if col != null:
						cols.append(col.name)
				out.append({"x": snappedf(c["x"], 0.1), "z": snappedf(c["z"], 0.1),
						"n": c["n"], "nav_d": snappedf(p3.distance_to(cp), 0.01),
						"cols": cols})
			out.sort_custom(func(u, v): return u["n"] > v["n"])
			_send(peer, {"id": id, "result": {"alive": snap.size(),
					"stuck_clusters": out, "residue": residue}})
			return
		"diag":
			# 诊断(2026-10-23 标识遵从实验):牌面真实内容+行人目标分布+计数,
			# 全部读游戏内存,避免 obs 槽位/统计口径的二次解释。
			var dg := {"signs": {}, "ped_targets": {}, "ped_states": {},
					"evacuated": 0, "alive": 0, "per_exit": {}}
			for s in get_tree().get_nodes_in_group("evac_signs"):
				dg["signs"][String(s.name)] = s.target_exit
			for n in get_tree().get_nodes_in_group("exit_zones"):
				dg["per_exit"][str(n.get_meta("exit_id"))] = 0
			var cm: Node = ctrl.crowd_manager
			if cm != null:
				dg["evacuated"] = cm.evacuated_count
				dg["alive"] = cm.alive_count
				# 排队数(2026-11-07): exit_queues 是真实 FIFO 队列,与
				# evacuated_per_exit(已疏散)是两个量,必须分开暴露。
				dg["queues"] = {}
				for eid in cm.exit_queues:
					dg["queues"][str(eid)] = int(cm.exit_queues[eid].size())
				var sb: Node = ctrl.station_builder
				if sb != null:
					var zl := []
					for z in sb.spawn_zones:
						zl.append([snappedf(z.position.x, 0.1), snappedf(z.position.y, 0.1),
								snappedf(z.end.x, 0.1), snappedf(z.end.y, 0.1)])
					dg["spawn_zones"] = zl
					# 精确障碍脚印(2026-11-07): RvoObstacles 逐对象导出
					# (多边形顶点+图层),渲染层按图层着色与 Godot 场景 1:1
					var rvo := sb.get_node_or_null("RvoObstacles")
					if rvo != null:
						var polys: Array = []
						for ob in rvo.get_children():
							if ob is NavigationObstacle3D:
								# vertices 是节点局部坐标,转世界坐标
								var wxz: Array = []
								for v in ob.vertices:
									var wv: Vector3 = ob.global_transform * v
									wxz.append([snappedf(wv.x, 0.05), snappedf(wv.z, 0.05)])
								polys.append({"layer": str(ob.get_meta("layer", "?")),
										"pts": wxz})
						dg["obstacle_polys"] = polys
						dg["obstacle_count"] = polys.size()
					if sb.has_meta("hot_rect"):
						var hr: Rect2 = sb.get_meta("hot_rect")
						dg["hot_rect"] = [hr.position.x, hr.position.y,
								hr.end.x, hr.end.y]
				for pe in cm.evacuated_per_exit:
					dg["per_exit"][pe] = int(cm.evacuated_per_exit[pe])
				for p in cm.get_children():
					if p is Node and p.get("_sign_state") != null:
						var t := str(p.get("target_exit_id"))
						dg["ped_targets"][t] = dg["ped_targets"].get(t, 0) + 1
						var st := int(p.get("_sign_state"))
						var sk: String = "?"
						if st >= 0 and st <= 2:
							sk = ["SEEK", "APPROACH", "GUIDED"][st]
						dg["ped_states"][sk] = dg["ped_states"].get(sk, 0) + 1
						var pp: Vector3 = p.get("global_position")
						if sb != null and sb.floor_size.x > 1.0:
							if absf(pp.x) > sb.floor_size.x * 0.5 - 6.0 \
									or absf(pp.z) > sb.floor_size.y * 0.5 - 6.0:
								dg["edge_n"] = int(dg.get("edge_n", 0)) + 1
			# navmesh 探针(2026-10-24 避障排查):座椅区/空地 closest-point 距离。
			# 座椅点距离≈0 = navmesh 覆盖座椅 = 障碍未进烘焙(行人路径穿椅)。
			var nav := {}
			var nmap: RID = get_tree().root.get_world_3d().navigation_map
			# 连通性探针:厅中心 -> 各出口 marker 的 nav 路径(空=断连)
			var center := NavigationServer3D.map_get_closest_point(nmap, Vector3.ZERO)
			for m2 in get_tree().get_nodes_in_group("exit_zones"):
				var eid := str(m2.get_meta("exit_id"))
				var mp := NavigationServer3D.map_get_closest_point(
						nmap, m2.global_position + Vector3(0, 0.5, 0))
				var path := NavigationServer3D.map_get_path(nmap, center, mp, true)
				nav["path_" + eid] = path.size()
			for probe in [Vector3(-14, 0.5, 12), Vector3(14, 0.5, -12),
					Vector3(0, 0.5, 24), Vector3(0, 0.5, 0), Vector3(-18, 0.5, 45)]:
				var cp := NavigationServer3D.map_get_closest_point(nmap, probe)
				nav["(%s)" % [probe]] = snappedf(probe.distance_to(cp), 0.01)
			dg["nav_probe"] = nav
			_send(peer, {"id": id, "result": dg})
			return
		"observe":
			_send(peer, {"id": id, "result": ctrl.observe()})
		"scheduling_state":
			_send(peer, {"id": id, "result": ctrl.scheduling_state()})
		"close_exit":
			_send(peer, {"id": id, "result": ctrl.close_exit(
				String(params.get("exit_id", "")), bool(params.get("open", false)))})
		"reset":
			_send(peer, {"id": id, "result": ctrl.request_reset(int(params.get("seed", 0)), int(params.get("max_pedestrians", -1)), int(params.get("hot_block", -1)))})
		"step":
			if _pending_peer != null:
				_send(peer, {"id": id, "error": "an episode step is already in flight"})
				return
			_pending_peer = peer
			_pending_id = id
			ctrl.request_step(params.get("actions", {}))

func _episode_controller() -> Node:
	var c := get_tree().get_first_node_in_group("episode_controller")
	if c != null and not c.completed.is_connected(_on_episode_completed):
		c.completed.connect(_on_episode_completed)
	return c

func _on_episode_completed(result: Dictionary) -> void:
	if _pending_peer != null:
		_send(_pending_peer, {"id": _pending_id, "result": result})
		_pending_peer = null
		_pending_id = null
