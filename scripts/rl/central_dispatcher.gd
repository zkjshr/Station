class_name CentralDispatcher extends Node
## central_dispatch 第四臂(spec 2026-08-10 §2.3;算法升级 2026-08-11,用户给定
## 的"最优方案" = MAPPO 训练目标):每决策窗做一次 makespan 最小化列表调度。
## 目标:① 最早到达的人先把各出口容量占满(fill early);② 维持出口满状态不
## 空转(keep full);③ 所有出口尽量同一时间结束(balance makespan);④ 最大化
## 吞吐利用率。方法:每个出口维护 avail = 排空已承诺队列所需时间;行人完成时间
## = max(avail, 到达时间) + 1/rate(到达早于出口空→排队;出口先空→空转等待),
## 最早到达者优先,每次把人分给"能让它最晚结束时间最小"的出口 → 全局趋向同时
## 收工。这是系统最优的强贪心代理(非严格最优解);排队 = 已承诺,不碰。

@export var crowd_manager: CrowdManager

const HYSTERESIS := 0.95  # 仅当最优完成时间 < 当前 × 此值才改派(防跨窗振荡)


## 每决策窗首(episode_controller 开 flag 时)跑一次。
func reassign() -> void:
	if crowd_manager == null:
		return
	var nav_map: RID = crowd_manager.get_world_3d().navigation_map
	var exit_ids := []
	var markers := []
	var rates := []
	var avail := []  # avail[e] = 排空 exit e 已承诺(real FIFO)队列所需时间
	for m in get_tree().get_nodes_in_group("exit_zones"):
		var eid: String = m.get_meta("exit_id")
		exit_ids.append(eid)
		markers.append(m)
		var rate := maxf(float(m.get_meta("exit_width", SimParams.EXIT_WIDTH_DEFAULT))
			* SimParams.SPECIFIC_FLOW, 0.01)
		rates.append(rate)
		avail.append(float(crowd_manager.exit_queues.get(eid, []).size()) / rate)
	# 候选 = 未排队 alive 行人,按"最早到达任意出口的时间"升序 → 先排近的人,
	# 让每个出口尽早开始满负荷服务(fill early)。
	var cands := []
	for c in crowd_manager.get_children():
		if not (c is Pedestrian) or c.is_queued_for_deletion() or c.is_queued:
			continue
		var dists := []
		var min_eta := INF
		for m in markers:
			var d := _path_len(nav_map, c.global_position, m.global_position)
			dists.append(d)
			min_eta = minf(min_eta, d / c.speed)
		cands.append({"ped": c, "dists": dists, "min_eta": min_eta})
	cands.sort_custom(func(a, b): return a["min_eta"] < b["min_eta"])
	for cd in cands:
		var p: Pedestrian = cd["ped"]
		var arrivals := []  # arrivals[e] = 行人走到 exit e 的时间(相对现在)
		for e in exit_ids.size():
			arrivals.append(cd["dists"][e] / p.speed)
		var best := choose(arrivals, avail, rates)
		var chosen := best
		var cur := _exit_index(exit_ids, p.target_exit_id)
		if cur >= 0 and cur != best:
			var fin_cur := maxf(float(avail[cur]), float(arrivals[cur])) + 1.0 / float(rates[cur])
			var fin_best := maxf(float(avail[best]), float(arrivals[best])) + 1.0 / float(rates[best])
			if fin_best >= fin_cur * HYSTERESIS:
				chosen = cur  # 滞回:改善不显著则保持现状
		# 提交:该行人占用 chosen 出口的一个服务槽,avail 推进到其完成时间
		avail[chosen] = maxf(float(avail[chosen]), float(arrivals[chosen])) + 1.0 / float(rates[chosen])
		p.forced = true
		if exit_ids[chosen] != p.target_exit_id:
			p.set_exit_target(exit_ids[chosen], markers[chosen].global_position)


## 出口选择(纯函数,可单测):服务开始 = max(avail[e], arrivals[e])(行人到了
## 但出口未空要排队;出口先空则空转等待),完成 = start + 1/rate。选完成最早的
## 出口 → 使该出口的最晚结束时间最小,全局趋向所有出口统一时间收工。
static func choose(arrivals: Array, avail: Array, rates: Array) -> int:
	var best := 0
	var best_fin := INF
	for e in arrivals.size():
		var fin := maxf(float(avail[e]), float(arrivals[e])) + 1.0 / maxf(float(rates[e]), 0.01)
		if fin < best_fin:
			best_fin = fin
			best = e
	return best


static func _path_len(nav_map: RID, from: Vector3, to: Vector3) -> float:
	var path := NavigationServer3D.map_get_path(nav_map, from, to, true)
	var L := 0.0
	for i in range(1, path.size()):
		L += path[i - 1].distance_to(path[i])
	return L


static func _exit_index(exit_ids: Array, target: String) -> int:
	for i in exit_ids.size():
		if exit_ids[i] == target:
			return i
	return -1
