class_name HongqiaoStationBuilder extends StationBuilder
## hongqiao.blend 复刻模型的 mesh 直驱构建(2026-10-15,同日修订:行走面回零)。
## 继承 StationBuilder:完整保留 built 信号 / exits / gates / spawn_zones /
## floor_size 契约,StationSemantics·CrowdManager·EpisodeController 的类型化
## 引用不变;仅替换构建遍历——复刻模型按
## HongqiaoModel/<顶层组(F1/F2/默认)>/<图层>/<物件_N>(MeshInstance3D)
## 组织(Blender FBX 保留的 Rhino 图层层级),而非旧 DetailRoot 的
## "一层平铺 + 预置 metadata"。
##
## 行走面回零(2026-10-15 用户报告"模型底面悬浮,人物在 y=0 刷新"):
## 复刻模型的可行走站厅地面顶面在世界 y≈13.9 m(Rhino 全部视图目标点
## z=13900 同源),而 CrowdManager 出生 / Player / 出口 / 牌沿用旧场景约定
## 在 y=0。构建第一步把模型实例整体下移,使站厅地面顶面精确落回 y=0;
## 层级/空间判定全部在实例局部坐标里做,重复构建幂等。
## 站厅地面 = XZ 面积达最大面积 60% 以上的大板中,"顶面最贴近可交互
## 构件(座椅等)底部中位数之下"的那块——排除悬在 ~29 m 的屋面板与
## 沉在下方的广场底板。
##
## 可交互构件逻辑:命中 interactive_layers 白名单的图层,其下每个物件打
## layer / AI_Name / AI_Description 元数据,加入 "interactive" 与
## "interactive_<图层>" 组,并注册进 Semantics(klass = 图层名)。注册延迟
## 一帧执行,避开 StationSemantics._register 的 clear()(它只认 builder
## 生成的 MeshInstance3D / 出口 / 门 / 牌)。
## navmesh:沿用父类口径(SimParams 尺寸 + 解析碰撞形状),运行期同步烘焙;
## 出口 = 图层"出入口"物件外缘中最贴近场地边界的一侧。

## 可交互图层白名单(站内服务设施,行人 / LLM 旅程代理可交互)。
@export var interactive_layers: Array[String] = [
	"检票闸机", "检票口", "自动售票", "售票处", "问询服务台",
	"行李寄存", "投币电话", "ATM机", "饮水处", "卫生间", "无障碍卫生间",
	"商铺", "志愿者服务", "值班站长室", "功能性设施", "候车座椅", "候车",
]

## 图层 → AI_Description(缺省 "车站<图层>设施")。
@export var layer_descriptions: Dictionary = {
	"检票闸机": "铁路检票闸机,乘客在此刷卡/扫码检票进站",
	"检票口": "检票口通道,连接候车区与站台",
	"自动售票": "自动售票机,支持扫码与现金购票",
	"售票处": "人工售票窗口",
	"问询服务台": "车站问询服务台,提供乘车咨询",
	"行李寄存": "行李寄存柜",
	"投币电话": "公共投币电话",
	"ATM机": "自助银行 ATM 机",
	"饮水处": "公共饮水处",
	"卫生间": "公共卫生间",
	"无障碍卫生间": "无障碍卫生间",
	"商铺": "站内商铺(便利店/餐饮等)",
	"志愿者服务": "志愿者服务站,提供引导帮助",
	"值班站长室": "值班站长室",
	"功能性设施": "车站功能性设施(设备/服务用房)",
	"候车座椅": "候车座椅,供旅客休息候车",
	"候车": "候车区设施",
}

## 检票口编号映射(2026-10-18 从 hongqiao_attributes.json + gate_mapping.json 索引回填,
## 物件_N = hq_(N-2))。运行时 _tag_interactive 挂到节点 metadata + 节点改名。
## 2026-10-18 按官方总布局图矫正:自东向西 2..29 —— 东区 2-9 / 中区 10-19 /
## 西区 20-29 与官方三候车区一致;每块 7m 通道 = 同侧两个检票口并排(东 lane 低号)。
## 2026-10-19 用户裁决 A/B 语义:A=北排、B=南排,同一编号南北相对(如 28A 北 ↔
## 28B 南);同块两号同侧并排(28A·29A 同在北排)。西端两岛相对:北岛=检票口30A,
## 南岛=检票口30B(Rhino 原 AI_Name 的 30A/30B 南北画反,此处已纠正;模型无检票口1)。
const GATE_NUMBERS := {
	"123": {"gate_number": "检票口30B", "ai_name": "西侧检票口30A", "ai_id": "aac3badd-8ec9-4e44-8946-466a2b1d2070"},
	"125": {"gate_number": "检票口30A", "ai_name": "西侧检票口30B", "ai_id": "c97d93f4-1db5-422b-b990-dc55e3774488"},
	"126": {"gate_number": "检票口2A·3A", "ai_name": "东侧检票口A", "ai_id": "c812bd52-a390-4540-b779-1ee574718786"},
	"138": {"gate_number": "检票口4A·5A", "ai_name": "东侧检票口A", "ai_id": "e9b748a0-48e0-412a-8137-813126850155"},
	"137": {"gate_number": "检票口6A·7A", "ai_name": "东侧检票口H", "ai_id": "9108af2f-fb2e-439a-b2eb-3fbaf9fdf335"},
	"136": {"gate_number": "检票口8A·9A", "ai_name": "东侧检票口G", "ai_id": "4e53b9f0-d884-466d-8997-793c5a20ea2f"},
	"127": {"gate_number": "检票口10A·11A", "ai_name": "东侧检票口B", "ai_id": "a90d85e5-80e5-4694-92b3-e7692f9b7f51"},
	"128": {"gate_number": "检票口12A·13A", "ai_name": "东侧检票口C", "ai_id": "bc70a68b-ea45-4c76-935b-7dedfe2cf367"},
	"130": {"gate_number": "检票口14A·15A", "ai_name": "东侧检票口D", "ai_id": "74bfd786-f9b6-4eb1-abbc-b949971929f1"},
	"134": {"gate_number": "检票口16A·17A", "ai_name": "东侧检票口F", "ai_id": "e6df0d3e-bac9-41bd-9870-c54ed98f17ea"},
	"132": {"gate_number": "检票口18A·19A", "ai_name": "东侧检票口E", "ai_id": "2e682023-f973-4717-ada6-91a39a6e80f0"},
	"146": {"gate_number": "检票口20A·21A", "ai_name": "西侧检票口E", "ai_id": "b9cd7c61-b64b-4a77-b484-dece3bc07f68"},
	"145": {"gate_number": "检票口22A·23A", "ai_name": "西侧检票口D", "ai_id": "8400bfc0-f723-440e-a603-106de37527f4"},
	"144": {"gate_number": "检票口24A·25A", "ai_name": "西侧检票口C", "ai_id": "ebab9f42-c5d7-4bc8-888d-1339e0ea338b"},
	"141": {"gate_number": "检票口26A·27A", "ai_name": "西侧检票口A", "ai_id": "9bd2172e-e72a-411b-b2a5-519ed683c512"},
	"143": {"gate_number": "检票口28A·29A", "ai_name": "西侧检票口B", "ai_id": "6b54fafa-74ec-4262-a6e1-9c15c454667d"},
	"246": {"gate_number": "检票口2B·3B", "ai_name": "检票口B4", "ai_id": "1cf82d15-e1a2-4aec-9115-9a07d48ffb6e"},
	"157": {"gate_number": "检票口4B·5B", "ai_name": "检票口B2", "ai_id": "6a861cbf-f8ea-4000-bb28-dbc9bb7d2d64"},
	"158": {"gate_number": "检票口6B·7B", "ai_name": "检票口B3", "ai_id": "b22755ed-ff55-4e94-9730-4416c8226d8b"},
	"156": {"gate_number": "检票口8B·9B", "ai_name": "检票口B1", "ai_id": "ae261d5d-bfbc-4580-869d-94b87bfaa9e9"},
	"147": {"gate_number": "检票口10B·11B", "ai_name": "南侧检票口A", "ai_id": "b8381e4a-2b6f-465a-adcb-77d58b878269"},
	"148": {"gate_number": "检票口12B·13B", "ai_name": "南侧检票口B", "ai_id": "9e5a57bd-6a79-44c6-a3ff-658655de995d"},
	"150": {"gate_number": "检票口14B·15B", "ai_name": "南侧检票口C", "ai_id": "33eed424-9646-40f7-b2bd-4b2260152f49"},
	"154": {"gate_number": "检票口16B·17B", "ai_name": "检票口A1", "ai_id": "a6d643de-b717c-417c-bb7e-12fe2f87b3b4"},
	"152": {"gate_number": "检票口18B·19B", "ai_name": "南侧检票口D", "ai_id": "fc08e4a7-2c2f-4b2c-90c6-4f559a4cfbe1"},
	"165": {"gate_number": "检票口20B·21B", "ai_name": "检票口A5", "ai_id": "ba01c8d8-8f38-42e7-b6e3-3510ffc8dfb4"},
	"164": {"gate_number": "检票口22B·23B", "ai_name": "检票口A4", "ai_id": "128f3583-9aa1-4b4a-b6ba-cb43e8d4e333"},
	"163": {"gate_number": "检票口24B·25B", "ai_name": "检票口A3", "ai_id": "1fe6338a-76e3-473a-b111-5e1eb2124277"},
	"166": {"gate_number": "检票口26B·27B", "ai_name": "检票口A6", "ai_id": "4b39d641-1759-408c-a29a-40a2b0b992b9"},
	"162": {"gate_number": "检票口28B·29B", "ai_name": "检票口A2", "ai_id": "c91016c6-7955-4264-8b5f-9589b8a2c3b5"},
}

## 闸机(进站口)编号:键 = 物件_N 数字,值 = 进站口号。
## 2026-10-19 按 plan_dump 场景实测坐标生成:北排 z≈-33.5、南排 z≈+27.7、
## 东端墙 x≈180(1A 北/1B 南)、西端 x≈-173(30A 北/30B 南)。
const TURNSTILE_NUMBERS := {
	"1": "进站口1A", "2": "进站口1B",
	"124": "进站口30A", "122": "进站口30B",
	"184": "进站口2A·3A", "183": "进站口4A·5A", "182": "进站口6A·7A",
	"181": "进站口8A·9A", "180": "进站口10A·11A", "179": "进站口12A·13A",
	"178": "进站口14A·15A", "177": "进站口16A·17A", "176": "进站口18A·19A",
	"175": "进站口20A·21A", "174": "进站口22A·23A", "173": "进站口24A·25A",
	"172": "进站口26A·27A", "171": "进站口28A·29A",
	"197": "进站口4B·5B", "196": "进站口6B·7B", "195": "进站口8B·9B",
	"194": "进站口10B·11B", "193": "进站口12B·13B", "192": "进站口14B·15B",
	"191": "进站口16B·17B", "190": "进站口18B·19B", "189": "进站口20B·21B",
	"188": "进站口22B·23B", "187": "进站口24B·25B", "186": "进站口26B·27B",
	"185": "进站口28B·29B",
	"253": "进站口2B·3B",  # 2026-10-19 用户在 Rhino 补建 2B·3B 列闸机,同步进 tscn(物件_253)
}

const EXIT_LAYER := "出入口"
## 站厅地面顶面回零后,物件底部中位数的容差(大板顶面 ≤ 中位数 + 此值)。
const FLOOR_TOP_TOL := 0.5

## 出生模式:true = burst(人群在 reset() 一次性预填充,延续 2026-08-15
## 用户裁决"全部用 wide+burst");false = trickle 渐进出生。
@export var spawn_burst: bool = true

## 每出口每秒吸收人数(自定义吸收速率,写入出口 marker 元数据);
## ≤0 = 回退 width × SPECIFIC_FLOW 旧口径。
@export var exit_absorb_rate: float = 2.0

var _interactive: Array[Dictionary] = []  # [{node: Node3D, layer: String}]


func _ready() -> void:
	# 覆盖父类:编辑器不构建(预览由模型实例本体承担,避免把数百个
	# 运行期碰撞体存进 tscn);也不回退 JSON 布局——本场景 mesh 是唯一真相。
	if Engine.is_editor_hint():
		return
	if not auto_build:
		return
	var dr := get_node_or_null(detail_root_path)
	if dr == null:
		push_warning("HongqiaoStationBuilder: detail_root_path 未设置,跳过构建")
		return
	build_from_scene(dr)


func _clear() -> void:
	_interactive.clear()
	super._clear()


func build_from_scene(root: Node3D, scene_signs: Node3D = null) -> void:
	_clear()
	_setup_navmesh_scene()
	navigation_mesh.geometry_collision_mask = 1
	var meshes: Array[MeshInstance3D] = []
	_collect_meshes(root, meshes)
	if meshes.is_empty():
		push_error("HongqiaoStationBuilder: %s 下未发现网格物件" % root.name)
		return
	# ---- pass 1(实例局部坐标,与实例自身位移无关):分层 + 地板选择 ----
	var inv := root.global_transform.affine_inverse()
	var layers: Array[String] = []
	var local_aabbs: Array[AABB] = []
	var max_area := 0.0
	for mi in meshes:
		layers.append(_layer_of(mi, root))
		var a := inv * mi.global_transform * mi.mesh.get_aabb()
		local_aabbs.append(a)
		max_area = maxf(max_area, a.size.x * a.size.z)
	# 可交互构件底部中位数(它们支撑在站厅地面上;悬挂牌/屏不在白名单)。
	var bottoms: Array[float] = []
	for i in range(meshes.size()):
		if layers[i] in interactive_layers:
			bottoms.append(local_aabbs[i].position.y)
	bottoms.sort()
	var median_bottom := 0.0
	if bottoms.size() > 0:
		median_bottom = bottoms[bottoms.size() / 2]
	# 大板候选里选站厅地面:顶面 ≤ 中位数 + 容差 中最大者;无参照时取最低。
	var floor_idx := -1
	for i in range(meshes.size()):
		var a: AABB = local_aabbs[i]
		if a.size.x * a.size.z < max_area * 0.6:
			continue
		if bottoms.size() > 0:
			if a.end.y > median_bottom + FLOOR_TOP_TOL:
				continue  # 屋面板等高处大板
			if floor_idx < 0 or a.end.y > local_aabbs[floor_idx].end.y:
				floor_idx = i
		else:
			if floor_idx < 0 or a.get_center().y < local_aabbs[floor_idx].get_center().y:
				floor_idx = i
	if floor_idx < 0:
		push_error("HongqiaoStationBuilder: 未找到站厅地面大板")
		return
	var floor_local: AABB = local_aabbs[floor_idx]
	# ---- 行走面回零:整体下移,站厅地面顶面 → y = 0(旧场景约定) ----
	root.position.y = -floor_local.end.y
	# ---- pass 2(回零后的世界坐标):碰撞 / 出口 / 可交互 / 出生带 ----
	var floor_aabb: AABB = _obj_aabb(meshes[floor_idx])
	floor_size = Vector2(floor_aabb.size.x, floor_aabb.size.z)
	_add_floor_collision(floor_aabb)
	var zones: Array[AABB] = []
	var foot_rects: Array[Rect2] = []  # 全部落地障碍脚印(出生排除域)
	for i in range(meshes.size()):
		var mi := meshes[i]
		if i == floor_idx:
			continue
		var lay := layers[i]
		if lay == EXIT_LAYER:
			zones.append(_obj_aabb(mi))
			continue
		_collide(mi)
		var a := _obj_aabb(mi)
		if a.position.y < 2.0:
			foot_rects.append(Rect2(a.position.x, a.position.z, a.size.x, a.size.z))
		if lay in interactive_layers:
			_tag_interactive(mi, lay)
	# 出口:门线 = 出入口物件外缘中最贴近场地边界的一侧(不假设地板居中)。
	var idx := 0
	for z in zones:
		var spec := _exit_spec(z, floor_aabb, idx)
		_build_exit(spec)
		# 区域脚印 + 自定义吸收速率 → marker 元数据(入队判定/吸收读取)。
		var marker: Marker3D = exits[spec["id"]]
		var zr: Array = spec["zone"]
		marker.set_meta("exit_zone_rect",
				Rect2(float(zr[0]), float(zr[1]),
						float(zr[2]) - float(zr[0]), float(zr[3]) - float(zr[1])))
		# 采样域(2026-10-18 用户裁决:缩小 bbox 确保全可达):区域脚印 ∩
		# 地板内缩 1m——出入口 AABB 伸到外壳墙外,墙外采样点投影 >2m 触发
		# 裸点兜底 = 不可达目标 = 直奔退化。吸收判定仍用完整 exit_zone_rect
		# (门洞外侧排队者也要能入队),仅目标采样用裁剪域。
		var zone_rect := Rect2(float(zr[0]), float(zr[1]),
				float(zr[2]) - float(zr[0]), float(zr[3]) - float(zr[1]))
		var floor_rect := Rect2(floor_aabb.position.x + 1.0, floor_aabb.position.z + 1.0,
				floor_aabb.size.x - 2.0, floor_aabb.size.z - 2.0)
		var sample_rect := zone_rect.intersection(floor_rect)
		if sample_rect.has_area():
			marker.set_meta("exit_sample_rect", sample_rect)
		if exit_absorb_rate > 0.0:
			marker.set_meta("exit_absorb_rate", exit_absorb_rate)
		idx += 1
	_spawn_zones_from_waiting_area(meshes, layers)
	# 出生域元数据(2026-10-18 B 案):domain = 出生带包络 ∩ 地板内缩 1 m;
	# rects = 全部落地障碍脚印(采样拒绝域)。crowd_manager 优先面填充采样。
	var dmin := Vector2(INF, INF)
	var dmax := Vector2(-INF, -INF)
	for z in zones:
		# zones 此处含出口 AABB;出生域用出生带包络
		pass
	for zz in spawn_zones:
		dmin.x = minf(dmin.x, zz.position.x)
		dmin.y = minf(dmin.y, zz.position.y)
		dmax.x = maxf(dmax.x, zz.end.x)
		dmax.y = maxf(dmax.y, zz.end.y)
	var domain := Rect2(dmin.x, dmin.y, dmax.x - dmin.x, dmax.y - dmin.y)
	domain = domain.intersection(Rect2(floor_aabb.position.x + 1.0, floor_aabb.position.z + 1.0, floor_aabb.size.x - 2.0, floor_aabb.size.z - 2.0))
	# 用户自绘出生域(2026-10-18):场景里 "spawn_zone" 组的半透明盒,
	# 编辑器里拖拽/缩放即改出生范围;多盒取并包。无盒回退候车区包络。
	var user_zones := get_tree().get_nodes_in_group("spawn_zone")
	if user_zones.size() > 0:
		var umin := Vector2(INF, INF)
		var umax := Vector2(-INF, -INF)
		for uz in user_zones:
			if uz is Node3D:
				for ch in uz.get_children():
					if ch is MeshInstance3D and ch.mesh != null:
						var wa: AABB = ch.global_transform * ch.mesh.get_aabb()
						umin.x = minf(umin.x, wa.position.x)
						umin.y = minf(umin.y, wa.position.z)
						umax.x = maxf(umax.x, wa.end.x)
						umax.y = maxf(umax.y, wa.end.z)
			if umin.x < umax.x and umin.y < umax.y:
				domain = Rect2(umin.x, umin.y, umax.x - umin.x, umax.y - umin.y)
				var domain_zones: Array[Rect2] = [domain]
				var domain_weights: Array[float] = [maxf(domain.get_area(), 1.0)]
				spawn_zones = domain_zones
				spawn_zone_weights = domain_weights
				print("HongqiaoStationBuilder: 用户出生域 = ", domain)
	set_meta("spawn_domain", domain)
	# 人流密集区(2026-10-18):"hot_zone" 组的红色半透明盒,同理拖拽/缩放。
	# 采样时以 hot_frac(默认 0.6)概率落在密集区内(仍排除障碍),其余均匀。
	var hot_nodes := get_tree().get_nodes_in_group("hot_zone")
	if hot_nodes.size() > 0 and hot_nodes[0] is Node3D:
		var hz: Node3D = hot_nodes[0]
		for ch in hz.get_children():
			if ch is MeshInstance3D and ch.mesh != null:
				var ha: AABB = ch.global_transform * ch.mesh.get_aabb()
				set_meta("hot_rect", Rect2(ha.position.x, ha.position.z, ha.size.x, ha.size.z))
				print("HongqiaoStationBuilder: 人流密集区 = ", Rect2(ha.position.x, ha.position.z, ha.size.x, ha.size.z))
				break
	set_meta("spawn_rects", foot_rects)
	# 出生模式:burst = reset() 一次性预填充(默认,延续 2026-08-15 裁决);
	# CrowdManager._process 见 burst 即不再 trickle 渐进补充。
	spawn_mode = "burst" if spawn_burst else "trickle"
	if not Engine.is_editor_hint():
		var t0 := Time.get_ticks_msec()
		bake_navigation_mesh(false)
		print("HongqiaoStationBuilder: navmesh 烘焙完成 %d ms | 出口 %d | 出生带 %d | 可交互 %d | 地面顶面已回零(下移 %.2f m)"
				% [Time.get_ticks_msec() - t0, exits.size(), spawn_zones.size(), _interactive.size(), -floor_local.end.y])
	# 疏导牌:bake 之后才进树(父类机制,牌不得参与烘焙),门内 8 m 指向本出口。
	var center2 := Vector2(floor_aabb.get_center().x, floor_aabb.get_center().z)
	var specs: Array = []
	for id in exits:
		var m: Marker3D = exits[id]
		var p := Vector2(m.position.x, m.position.z)
		var dirv := center2 - p
		if dirv.length_squared() < 0.0001:
			dirv = Vector2(0, 1)
		dirv = dirv.normalized()
		specs.append({
			"id": "sign_" + str(id).replace("exit_", ""),
			"pos": [p.x + dirv.x * 8.0, p.y + dirv.y * 8.0],
			"yaw_deg": rad_to_deg(atan2(dirv.x, dirv.y)),
			"target_exit": str(id),
		})
	if scene_signs != null:
		_adopt_scene_signs(scene_signs)
	else:
		_attach_signs_tree(specs)
	built.emit()
	# StationSemantics 在 built 里 clear + 重建;可交互构件延后一帧注册。
	call_deferred("_register_interactive_semantics")


func _tag_interactive(mi: MeshInstance3D, lay: String) -> void:
	mi.set_meta("layer", lay)
	mi.set_meta("AI_Name", lay)
	mi.set_meta("AI_Description", str(layer_descriptions.get(lay, "车站%s设施" % lay)))
	# 2026-10-19 用户裁决:以闸机为检票口编号载体(1A/1B 无检票通道、仅闸机),
	# 闸机即进站口;编号规则同 GATE_NUMBERS(A=北排、B=南排,同号相对,块内双号)。
	# 键 = 物件_N 数字(场景实测:东端 1A=物件_1、1B=物件_2;南排 2B·3B 列模型缺闸机)。
	if lay == "检票闸机":
		mi.set_meta("gate_role", "进站口")
		mi.set_meta("AI_Name", "进站口闸机")
		mi.set_meta("AI_Description", "进站口检票闸机,乘客由此检票进站通往站台")
		var tnum := str(mi.name).replace("物件_", "")
		if tnum.is_valid_int() and TURNSTILE_NUMBERS.has(tnum):
			mi.set_meta("gate_number", TURNSTILE_NUMBERS[tnum])
			mi.name = TURNSTILE_NUMBERS[tnum]
	mi.add_to_group("interactive")
	# 检票口编号回填(2026-10-18):物件名中的数字查 GATE_NUMBERS,
	# 挂 gate_number/AI_ID metadata 并改节点名(编辑器运行时可见)。
	var num_str := str(mi.name).replace("物件_", "")
	if num_str.is_valid_int() and GATE_NUMBERS.has(num_str):
		var gi: Dictionary = GATE_NUMBERS[num_str]
		mi.set_meta("gate_number", gi["gate_number"])
		mi.set_meta("AI_ID", gi["ai_id"])
		mi.name = gi["gate_number"]
	mi.add_to_group("interactive_" + lay)
	_interactive.append({"node": mi, "layer": lay})


func _register_interactive_semantics() -> void:
	# 不用 Semantics autoload 标识符(编译期依赖,tool 扫描/--check-only
	# 上下文无 autoload 会编译失败);运行期经 /root/Semantics 动态调用。
	var sem: Node = get_node_or_null("/root/Semantics")
	if sem == null or _interactive.is_empty():
		return
	for rec in _interactive:
		var node: Node3D = rec["node"]
		var lay: String = rec["layer"]
		var iid := "int_%s_%s" % [lay, node.name]
		sem.call("register_node", iid, lay, "%s(%s)" % [node.name, lay], node,
				{"position": node.global_position, "layer": lay})
	print("HongqiaoStationBuilder: Semantics 注册可交互构件 %d 个" % _interactive.size())


func _collect_meshes(n: Node, out: Array[MeshInstance3D]) -> void:
	for c in n.get_children():
		if c is MeshInstance3D:
			out.append(c)
		elif c is Node3D and not (c is Camera3D) and not (c is Light3D):
			_collect_meshes(c, out)


## 图层名 = 物件在 F2 下的直接父图层节点名;F1/默认 等顶层组直接作为图层名。
func _layer_of(mi: Node, root: Node3D) -> String:
	var chain: Array[String] = []
	var n: Node = mi
	while n != null and n != root:
		chain.push_front(str(n.name))
		n = n.get_parent()
	if chain.size() >= 2 and chain[0] == "F2":
		return chain[1]
	return chain[0]


func _obj_aabb(mi: MeshInstance3D) -> AABB:
	if mi.mesh == null:
		return AABB(mi.global_position, Vector3.ONE * 0.1)
	return mi.global_transform * mi.mesh.get_aabb()


## trimesh 碰撞体挂在 builder 子树内:navmesh 源 = ROOT_NODE_CHILDREN 碰撞形状。
func _collide(mi: MeshInstance3D) -> void:
	if mi.mesh == null:
		return
	var body := StaticBody3D.new()
	body.name = "Col_" + mi.name
	body.transform = global_transform.affine_inverse() * mi.global_transform
	body.set_meta("source_aabb", _obj_aabb(mi))
	var cs := CollisionShape3D.new()
	cs.shape = mi.mesh.create_trimesh_shape()
	body.add_child(cs)
	add_child(body)


## 障碍 nav 盒(2026-10-18 终版):navmesh 只解析 layer 4 的实心盒——
## trimesh 是空腔壳,内部会烘出"可行走地板"(0.2/0.35 层,用户截图指证);
## 实心盒内部被体素填满,障碍脚印的地面层从 navmesh 消失。盒体
## y ∈ [-0.05, max(高, 0.7)]:埋底消共面假地面;顶 ≥ 0.7 高于走道
## 0.2 + agent_max_climb 0.25 → 盒顶孤岛不可达,不参与寻路。
func _add_base_seal(a: AABB) -> void:
	var top: float = maxf(a.end.y, 0.7)
	var h: float = top + 0.05
	var body := StaticBody3D.new()
	body.name = "NavBox_" + str(get_child_count())
	body.collision_layer = 4
	body.collision_mask = 0
	body.position = Vector3(a.get_center().x, h * 0.5 - 0.05, a.get_center().z)
	var cs := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = Vector3(a.size.x, h, a.size.z)
	cs.shape = box
	body.add_child(cs)
	add_child(body)


## 地面碰撞盒:顶面 = 地板 AABB 顶(end.y,回零后 ≈ 0)。
func _add_floor_collision(a: AABB) -> void:
	var fbody := StaticBody3D.new()
	fbody.name = "FloorCol"
	fbody.collision_layer = 1 | 4
	fbody.position = Vector3(a.get_center().x, a.end.y - 0.1, a.get_center().z)
	var fcs := CollisionShape3D.new()
	var fbox := BoxShape3D.new()
	fbox.size = Vector3(a.size.x, 0.2, a.size.z)
	fcs.shape = fbox
	fbody.add_child(fcs)
	add_child(fbody)


## 出生候选区域 = 候车区域:图层"候车座椅"/"候车"物件的地面脚印外扩
## 2m。2026-10-17 用户裁决:旅客直接出生在候车区座椅一带,替代全厅
## 栅格分解(通长闸机线 + 商铺大块足迹下,栅格分解只能产出场地边缘
## 窄带,1000 人甚至放不下)。旅客为直接积分运动(无刚体碰撞),
## 与座椅模型重叠无物理问题。
func _spawn_zones_from_waiting_area(meshes: Array[MeshInstance3D], layers: Array[String]) -> void:
	spawn_zones.clear()
	spawn_zone_weights.clear()
	for i in range(meshes.size()):
		var lay := layers[i]
		if lay != "候车座椅" and lay != "候车":
			continue
		var a := _obj_aabb(meshes[i])
		var rw := a.size.x + 4.0
		var rh := a.size.z + 4.0
		if rw < 3.0 or rh < 3.0:
			continue
		spawn_zones.append(Rect2(a.position.x - 2.0, a.position.z - 2.0, rw, rh))
		spawn_zone_weights.append(roundf(rw * rh))


## 出口门线:出入口物件 AABB 四边中最近场地边界的一侧;宽度 = 该边长度。
func _exit_spec(z: AABB, f: AABB, idx: int) -> Dictionary:
	var ds := [
		absf(z.end.x - f.end.x),
		absf(z.position.x - f.position.x),
		absf(z.end.z - f.end.z),
		absf(z.position.z - f.position.z),
	]
	var side := 0
	var bestd := 1e12
	for i in range(4):
		if ds[i] < bestd:
			bestd = ds[i]
			side = i
	var cz := z.get_center()
	var eid := ""
	var pos := Vector3()
	var width := 0.0
	var axis := "x"
	if side == 0 or side == 1:
		axis = "z"
		pos.x = z.end.x if side == 0 else z.position.x
		pos.z = cz.z
		width = z.size.z
		if side == 0:
			eid = "exit_e%d" % idx
		else:
			eid = "exit_w%d" % idx
	else:
		pos.x = cz.x
		pos.z = z.end.z if side == 2 else z.position.z
		width = z.size.x
		# 方位(2026-10-18 按出入口命名标定):+X=东,-X=西,-Z=北,+Z=南。
		# side2 = z 最大边 = 南侧;side3 = z 最小边 = 北侧。
		if side == 2:
			eid = "exit_s%d" % idx
		else:
			eid = "exit_n%d" % idx
	return {"id": eid, "pos": [pos.x, pos.z], "width": width, "axis": axis,
			"zone": [z.position.x, z.position.z, z.end.x, z.end.z]}
