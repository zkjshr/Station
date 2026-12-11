# Station_DynamicSigns（动态标志牌章节独立场景）

仓库地址：https://github.com/zkjshr/Station

从 `Godot_LearningAgents` 抽离并精简的站厅行人疏散 + 动态标识牌独立 Godot 工程。
引擎版本：Godot 4.7.2（Forward Plus），物理引擎：**Jolt Physics**。

## 体积

- 源码与资源（不含 `.godot/`）：约 **11 MB**（其中 6.4 MB 为行人骨骼动画模型，3.3 MB 为 MCP 插件）
- Python 闭环包 `python/`（约 220 KB）+ 工具脚本 `tools/`（约 110 KB），无任何世界模型训练代码

## 仿真口径（与最新训练数据采集环境一致）

- **主场景**：`stages/station/station_train.tscn`（已设为 `run/main_scene`，按 **F5** 直接运行）。
  - 11 块标识牌（`Signs/sign_*`，模型整体位于 z = +1.0 m 对齐后的位置）。
  - `HotZone`（55.36 × 105.29 m）与 `SpawnZone`。
  - 站厅模型：`runs/blender/model_3dm_colored.blend`（含 92 组障碍轮廓与绿色出口区）。
  - 行人：`scenes/pedestrian.tscn`（有头 = Gobot 骨骼动画；无头自动切换 `pedestrian_capsule.tscn`）。
- **默认演示行为**：有头启动默认进入**听牌模式**（应用 `sn 静态最近` 牌指向，`auto_nearest_exit = false`）；HUD 提供 `sn / sq / oracle` 三种牌策略、`自动最近出口`（对照开关）、`目的地连线`、`A*路径`。
- **读牌规则**：
  - 40 m 圆形范围发现牌（不看行人朝向，保留遮挡检查）→ 走近（APPROACH）→ 进入**半径 10 m 圆形读牌区**（`SIGN_COVERAGE_RADIUS = 10.0`）→ 读牌（GUIDED）。
  - 每人最多接受 **3 次**牌指引（`SIGN_MAX_GUIDANCE = 3`）。
  - **服从率默认 100%**（`SIGN_COMPLIANCE_ENABLED = false`）；如需部分服从对照，设 `STATION_SIGN_COMPLIANCE=0.0~1.0`。
  - 环境变量 `STATION_SIGN_COVERAGE_RADIUS` / `STATION_SIGN_MAX_GUIDANCE` 可覆盖（`0` = 关闭读牌 / 不限次数）。
- **出生分布（默认单热点块）**：未传 `--layout-path` 时默认加载 `runs/collection_sight/layouts_v11s/hot_block.json`（设 `STATION_DEFAULT_LAYOUT=0` 可关闭默认覆盖）。HotZone 切 5 行 × 3 列，每回合按种子哈希取一个紧邻 **2×2 块**：60% 的人落在块内，40% 全域均匀（`burst` 一次性预铺）。
  - 地板上以半透明橙色填充 + 亮橙边框标出当前 2×2 热点块（纯显示，无碰撞、不耗随机数；`STATION_HOTSPOT_HIGHLIGHT=0` 关闭）。
- **出口与吸收区**：
  - 出口宽度、吸收速率保持原口径（热点近邻出口 `exit_e1` 为 2.1549 人/s）；导航目标点采样限制在真门洞（约 11.2 m，`station_builder.gd` 的 `_doorway_span()`）。
  - **入队/吸收区直接读取场景绿区**（`_green_footprints()`）：上下口 38.77 × 11.30 m，左右口 10.40 × 33.15 m（进深 11.30 m 与设备用房一致），按“到门距离 → ped_id”排序入队；读不到绿区 mesh 时回退真实绿区 `exit_zone_rect.grow(2.0)`，不使用任何手描延伸带。
- **避让与物理**：默认使用 Godot 内置 RVO（`STATION_STUCK_REASSIGN` 默认 `0` = 关闭卡死兜底改派，与训练采集一致）；保留沙箱的社会力/混合避让原型（`sfm_avoidance.gd` / `hybrid_avoidance.gd`，设 `STATION_AVOID=sfm|hybrid` 开启，默认关）。物理引擎为 `Jolt Physics`。
- **MCP 插件**：`addons/godot_ai/` 完整保留，`project.godot` 中的 `_mcp_game_helper` 自动加载与 `[editor_plugins]` 配置原样保留。
- **Python 闭环接口**：
  - `WorldRPC`（默认端口 `11008`）：`describe / reset / observe / step / diag / stuck_scan / ui_sync / set_property / set_transform`。
  - `python/station_rl/`：`client.py`、`env.py`、`vec_env.py`、`collect_data.py`、`policy_zoo.py`（static_nearest / balanced / oracle_detour / rule / conc@ / allto@ / switch@ / fixed@ / fork@ / schedule@）、`hotspot_policies.py`（含与 Godot 同源的 `hot_block_center`）、`spawn_distribution.py`（uniform / single_peak / hot_block）、`intervention_events.py`、`scheduled_events.py`、`sign_perception.py`、`layout_utils.py`。
  - `tools/`：策略对照采集汇总 `run_sign_content_comparison.py`、动态干预采集 `run_intervention_matrix_v3.py`、并排视频渲染 `render_intervention_comparison.py`（几何导出工具在 `tools/geom/`）及合规/卡死验证脚本。

## 已清理的过时代码与废弃模块

- **旧读牌可视化与回退**：删除 20 m × ±30° 楔形 `ImmediateMesh`（`RangeWedge`）及 HUD“可见范围显示”开关、`_in_read_zone` 旧楔形分支、`SIGN_READ_DISTANCE` / `SIGN_DETECT_DISTANCE` / `SIGN_READ_HALF_ANGLE` / `SIGN_CONTROL_RADIUS` 常量。
- **独立“视距读牌”开关**：删除 `SIGN_SIGHT_READ` / `STATION_SIGN_SIGHT` 及 `SEEK`/`APPROACH` 中的视距直读分支（10 m 圆即读牌视距，不再重复）。
- **旧入队与出生回退**：删除 `STATION_QUEUE_STRIP=1` 门口条带回退、12 m 手描带兜底、`_chain_tail` 触碰链窗口、`circle_hot` / `rect_hot` / `trickle` 出生及 `dual_peak` 测试分布。
- **已否决/其他章节功能**：删除运营模式（`TrainDispatch` / `ops_mode` / 乘车行为 / 时刻表 JSON）、中央集中调度（`CentralDispatcher` / `forced` / `dispatch` 臂）、Journey 旅客工具面（`scripts/journey/`、`PanoramaCapture`、LLM tool RPC）。出口关闭仅作为合作者接口的可选干预，默认关闭。
- **世界模型与旧训练代码**：删除全部 `wm_*` / `cell_*` / `regional_*` / `person_*` / `train_*` / MARL（MAPPO/IPPO/QMIX）/ ch3 证据链 / 虹桥 / IFC 相关 Python 模块与工具（共 324 个文件），以及 GDScript 侧专供世界模型的 `observe_cells()` 网格通道。
- **死代码与隐患修复**：
  - 移除 `station_train.tscn` 中未接相机的 `InputController` 节点及 `player.gd` / `orbital_camera.gd` / `camera_controller.tscn` 等残留；
  - 合并逐字节重复的 `pedestrian_m.tscn` 到 `pedestrian.tscn`；
  - 删除零引用的 `hongqiao_station_builder.gd` 与未用常量；
  - 修复 `detail_meta_adapter.gd` 中 `cm.call("_prepopulate", ...)` 被误缩进进 `if STATION_RVO_SIDE_BIAS == ""` 的问题；
  - 清除所有指向主仓库的硬编码绝对路径与旧 13 牌（`obs=341`）测试契约。

## 合作者动态调度接口

默认 500 人。有头 HUD 左上角可输入人数、seed 并选择 HotZone 热点块，点击“应用人数/热点/种子”重建；每个出口同时显示 FIFO 队列与 8 m 待入队人数。

无世界模型的 Python 标准库客户端见 `docs/ch4_collaborator.md`：

```bash
PYTHONPATH=python python3 -m ch4_dispatch.example \
  --policy least_queue --seed 42 --people 500 --hot-block 5 --time-scale 4
```

支持 `reset(seed, max_pedestrians, hot_block)`、命名调度状态、出口 ID 动态改牌、布局与回合配置，以及可选出口关闭/重开。

## 使用注意

1. **`.blend` 导入**：若删除 `.godot/` 后重新打开，Godot 需要本机配置 Blender 路径（编辑器设置 → FileSystem → Import → Blender → Path，当前机器为 `/Applications/Blender.app`）才能重新导入 `model_3dm_colored.blend`。
2. **布局口径**：默认使用 `runs/collection_sight/layouts_v11s/`（已修正模型 z+1.02 m 平移后的出口坐标，Python 端 `StaticNearestPolicy` 给 `sign_18` 算出的最近出口为 `exit_e1`）；不要与旧 13 牌数据或 `layouts_v11/` 混用。
3. **旧诊断脚本**：`tests/test_natural_evac.gd` 是早期的“自动最近出口”诊断（绕过读牌直接调用 `_fallback_to_nearest_exit`），在 `hot_block` 种子 888 下有 1 人会卡在 `(-14.13, 36.64)` 设备用房墙角的 RVO 贴墙死角（避让拐角逻辑本身未改），未纳入 `tests/run_all.sh`。

## 验证记录（2026-12-11 清理后）

- `Godot --headless --import` 与 120 帧启动：无脚本解析错误；四个出口均读到场景绿区；默认布局自动应用 `hot_block`。
- **Python 单元测试**：`pytest python/station_rl` → **73 passed**。
- **Python → Godot 端到端采集**：`collect_data.collect`（50 人、`static_nearest`、`hot_block.json`）→ `obs_shape=(1, 11, 269)`、`actions_shape=(1, 10, 11)`，正常完成。
- **Godot 测试全部通过**（19 项）：`test_station_builder`、`test_station_scene_integration`、`test_scene_contract`、`test_exit_queue_counts`（300/300 疏散）、`test_sign_visibility`、`test_sign_seeking`、`test_station_sign_behavior`、`test_compliance`、`test_evac_smoke`、`test_semantic_registry`、`test_station_semantics`、`test_rpc_scene_plane`、`test_episode_plane`、`test_ped_debug_panel`、`test_spawn_components`、`test_intervention_sampling`、`test_intervention_telemetry` 等。
- **有头渲染截图核对**：无楔形网格，HUD 默认 `sn 静态最近` 且“自动最近出口”关闭，2×2 热点块亮橙边框与绿区显示正常。
