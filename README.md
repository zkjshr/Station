# Station_DynamicSigns（动态标志牌章节独立场景）

仓库地址：https://github.com/zkjshr/Station

从 `Godot_LearningAgents` 抽离的站厅行人疏散 + 动态标识牌独立 Godot 工程。
抽离日期：2026-12-11。引擎版本：Godot 4.7.2（Forward Plus），物理引擎：**Jolt Physics**。

## 体积

- 源码与资源（不含 `.godot/`）：约 **14 MB**
- 含首次导入生成的 `.godot/` 缓存：约 **16 MB**

## 仿真口径（已对齐最新训练数据采集环境）

本工程的仿真脚本与物理配置已对齐 2026-11-30 至 12 月最新训练数据（`intervention_matrix_v3`、`covered_events_v1`、`person_transition_*`、`regional_field_*`）的实际采集环境（原主仓库 `runs/rvo_sfm_deterministic_20261130/_sandbox`）：

- **主场景**：`stages/station/station_train.tscn`（已在 `project.godot` 设为 `run/main_scene`，按 **F5** 直接运行）。
  - 11 块标识牌（`Signs/sign_*`，模型整体位于 z = +1.0 m 对齐后的位置）。
  - `HotZone`（55.36 × 105.29 m）与 `SpawnZone`。
  - 站厅模型：`runs/blender/model_3dm_colored.blend`（134 KB，含 92 组障碍轮廓与绿色出口区）。
  - 行人皮肤/动画：`Godot/AnimationLibrary_Godot_Standard.glb`（6.4 MB）；无头模式自动切换为 `scenes/pedestrian_capsule.tscn`。
- **读牌规则**：10 m 圆形覆盖（`SIGN_COVERAGE_RADIUS = 10.0`）+ 每人最多听 3 次牌（`SIGN_MAX_GUIDANCE = 3`）。可用 `STATION_SIGN_COVERAGE_RADIUS` / `STATION_SIGN_MAX_GUIDANCE` 覆盖（`0` = 回退旧口径）；交互演示默认读牌冷却 6 s，批量采集时可设 `STATION_SIGN_READ_COOLDOWN=0`。
- **出生分布（默认单热点块）**：未传 `--layout-path` 时，`DetailMetaAdapter` 默认加载 `runs/collection_sight/layouts_v11s/hot_block.json`（设 `STATION_DEFAULT_LAYOUT=0` 可关闭默认覆盖）。HotZone 切 5 行 × 3 列，每回合按回合种子取一个紧邻的 **2×2 块**作为唯一热点：60% 的人落在块内，40% 全域均匀。
  - **可视化**：地板上会用半透明橙色填充 + 亮橙边框标出本回合选中的 2×2 热点块（纯显示节点 `CrowdManager/HotBlockHighlight`，无碰撞、不参与导航、不消耗随机数；设 `STATION_HOTSPOT_HIGHLIGHT=0` 可关闭）。
- **出口与吸收区**：
  - 出口宽度、吸收速率保持原口径（热点近邻出口 `exit_e1` 为 2.1549 人/s）；目标点采样限制在真门洞（约 11.2 m，`station_builder.gd` 的 `_doorway_span()`）。
  - **入队/吸收区直接读取场景绿区**（`station_builder.gd` 的 `_green_footprints()`）：上下口 38.77 × 11.30 m，左右口 10.40 × 33.15 m（进深 11.30 m 与设备用房一致），并按“到门距离 → ped_id”排序入队。设 `STATION_QUEUE_STRIP=1` 可回退旧的门口条带口径。
- **避让与物理**：默认使用 Godot 内置 RVO（`STATION_AVOID` 不设即为 RVO；沙箱保留的 `sfm` / `hybrid` 原型代码也一并保留但默认关闭）；物理引擎为 `Jolt Physics`，与最新训练数据采集环境一致。
- **MCP 插件**：`addons/godot_ai/` 完整保留，`project.godot` 中的 `_mcp_game_helper` 自动加载与 `[editor_plugins]` 配置原样保留。
- **Python 闭环接口**：
  - `WorldRPC` 自动加载 + `scripts/rpc/world_rpc_server.gd`（默认监听 `11008` 端口，`EpisodeController` 提供 `reset / step / observe / observe_cells / describe`）。
  - `python/station_rl/`（全部 `.py` 源码，不含 `__pycache__`）。
  - `tools/`（数据采集、分析、评估脚本）与 `runs/collection_sight/layouts_v11s/`（11 牌新坐标布局，含 `hot_block.json`）。

## 已剔除内容

- 全部训练数据、模型权重、缓存与历史评估输出（原 `runs/` 约 60 GB，本目录 `runs/` 仅保留 164 KB 的 `.blend` 与布局 JSON）。
- 虹桥（Hongqiao）独立场景、IFC 示例、等待大厅代码生成场景，以及 Unreal / Unity / 旧模型文件。

## 使用注意

1. **`.blend` 导入**：若删除 `.godot/` 后重新打开，Godot 需要本机配置 Blender 路径（编辑器设置 → FileSystem → Import → Blender → Path，当前机器为 `/Applications/Blender.app`）才能重新导入 `model_3dm_colored.blend`。
2. **布局口径**：默认使用 `runs/collection_sight/layouts_v11s/`（已修正模型 z+1.02 m 平移后的出口坐标，Python 端 `StaticNearestPolicy` 给 `sign_18` 算出的最近出口为 `exit_e1`）；不要与旧 13 牌数据或 `layouts_v11/` 混用。注意 Godot 端只读取布局 JSON 里的 `spawn_override` 等覆盖键，出口/牌子坐标始终以场景本体为准。
3. **旧诊断测试说明**：`tests/test_natural_evac.gd` 是早期的“自动最近出口”诊断（绕过读牌直接调用 `_fallback_to_nearest_exit`），在 `hot_block` 种子 888 下有 1 人会卡在 `(-14.13, 36.64)` 设备用房墙角的 RVO 贴墙死角（避让拐角逻辑本身未改）；正式读牌/干预实验不走该模式。

## 验证记录（2026-12-11 对齐后）

- `Godot --headless --import`：Jolt Physics 初始化正常，`.glb` 与 `.blend` 导入成功，无脚本解析错误。
- `Godot --headless --quit-after 300`（不传 `--layout-path` 直接启动 `station_train.tscn`）：
  - `WorldRPC` 监听 11008 成功，`[godot_ai game_helper]` 注册成功；
  - 四个出口全部读到场景绿区（`exit_s0`/`exit_n3` 38.77 × 11.30 m，`exit_e1`/`exit_w2` 10.40 × 33.15 m）；
  - 默认布局自动应用 2 个出生分量，`[hot-block] seed=12345 block_rect=[P: (-9.23, -10.53), S: (36.91, 42.12)]`；
  - 此前主仓库 12-04 实验代码引起的 `Avoidance priority must be between 0.0 and 1.0` 报错已消除。
- `tests/test_station_sign_behavior.gd`：`PASS test_station_sign_behavior SEEK -> APPROACH -> GUIDED -> updated target`。
- `tests/test_exit_queue_counts.gd`：`alive=0 evacuated=300`（300/300 全部疏散）。
- `tests/test_spawn_components.gd`（`--layout runs/collection_sight/layouts_v11s/hot_block.json --expected hot_block`）：`SPAWN_COMPONENTS_PASS`。
- 有头渲染截图核对：2×2 热点块亮橙边框、绿区与人群分布显示正常。
