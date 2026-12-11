# Station_DynamicSigns（动态标志牌章节独立场景）

仓库地址：https://github.com/zkjshr/Station

从 `Godot_LearningAgents` 抽离的站厅行人疏散 + 动态标识牌独立 Godot 工程。
抽离日期：2026-12-11。引擎版本：Godot 4.7.2（Forward Plus）。

## 体积

- 源码与资源（不含 `.godot/`）：约 **14 MB**
- 含首次导入生成的 `.godot/` 缓存：约 **16 MB**

## 已保留内容

- **主场景**：`stages/station/station_train.tscn`（已在 `project.godot` 设为 `run/main_scene`，按 **F5** 直接运行；原仓库习惯的 F6 也可以）。
  - 11 块标识牌（`Signs/sign_*`，模型整体位于 z = +1.0 m 对齐后的位置）。
  - `HotZone`（55.36 × 105.29 m）与 `SpawnZone`。
  - 站厅模型：`runs/blender/model_3dm_colored.blend`（134 KB，含 92 组障碍轮廓与绿色出口区）。
  - 行人皮肤/动画：`Godot/AnimationLibrary_Godot_Standard.glb`（6.4 MB）；无头模式自动切换为 `scenes/pedestrian_capsule.tscn`。
- **当前仿真逻辑**（含原仓库未提交的工作区修改）：
  - 读牌：10 m 圆形覆盖（`SIGN_COVERAGE_RADIUS = 10.0`）+ 每人最多听 3 次牌（`SIGN_MAX_GUIDANCE = 3`），可用环境变量 `STATION_SIGN_COVERAGE_RADIUS` / `STATION_SIGN_MAX_GUIDANCE` 覆盖（`0` = 回退旧口径）。
  - 出生：`crowd_manager.gd` 支持 `kind="hot_block"` 网格热点（HotZone 切 5×3，每回合按种子取一个 2×2 块）。
  - 出口：出口宽度、吸收速率、绿区范围保持原口径；目标点采样限制在真门洞（约 11.2 m，`station_builder.gd` 的 `_doorway_span()`）。
- **MCP 插件**：`addons/godot_ai/` 完整保留，`project.godot` 中的 `_mcp_game_helper` 自动加载与 `[editor_plugins]` 配置原样保留。
- **Python 闭环接口**：
  - `WorldRPC` 自动加载 + `scripts/rpc/world_rpc_server.gd`（默认监听 `11008` 端口，`EpisodeController` 提供 `reset / step / observe / observe_cells / describe`）。
  - `python/station_rl/`（全部 `.py` 源码，不含 `__pycache__`）。
  - `tools/`（数据采集、分析、评估脚本）与 `runs/collection_sight/layouts_v11s/`（11 牌新坐标布局，含 `hot_block.json`）。
- **测试**：`tests/` 中站厅/读牌/RPC 相关 GDScript 测试。

## 已剔除内容

- 全部训练数据、模型权重、缓存与历史评估输出（原 `runs/` 约 60 GB，本目录 `runs/` 仅保留 164 KB 的 `.blend` 与布局 JSON）。
- 虹桥（Hongqiao）独立场景、IFC 示例、等待大厅代码生成场景，以及 Unreal / Unity / 旧模型文件。

## 使用注意

1. **`.blend` 导入**：若删除 `.godot/` 后重新打开，Godot 需要本机配置 Blender 路径（编辑器设置 → FileSystem → Import → Blender → Path，当前机器为 `/Applications/Blender.app`）才能重新导入 `model_3dm_colored.blend`。
2. **布局口径**：新实验请使用 `runs/collection_sight/layouts_v11s/`（已修正模型 z+1.02 m 平移后的出口坐标，`sign_18` 指向 `exit_e1`）；不要与旧 13 牌数据或 `layouts_v11/` 混用。
3. **绿区吸收口径**：本工程与原仓库一致，入队/吸收区仍是“绿区内侧约 2 m 条带 + 触碰链”的旧口径；11-29 裁定的“直接读场景绿区（11.3 m 进深）”当时仅在沙箱实现，未包含在此次抽离中。
4. **已知引擎提示（原代码固有，非抽离引入）**：无头启动时 `pedestrian.gd:113` 的 `_nav.avoidance_priority = float(ped_id)` 在 `ped_id > 1` 时会触发 Godot 4.7 的 `Avoidance priority must be between 0.0 and 1.0` 报错提示；导航网格 `cell_size = 0.15` 与地图默认 `0.25` 也会有精度警告。两者均与原仓库当前工作区逐字节一致，未擅自改动。

## 抽离后验证记录（2026-12-11）

- `Godot --headless --import`：`.glb` 与 `.blend` 均导入成功，无脚本解析错误。
- `Godot --headless --quit-after 300`（主场景 `station_train.tscn`）：`WorldRPC` 监听 11008 成功，`[godot_ai game_helper]` 注册成功，97 网格 / 92 障碍 / 热点区 / 出口吸收速率加载正常。
- `tests/test_station_sign_behavior.gd`：`PASS test_station_sign_behavior SEEK -> APPROACH -> GUIDED -> updated target`。
- `tests/test_spawn_components.gd`（`--layout runs/collection_sight/layouts_v11s/hot_block.json --expected hot_block`）：`SPAWN_COMPONENTS_PASS`。
