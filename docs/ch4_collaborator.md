# 第四章动态疏散调度：合作者接入说明

## 1. 用途与边界

本入口用于研究动态标识牌的**显示内容与改牌时刻**。Godot 负责微观行人、读牌、改向、运动、排队和出口吸收；合作者的程序只负责根据当前状态计算标识动作。

不需要世界模型，也不会导入世界模型代码。Python 客户端只使用标准库，不需要 NumPy、PyTorch、Gymnasium 或 PettingZoo。

## 2. 环境要求

- Godot 4.7。
- Python 3.9 或更新版本。
- macOS 默认 Godot 路径为 `/Applications/Godot.app/Contents/MacOS/Godot`；其他系统通过 `--godot-bin` 或 `GODOT_BIN` 指定。

在工程根目录运行最小示例：

```bash
PYTHONPATH=python python3 -m ch4_dispatch.example --policy least_queue --seed 42 --people 300 --steps 20 --time-scale 4
```

如果命令行找不到该模块，使用工程根目录下的 `python` 作为工作目录，或设置：

```bash
PYTHONPATH=python python3 -m ch4_dispatch.example --policy least_queue --seed 42 --people 300
```

输出为 JSON，包含策略、种子、人数、实际步数、累计回报和最终人群状态。

## 3. 内置基线

| 策略 | `--policy` | 行为 |
|---|---|---|
| 静态标识 | `static` | 不下发改牌动作，保持布局默认指向 |
| 随机动态标识 | `random` | 每一步、每块牌独立随机选择出口；策略随机序列可复现 |
| 最少队列 | `least_queue` | 所有牌指向当前真实 FIFO 队列最短的出口，队列相同时按出口 ID 决胜 |

运行其他基线：

```bash
PYTHONPATH=python python3 -m ch4_dispatch.example --policy static --seed 42 --people 500 --time-scale 4
PYTHONPATH=python python3 -m ch4_dispatch.example --policy random --seed 42 --people 500 --time-scale 4
```

`--time-scale` 只加快墙钟运行；显式传入的 `--max-episode-time` 仍按仿真秒计算，默认 252 秒。每个 Godot 实例使用独立 `--port`。

## 4. Python 接口

```python
from ch4_dispatch import DynamicSchedulingEnv

with DynamicSchedulingEnv(
    layout_path=None,             # 可选布局覆盖 JSON
    max_episode_time=252.0,       # 仿真秒
    time_scale=4.0,               # 墙钟加速，不改变物理步长语义
    allow_exit_closure=True,      # 需要出口干预时显式开启
    port=11008,
) as env:
    state = env.reset(seed=42, max_pedestrians=500)

    while not state["done"]:
        target = min(
            state["exit_ids"],
            key=lambda eid: state["exits"][eid]["queue"],
        )
        actions = {sign_id: target for sign_id in state["sign_ids"]}
        state, reward, done, info = env.step(actions)
```

`with` 结束时会关闭 RPC 并回收 Godot 进程。不使用 `with` 时必须在最后调用 `env.close()`。

### 构造参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `godot_bin` | `GODOT_BIN` 或 macOS 默认路径 | Godot 可执行文件 |
| `project_root` | 当前工程根目录 | Godot 工程路径 |
| `port` | `11008` | 本机 WorldRPC 端口，多实例必须不同 |
| `layout_path` | `runs/collection_sight/layouts_v11s/hot_block.json` | 默认 HotZone 网格热点布局；可替换为其他覆盖 JSON，启动时生效 |
| `max_episode_time` | `252.0` | 回合仿真秒数；传 `None` 使用 Godot 旧默认语义 |
| `time_scale` | `1.0` | 正数，墙钟加速倍率 |
| `headed` | `False` | `True` 显示 Godot 窗口，默认 headless |
| `allow_exit_closure` | `False` | 是否允许关闭和重开出口 |
| `fixed_fps` | `60` | 固定物理帧率 |
| `connect_timeout` | `60.0` | 进程、标识和导航就绪超时秒数 |
| `godot_log` | `None` | 可选 Godot 日志文件，调试启动问题时使用 |

### `reset(seed=0, max_pedestrians=500, hot_block=None)`

清空上一场人群和计数，恢复默认标识及出口，按指定种子与人数生成新回合。种子必须是非负整数，人数必须是正整数。相同场景、种子和人数可复现初始行人位置。`hot_block=0..7` 可固定 HotZone 热点块，默认由种子选择。

### `step(actions)`

`actions` 是部分或完整的标识动作字典：

```python
{"sign_1": "exit_e1", "sign_3": "exit_w2"}
```

键必须是有效标识 ID，值推荐用出口 ID。也兼容出口整数下标。未列出的标识保持当前指向。非法 ID 或越界下标会在客户端抛出 `ValueError`，不会静默忽略。

返回四元组：

- `state`：下一步命名状态。
- `reward`：本决策窗口共享回报。
- `done`：是否全部疏散或达到回合时长。
- `info`：逐出口疏散量、峰值密度、负载不均衡和可用容量。

每一步默认推进 2 个仿真秒，实际值可读 `env.decision_period`。

### `state()` 返回结构

```text
sim_time                 当前仿真秒
alive / evacuated        存活 / 已疏散人数
done                     回合是否结束
exit_ids / sign_ids      按字典序排列的 ID
signs[sign_id]           该牌当前目标出口
exits[exit_id].queue     该出口真实 FIFO 队列人数
exits[exit_id].waiting_nearby 目标为该出口、8 m 内但尚未进入 FIFO 的人数
exits[exit_id].evacuated 该出口累计疏散人数
exits[exit_id].width     当前出口宽度，关闭时为 0
exits[exit_id].absorb_rate 当前吸收速率，关闭时为 0
```

### `close_exit(exit_id, reopen=False)`

仅在构造时设置 `allow_exit_closure=True` 后可用。关闭同时把宽度和吸收速率置零，并让相关行人重新找路；`reopen=True` 恢复原值。下一场 `reset` 会恢复所有出口。

## 5. 布局覆盖

布局在启动时通过 `layout_path` 指定。支持已有出口、标识和出生区覆盖，例如：

```json
{
  "exit_overrides": {
    "modify": [{"id": "exit_w2", "width": 8.0}]
  },
  "sign_overrides": {
    "reassign": [{"sign": "sign_1", "target": "exit_e1"}]
  },
  "spawn_override": {
    "zones": [{"rect": [-26, -53, 26, 53], "weight": 1.0}]
  }
}
```

布局几何变化会改变导航构建时间。不要在一个回合中途替换布局文件；需要换布局时关闭旧环境并创建新环境。

## 6. 验证

```bash
# 合作者客户端单元测试，无第三方依赖
python3 -m unittest discover -s python/ch4_dispatch -t python -p 'test_*.py' -v

# Godot 场景级回归
sh tests/run_all.sh
```
