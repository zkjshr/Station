class_name SimParams
## Centralized pedestrian behavior parameters (literature typical values for M1,
## to be calibrated per-chapter in experiments).

const WALK_SPEED_MIN: float = 1.2  # m/s
const WALK_SPEED_MAX: float = 1.6  # m/s
# ---- V1/V2 (2026-08-21): 密度依赖速度 ----------------------------------------
## 验证失败的修复(见 docs/superpowers/plans/2026-08-21-...):修复前实测速度**随密度
## 上升**(1.34->1.64 m/s)、比流量 2.29 人/(米·秒) 是文献经验上限 1.2-1.4 的 1.6-1.9 倍,
## 违反 Hughes 连续介质理论的基本假设("行走速度仅依赖局部密度")。
## Weidmann (1993) 关系:v = v_free·[1 - exp(-γ(1/ρ - 1/ρ_max))]
## 该式隐含 q_max = 1.22 人/(米·秒) @ ρ_c = 1.75 人/m²,与 Zhang et al. 2011
## (arXiv:1102.4766) 报告的 ρ≈2 相变点一致、落在经验带内。参数须按原文复核。
const FD_ENABLED: bool = true            # false = 回到旧行为(仅用于对照实验)
const FD_RHO_MAX: float = 5.4            # 人/m²,速度趋零的堵塞密度
const FD_GAMMA: float = 1.913            # Weidmann 形状参数
## 密度网格边长。必须与**验证基本图时用的尺度**一致(宏观观测是 5 m):
## 原取 2.5 m,人群成团时细网格给出更高的局部密度 -> 律减速更多 ->
## 在"5 m 尺度测得的密度"上看起来系统性偏慢(实测偏慢 ~25%)。
## 教训:施加速度律的密度尺度必须等于验证该律的密度尺度。
const FD_DENSITY_CELL: float = 5.0       # m
const FD_DENSITY_PERIOD: float = 0.25    # s,密度网格刷新周期
const FD_MIN_SPEED_FRAC: float = 0.05    # 最低速度 = 该行人自由速度 × 此值,防完全冻死
## V1:避让不得让人跑得比自己的期望速度更快。修复前 max_speed=2.0 > 最大期望 1.6,
## 实测 11.9% 的单元平均速度 > 1.6,最高顶到 2.00,这正是"越挤越快"的来源。
const FD_CAP_MAX_SPEED: bool = true
## 标定增益(2026-08-21 夜实测后加):把 Weidmann 律施加在**期望**速度上之后,
## RVO 避让会**再**减一次速,于是实际速度 = 律值 × RVO效率(<1),形成拥挤效应的
## 双重计数。实测中低密度段(ρ<2,该段 RVO 减速占主导)本仿真/Weidmann 比值 0.777,
## 故取 g = 1/0.777 ≈ 1.29 补偿。高密度端比值已接近 1(0.94),由律本身趋零兜住,
## 不会因这个增益跑快。预期 q_max 0.99 -> 1.27,落入经验带 1.2-1.4。
## **这是显式标定,不是"恰好吻合"** —— 论文里须如实报出该增益及其来源。
## B2 重标(2026-09-05,rooms_v1 环境):1.29 是旧环境(v3cal)的标定值;rooms 几何
## 变了 RVO 效率随之变,1.29 在中高密度段过度补偿(ρ1.3-1.8 偏快 +12%、
## ρ1.8-2.5 偏快 +21%,q_max 1.45 出经验带,FD 判读不通过)。两点探针
## (g=1.0 / g=1.2,python/runs/fdcal/)内插取 g=1.2:秩相关 -0.94、
## 平均偏差 11%(门 15%)、q_max 1.23 回到带内,**判读通过**。残差:ρ<0.6 段
## 偏慢 -16~-17%,被速度帽钉住、对 g 不敏感(5 m 单元平均混入排队/找牌/避让
## 的涌现效应),增益治不了 —— 记 limitation(详见 2026-09-05-fd-recalibration
## 交接文档)。**采纳 g=1.2 会作废全部已有数据,重采+重训代价见交接文档;
## 正式采纳前这里的工作值以用户裁决为准。**
const FD_SPEED_GAIN: float = 1.2

# ---- V3 (2026-08-21): 标识服从率 ---------------------------------------------
## 修复前所有行人**100% 服从**标识,这正是连续介质模型被批评的那个理想化假设
## ("全员理性服从"),我们付了微观仿真的算力代价却继承了它的弱点。
## 现场实证(Galea et al. 2017, Fire Safety J., DOI 10.1016/j.firesaf.2017.03.022):
## ADSS 现场注意率约 65.6%,引导成功率 48.6%-66.7%(其中约 48.6% 的人放弃了
## 距自己最近的出口)。这里用"敏感/不敏感"两类近似:不敏感者永不改读标识,
## 保持自己的选择(几何最近或已有目标)。
## 默认 0.60 取该区间中位;每章可按需标定,并在论文中报出所用值。
const SIGN_COMPLIANCE_RATE: float = 0.60
## 服从率是否生效。false = 回到 100% 服从(仅用于对照实验:量化"理想服从假设"的偏差)
const SIGN_COMPLIANCE_ENABLED: bool = false  # 2026-09-10 新家族基线:全员服从(服从率线已裁决放弃)

const SIGN_VIEW_DISTANCE: float = 40.0  # m, sign DISCOVERY distance (view cone; spec 2026-08-13, was 15m)
const SIGN_VIEW_HALF_ANGLE_DEG: float = 60.0  # deg, pedestrian view cone half angle
# Sign-seeking behavior (spec 2026-08-13): pedestrians actively look for signs.
const SIGN_CONTROL_RADIUS: float = 30.0  # [旧口径,2026-09-10 起被 SIGN_READ_* 取代,保留兼容]
## 导向牌可读范围(2026-09-10,按标识设计经验公式:可读距离 ~= 100 x 主文字字高,
## 视认距离 ~= 250 x 字高;可读水平角为板面法线 +-30 度——文献见
## docs/superpowers/specs/2026-09-10-waiting-hall-code-design.md 第 3b 节)。
## 板面主文字字高(设计参数):0.2 m -> 可读 20 m,视认 50 m。悬挂牌双面可读。
## 2026-09-14 用户裁决:可见范围数值按规范资料口径固定(曾短暂改 static var
## 供 HUD 切换,已撤回);HUD 开关只控楔形可视化显示与否。
const SIGN_CHAR_HEIGHT: float = 0.2
const SIGN_READ_DISTANCE: float = 20.0
const SIGN_DETECT_DISTANCE: float = 50.0
const SIGN_READ_HALF_ANGLE: float = 30.0  # 度
const EXPLORE_STEP_RADIUS: float = 5.0  # m, SEEK random-point step radius (distance-triggered, not time)
const DECISION_INTERVAL: float = 0.5  # s between pedestrian decision ticks
const SIGN_READ_COOLDOWN: float = 6.0  # s cooldown after reading a sign (anti-oscillation)
## 冷却 2.0 -> 6.0(2026-09-14 用户裁决,治踱步):多牌楔形重叠时,agent 冷却
## 一过就换目标,窗内翻转噪声污染 6 s 分辨率的世界模型训练信号。提到宏窗级
## 后每窗至多重估一次,窗内目标一致。配合"最近牌为准"读牌规则(同日裁决)。

## 2026-11-28 用户设定(标识牌重排为 11 块):行人一生最多接受几次标识牌指引。
## 每按牌指向定下/改派出口计一次(含第一次);达上限后不再听牌,继续走向当前
## 出口 —— 治"沿途两块牌方向相反 → 来回踱步"。兜底最近出口、自动最近出口、
## 集中改派不走读牌,不计。已达上限但当前没有出口目标的人仍可听(上限治的是
## 在出口间来回改派,不是让人无目标游走)。<= 0 = 不限(旧行为)。
## env STATION_SIGN_MAX_GUIDANCE 覆盖。
const SIGN_MAX_GUIDANCE: int = 3
## 2026-11-28 用户设定:每块牌的圆形覆盖半径(m)。> 0 时读牌区 = 以牌为圆心的圆
## (不分朝向、不设楔形角);新布局相邻牌间距 >= 20.7 m,取 10 m 则各圆互不重叠,
## 任一位置至多在一块牌的覆盖内。0 = 旧楔形口径(SIGN_READ_DISTANCE x ±30°)。
## 视锥发现距离(SIGN_VIEW_DISTANCE)与走近逻辑不变:看见牌 → 走近 → 进圆才读。
## env STATION_SIGN_COVERAGE_RADIUS 覆盖。
const SIGN_COVERAGE_RADIUS: float = 10.0

# Navigation mesh / agent dimensions (must match pedestrian.tscn NavigationAgent3D radius).
const NAV_CELL_HEIGHT: float = 0.1
const NAV_AGENT_RADIUS: float = 0.4
const NAV_AGENT_HEIGHT: float = 1.8

# TCP port for the WorldRPC NDJSON server (M3, external tool control channel).
const RPC_PORT: int = 11008

# RL episode plane (M3).
const FIXED_FPS: int = 60  # must match the --fixed-fps the env launches with
const DECISION_PERIOD: float = 2.0  # sim-seconds per RL decision step
## 集长 120 -> 252 s(2026-09-14 用户裁决:延长集长配合大型站 240x80 档,
## 走行 100-200 m 级,126 s 集内大部分在途;252 s = 42 窗 x 6 s,覆盖
## 走行-排队-消散全相位)。B5 历史注:曾临时放宽 480 s 后还原 120,本次为
## 新档位正式口径。
const MAX_EPISODE_TIME: float = 252.0
## B5(2026-09-05, 已还原): G2 采集期间临时放宽到 480 s(N<=600 完整疏散)，
## 采集完成(rooms_v2cal/g2L_n*)后即还原 120.0。物理律未动，已有数据不受影响。

# M5 time dilation: engine-level global time scale (`-- --time-scale K`).
# All behavior rates are delta-driven (audit 2026-08-10: only episode_controller
# frame-counting needed adjustment), so one knob scales the whole sim uniformly.
# Default 1.0 = legacy behavior byte-identical. Set by WorldRPCServer at boot.
static var TIME_SCALE: float = 1.0

## RP1(2026-09-27 用户裁决): 物理时间预算覆盖,由 `-- --max-episode-time S`
## 设置(sim-秒,即物理秒)。>0 时 done 判定用它且**与 TIME_SCALE 解耦**
## (time_scale 只压缩 wall-clock,不改物理时长 = "wall 压缩"语义);
## =0(缺省)走旧"时间膨胀"语义 MAX×k,k=1 逐位不变。
static var MAX_EPISODE_TIME_OVERRIDE: float = 0.0

## RP6(2026-09-28): mid-egress exit closure(RP 线降级轴)。缺省 false =
## 旧行为逐位不变;仅在启动带 `-- --exit-closure` 时 close_exit RPC 生效,
## 无 flag 时该 RPC 直接报错,episode 不受影响。
static var EXIT_CLOSURE_ENABLED: bool = false

## Effective episode budget, sim-seconds:
## - override > 0 (wall-compression semantics): fixed physical budget.
## - override = 0 (legacy time-dilation semantics): MAX × k. Travel share ÷k
##   (240 sim-s at 1.4m/s ≡ 120 story-s at 2.8m/s); Python restores
##   story-time as sim_time / k on output.
static func effective_max_episode_time() -> float:
	if MAX_EPISODE_TIME_OVERRIDE > 0.0:
		return MAX_EPISODE_TIME_OVERRIDE
	return MAX_EPISODE_TIME * TIME_SCALE

# Door-queue absorption model (M5c): exits are rate-limited FIFO queues, not
# walk-through triggers. width is a throughput parameter ONLY — geometry is
# untouched (user decision 2026-08-07: entering the door region = queueing;
# periodic absorption = evacuated; no physical narrowing).
const DOOR_REGION_RADIUS: float = 2.0   # m, door-region circle radius (门两侧各半圆)
const QUEUE_CONTACT_RADIUS: float = 0.8 # m, touching-a-queued-agent distance (2×NAV_AGENT_RADIUS)
## 出生最小间距(2026-09-10):>0 时 reset 采样点拒绝落在已有行人 0.6m 内,
## 消除 t=0 重叠刚体的脱嵌弹射(1000 人 0.6 人/m2 级密度下实测 203 人穿墙)。
## 0 = 关(旧行为逐位不变)。env: STATION_SPAWN_MIN_SEP 可覆盖。
const SPAWN_MIN_SEP: float = 1.0   # >= 2x NAV_AGENT_RADIUS(0.8),出生零嵌入+可辨间距
const SPAWN_NAV_DISTANCE_MAX: float = 0.6  # 候选点可偏离 navmesh 的最大 XZ 距离(m)
## RVO safe_velocity 硬钳制(2026-09-10):行人位置是直接积分(无墙体碰撞),
## 拥挤时避让分量爆炸会把人推出墙外(实测 104 人/10s)。>0 时钳制,0 = 关。
## env: STATION_SAFE_VEL_CLAMP 可覆盖。
const SAFE_VEL_CLAMP: float = 2.0
const SPECIFIC_FLOW: float = 1.3        # persons/(m·s), hyperparameter (SFPE/Weidmann range)
const EXIT_WIDTH_DEFAULT: float = 1.0   # m, fallback when a layout exit omits "width"
const QUEUE_JOIN_SCAN_PERIOD: float = 0.2  # s between queue-join scans
## B6(2026-09-06):SEEK 超时兜底(缺陷立项 2026-09-06-straggler-defect-fix.md)。
## 默认关 = "纯找牌无兜底"旧口径逐位不变。开启后:SEEK 累计 SIGN_SEEK_
## FALLBACK_TIME 秒仍无出口目标的行人,目标改为**最近出口**(真实对应:
## 游荡一分钟后必然看见门洞;含不服从者——他们不读牌,但没有出口目标时
## 同样需要归宿,否则永久游走,实测占人群 ~35-41%)。
## 运行时用环境变量 STATION_SEEK_FALLBACK 覆盖:未设=用这里的默认;
## "0"=关;正数=开启且兜底秒数取该值。
const SIGN_SEEK_FALLBACK_ENABLED: bool = true
const SIGN_SEEK_FALLBACK_TIME: float = 60.0
## 2026-09-14 裁决链说明:R7"楔形外读牌=0"按字面验收(SIGN_SIGHT_READ=false)
## 后,出口信息只能在楔形内获得;游荡者可能 130 s 不经过任何楔形 → 无目标
## 滞留(R6 需 =0)。B6 兜底是唯一归宿机制:SEEK 累计 60 s 未获目标 → 改指
## 最近出口(语义 = "游荡超时后看见了门洞",不是读牌,检测器按 fb 标记豁免
## R7)。env STATION_SEEK_FALLBACK 覆盖("0"=关,对照实验)。
## B8 配套(同上裁决链):APPROACH 态连续失牌超时秒数。视距读牌关闭后,
## APPROACH 见不到牌会永远困在本态(回不到 SEEK,兜底轮不到,实测集末
## 37 人全部 t=0.1 入 APPROACH 至终),6 s 失牌退回 SEEK 重新探索。
## 0 = 关(旧行为);env STATION_APPROACH_BLIND 覆盖。
const APPROACH_BLIND_TIME: float = 6.0
## B9(2026-09-07, 用户设定):不服从者 = "第一眼跟随者"。开启后不服从者
## 接受**视野内第一块可读牌**指向的出口并从此不改派;关闭(默认)= 旧口径
## (完全不读牌,35% 人群永续无目标游走)。运行时覆盖走
## Pedestrian.first_sight_static(env STATION_FIRST_SIGHT),SimParams 成员
## 必须为 const(本类无常例,全部静态访问)。
const NONCOMPLIANT_FIRST_SIGHT: bool = false
## B7(2026-09-06, 用户批准):滞留修复第二批。默认关 = 旧行为逐位不变;
## 运行时 STATION_SIGN_SIGHT / STATION_QUEUE_ADVANCE 覆盖("1"=开)。
## 视距读牌:行人看见牌(视线可达)即获得该牌的目标出口并走近——
## 不再要求走进控制半径才读(修"卡在牌前 8 m 永不获得目标"缺陷人群)。
## 队列物理前进:已入队者随前面的人被吸收朝门洞推进,不再定在入队点。
## 2026-09-14 用户裁决(诊断第 7 轮):R7"楔形外读牌 = 0"按字面验收
## ——出口信息只允许在可读楔形内获得,故 SIGN_SIGHT_READ 关回 false
## (视锥 40 m 发现只引导走近 APPROACH,不直接获知);排队语义按
## "前面被吸收、后面补上去"裁为准,QUEUE_ADVANCE 开 true(已入队者
## 随吸收朝门洞推进)。两者均可用 env 覆盖做对照(STATION_SIGN_SIGHT /
## STATION_QUEUE_ADVANCE)。
const SIGN_SIGHT_READ: bool = false
const QUEUE_ADVANCE: bool = true
## RC3(2026-09-14 诊断第 4 轮):首选速度恒定右舷侧偏角(度)。
## 治"RVO 相切死锁":对向流交汇处 agent 以 2xradius(0.8 m)间距形成对称环,
## ORCA 互让解在两侧交替 → 位移精确为零的永久 standoff(实测 360 人冻在主通道,
## 集末存活 402 的主体)。恒定侧偏 = 真实行人的横向偏好(heterogeneous lateral
## preference),使首选速度不再严格对穿对方质心,对称解破缺。
## 0 = 关(旧行为逐位不变);env STATION_RVO_SIDE_BIAS 可覆盖(对照实验)。
const RVO_SIDE_BIAS_DEG: float = 8.0

# LLM journey agent (M4a).
const LOOK_RADIUS: float = 25.0  # m, look() perception radius
const INTERACT_RADIUS: float = 2.5  # m, interact() proximity requirement
const JOURNEY_WALK_SPEED: float = 2.0  # m/s, journey agent walk speed

# M-tier crowd (M5): fidelity downgrade only — behavior params shared with S-tier.
const DECISION_INTERVAL_M: float = 1.0  # s, M-tier decision tick (downclocked)
const M_TIER_OCCLUSION_RAYCAST: bool = false  # false = pure view-cone visibility (perf)

# Rebased reward (2026-08-07 policy-signal fix): R' = w_evac*(Δevacuated − avail) − γ*imbalance,
# where avail = Σ_e min(width_e*SPECIFIC_FLOW*DECISION_PERIOD, start_queue_e) is the policy-
# independent capacity flow. α/β below are retained as constants but no longer applied in the
# reward formula (canceled by the baseline — see episode_controller._finish_step).
const REWARD_W_EVAC: float = 1.0
const REWARD_ALPHA: float = 0.1  # [unused in reward] time cost per decision-period
const REWARD_BETA: float = 0.5   # [unused in reward] peak-density penalty weight
const REWARD_GAMMA: float = 1.0  # exit-load-imbalance penalty weight  # M5 C-line: utilization-CV scale (was 0.3 head-count CV)
const REWARD_TERMINAL_BONUS: float = 10.0  # bonus when fully evacuated
