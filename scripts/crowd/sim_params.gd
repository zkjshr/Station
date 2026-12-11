class_name SimParams
## Centralized pedestrian behavior parameters (literature typical values,
## calibrated for the station-hall dynamic signage scenario).

const WALK_SPEED_MIN: float = 1.2  # m/s
const WALK_SPEED_MAX: float = 1.6  # m/s

# ---- 密度依赖速度(基本图) -----------------------------------------------------
## Weidmann (1993): v = v_free·[1 - exp(-γ(1/ρ - 1/ρ_max))]
## q_max = 1.22 人/(米·秒) @ ρ_c = 1.75 人/m²,与 Zhang et al. 2011 相变点一致。
const FD_ENABLED: bool = true            # false = 恒速(仅用于对照实验)
const FD_RHO_MAX: float = 5.4            # 人/m²,速度趋零的堵塞密度
const FD_GAMMA: float = 1.913            # Weidmann 形状参数
## 密度网格边长必须与验证基本图时用的尺度一致(宏观观测 5 m)。
const FD_DENSITY_CELL: float = 5.0       # m
const FD_DENSITY_PERIOD: float = 0.25    # s,密度网格刷新周期(在物理帧里按固定步长刷新)
const FD_MIN_SPEED_FRAC: float = 0.05    # 最低速度 = 自由速度 × 此值,防完全冻死
## 避让不得让人跑得比自己的期望速度更快。
const FD_CAP_MAX_SPEED: bool = true
## 标定增益(补偿 RVO 避让在中低密度段的二次减速;显式标定值,非自然涌现)。
const FD_SPEED_GAIN: float = 1.2

# ---- 标识服从率 ---------------------------------------------------------------
## 默认 100% 服从(SIGN_COMPLIANCE_ENABLED = false)。
## 如需研究部分服从对照,设环境变量 STATION_SIGN_COMPLIANCE=0.0~1.0(字面服从率),
## 或 "ideal" / "-1" 强制全员服从;不要改常量做对照,以免污染同批其他实验。
const SIGN_COMPLIANCE_RATE: float = 0.60
const SIGN_COMPLIANCE_ENABLED: bool = false

# ---- 标识牌发现与读牌 ---------------------------------------------------------
## 远处发现距离(视锥):行人看见牌 → 走近(APPROACH) → 进入 10 m 圆才读牌(GUIDED)。
const SIGN_VIEW_DISTANCE: float = 40.0
const SIGN_VIEW_HALF_ANGLE_DEG: float = 60.0
const EXPLORE_STEP_RADIUS: float = 5.0  # m, SEEK random-point step radius
const DECISION_INTERVAL: float = 0.5    # s between pedestrian decision ticks
const SIGN_READ_COOLDOWN: float = 6.0   # s cooldown after reading a sign (anti-oscillation)

## 2026-11-28 用户设定(标识牌重排为 11 块):行人一生最多接受几次标识牌指引。
## 每按牌指向定下/改派出口计一次(含第一次);达上限后不再听牌,继续走向当前出口。
## 已达上限但当前没有出口目标的人仍可听。<= 0 = 不限。env STATION_SIGN_MAX_GUIDANCE 覆盖。
const SIGN_MAX_GUIDANCE: int = 3
## 2026-11-28 用户设定:每块牌的圆形读牌半径(m),即读牌视距。不分朝向、无楔形角;
## 相邻牌间距 >= 20.7 m,取 10 m 则各圆互不重叠,任一位置至多在一块牌覆盖内。
## <= 0 = 关闭读牌。env STATION_SIGN_COVERAGE_RADIUS 覆盖。
const SIGN_COVERAGE_RADIUS: float = 10.0

# Navigation mesh / agent dimensions (must match pedestrian.tscn NavigationAgent3D radius).
const NAV_CELL_HEIGHT: float = 0.1
const NAV_AGENT_RADIUS: float = 0.4
const NAV_AGENT_HEIGHT: float = 1.8

# TCP port for the WorldRPC NDJSON server.
const RPC_PORT: int = 11008

# RL episode plane.
const FIXED_FPS: int = 60  # must match the --fixed-fps the env launches with
const DECISION_PERIOD: float = 2.0  # sim-seconds per RL decision step
const MAX_EPISODE_TIME: float = 252.0

# Global time scale (`-- --time-scale K`). Default 1.0 = real-time.
static var TIME_SCALE: float = 1.0

## `-- --max-episode-time S`(sim-秒):>0 时 done 判定用它且与 TIME_SCALE 解耦;
## =0(缺省)走 MAX_EPISODE_TIME × TIME_SCALE。
static var MAX_EPISODE_TIME_OVERRIDE: float = 0.0
static var EXIT_CLOSURE_ENABLED: bool = false

static func effective_max_episode_time() -> float:
	if MAX_EPISODE_TIME_OVERRIDE > 0.0:
		return MAX_EPISODE_TIME_OVERRIDE
	return MAX_EPISODE_TIME * TIME_SCALE

# Door-queue absorption model: exits are rate-limited FIFO queues, not
# walk-through triggers. Entering the scene green zone = queueing;
# periodic absorption = evacuated.
const DOOR_REGION_RADIUS: float = 2.0
const QUEUE_CONTACT_RADIUS: float = 0.8 # m, touching-a-queued-agent distance (2×NAV_AGENT_RADIUS)
## >0 时 reset 采样点拒绝落在已有行人该距离内,消除 t=0 重叠刚体弹射。
const SPAWN_MIN_SEP: float = 1.0
const SPAWN_NAV_DISTANCE_MAX: float = 0.6
## RVO safe_velocity 硬钳制(位置直接积分,防拥挤时避让分量爆炸把人推出墙外)。
const SAFE_VEL_CLAMP: float = 2.0
const SPECIFIC_FLOW: float = 1.3        # persons/(m·s), hyperparameter (SFPE/Weidmann range)
const EXIT_WIDTH_DEFAULT: float = 1.0   # m, fallback when an exit omits "width"
const QUEUE_JOIN_SCAN_PERIOD: float = 0.2  # s between queue-join scans

## SEEK 超时兜底:SEEK 累计 60 s 仍无出口目标 → 改指最近出口(语义 = 看见门洞)。
## env STATION_SEEK_FALLBACK 覆盖("0"=关;正数=开启且取该秒数)。
const SIGN_SEEK_FALLBACK_ENABLED: bool = true
const SIGN_SEEK_FALLBACK_TIME: float = 60.0
## APPROACH 态连续失牌超时秒数:超时退回 SEEK 重新探索;0 = 关。
const APPROACH_BLIND_TIME: float = 6.0
## 队列物理前进:已入队者随前面的人被吸收朝门洞推进。
const QUEUE_ADVANCE: bool = true
## 首选速度右舷侧偏角(度):破缺对向相遇的 RVO 对称互让死锁。
const RVO_SIDE_BIAS_DEG: float = 8.0

# M-tier crowd: decision tick downclocked; skip occlusion raycast for performance.
const DECISION_INTERVAL_M: float = 1.0
const M_TIER_OCCLUSION_RAYCAST: bool = false

# Episode reward: R' = w_evac*(Δevacuated − avail) − γ*imbalance (+ terminal bonus).
const REWARD_W_EVAC: float = 1.0
const REWARD_GAMMA: float = 1.0
const REWARD_TERMINAL_BONUS: float = 10.0
