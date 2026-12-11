"""Layout variant generator: perturb the base station layout to produce N
structurally-distinct layouts for layout-conditioned world-model training and
held-out generalization tests (spec §7, §8 stage 4). Perturbs exit positions
and sign positions/yaw; keeps floor/walls fixed and, by default, spaces
topology fixed so variants share the schema but differ in control-relevant
geometry. With topo=True each variant additionally splits one axis-aligned
rectangle space in two along its longer axis (exits/walls/floor untouched:
exit count feeds the dynamics one-hot, walls feed the navmesh).

`structural=True`(设计文档 F4,2026-08-15)另外扰动**世界模型真正编码几何的那
几个量**:出口宽度、出口数量、场地尺寸/长宽比、**障碍物场**、**非矩形可行走
轮廓**。不开这个开关时变体在这些项上与基础布局逐位相同 —— 图分支看到的几何
就是个常量,于是 M5c 那个"GNN 对拓扑不敏感"无法与"数据里没有几何变化"区分。

**闸机开口数不再作为扰动轴**(2026-08-15 用户决策)。实测:闸机线只覆盖
x∈[-40,40] 而场地宽 160 m,两侧各 40 m 完全敞开,开口从 6 减到 2 只把该行
connect 均值从 0.844 推到 0.708(低连通单元 3→10),行人绕过去即可,不构成对
大厅的分割。真正要考的是"算法能否适应不同空间形状",所以改用障碍物场 + 非矩形
轮廓:它们直接在 `walkable` / `connect` 两个通道上造成大范围变化(基础布局只有
8 根 1.5×1.5 的柱子 = 场地面积的 0.19%,那个通道此前几乎是常量)。
"""
from __future__ import annotations
import json, os
import numpy as np

#: F4:出口宽度档位(m)。与 SimParams.SPECIFIC_FLOW 一起决定门的吸收吞吐。
EXIT_WIDTHS = (0.8, 1.0, 1.5, 2.0, 2.5)
#: F4:出口数量范围(用户已确认允许 3–5)。
EXIT_COUNT_RANGE = (3, 5)
#: F4:场地各轴缩放范围(长宽比因此也变)。宽度类量**不缩放**(行人尺度)。
FLOOR_SCALE_RANGE = (0.75, 1.25)
#: F4:额外障碍物(方块/隔断)数量范围。基础布局那 8 根柱子照旧保留。
OBSTACLE_COUNT_RANGE = (0, 10)
#: F14(2026-08-21):牌数(= 智能体数)扰动范围。上界受 cell_state.MAX_SIGNS=12 约束。
#: 为什么必须扰动:架构上"动作即图边 + 逐牌读出"本就与牌数无关,但 40 个变体里
#: 牌数**恒为 8**,这条泛化性从未被检验;而 Graph Dreamer(WiML@NeurIPS 2025)明确
#: 声称"可变执行器数量",审稿人会精确问到这一点。
SIGN_COUNT_RANGE = (6, 12)
#: F4:障碍物边长范围(m)。上界取 8 —— 再大就等于把大厅切断,那属于轮廓变化。
OBSTACLE_SIZE_RANGE = (1.5, 8.0)
# 一部分障碍物取细长比例(隔断墙)。实测方块型障碍物只推动 `walkable`,对
# `connect` 几乎无效:一个 8 m 的方块放在 8x5 m 的单元里,行人从旁边绕过去,
# 相邻单元的绕行比仍接近 1。真正切断相邻性的是长隔断。
PARTITION_PROB = 0.35
PARTITION_LEN_RANGE = (12.0, 32.0)
PARTITION_THICK_RANGE = (0.8, 2.0)
# ---- 房间块(2026-08-29 用户二次反馈:不要一条条座椅排,要"几个房间大小的
# ---- 矩形障碍物"在平面内随机摆放,彼此不撞、与平面图墙体不撞,丰富空间变化)。
# ---- spawn 点会被 map_get_closest_point 吸附到最近 navmesh 点,故块**不需要**
# ---- 避开 spawn 区(与现有障碍物家族同口径);碰撞约束见 _add_room_blocks。
ROOM_COUNT_RANGE = (2, 4)        #: 每布局房间块数(含端点)
#: 单块面积 = 场地面积 × 此比例(用户 2026-08-29 指定"每个障碍物块占10%")。
#: 按生成时的实际场地算 —— 变体场地缩放(0.75–1.25 双轴)后自动跟随。
ROOM_AREA_FRAC = 0.10
#: 块长宽比采样范围(短:长;采样后随机横竖)。上限比初值(1.7)宽:10% 的块
#: 短边 ≈ 半场高,z 向可动窗口天生极窄(实测 bh≈30 时只剩 ±1.7 m),第 3/4
#: 块可行率仅 0.6%;放宽到 2.2 让短边可降到 ~20 m,块才真正"摆得开"。
#: 面积仍精确等于 ROOM_AREA_FRAC × 场地。
ROOM_ASPECT_RANGE = (0.45, 2.2)
#: 与结构墙(外墙/长隔断)的最小净距(m)。用户要求"不碰撞",1 m 即满足;
#: 曾用 3 m,实测被基座 8 根 1.5×1.5 柱子的栅栏逼到 0% 可放。
ROOM_WALL_PAD = 1.0
ROOM_PAD = 4.0                   #: 块与块之间最小走廊(m)
#: 房间块模式下,≤ 此长度的既有短墙段(基础布局的 8 根柱子)从场景移除:
#: 块取代旧散障碍("有 block 就够了",用户 2026-08-29),否则柱子栅栏会
#: 把大块逼到无处可放(见 ROOM_WALL_PAD 注释)。
ROOM_ABSORB_MAX_LEN = 4.0
#: 面积 ≥ 场地 × 此比例的既有墙记录视为"上一代房间块",重摆前移除。
#: 否则拿 station_layout_rooms.json(自带 4 块)当基座再生成,会叠成 6–8 块。
ROOM_REPLACE_MIN_FRAC = 0.05
#: 每块拒绝采样尝试数 = 欲放块数 × 此系数。10% 大块放到后几块时可行率掉到
#: 百分之几,40 次不够;纯 Python 采样,400 次也只有毫秒级。
ROOM_ATTEMPTS_PER_BLOCK = 400
#: F4:出现非矩形可行走轮廓(切角)的概率,以及切角占各轴的比例范围。
NOTCH_PROB = 0.5
NOTCH_FRAC_RANGE = (0.15, 0.35)
#: 障碍物与出口/牌/闸机线的最小净距(m):贴着门放会直接堵死疏散。
_CLEARANCE = 4.0


def _perturb_xy(rng, xy, scale):
    return [float(xy[0] + rng.uniform(-scale, scale)),
            float(xy[1] + rng.uniform(-scale, scale))]

def _is_axis_rect(poly):
    if len(poly) != 4:
        return False
    xs = sorted({round(p[0], 9) for p in poly})
    zs = sorted({round(p[1], 9) for p in poly})
    return len(xs) == 2 and len(zs) == 2


def _split_space(rng, space):
    """Split an axis-aligned rectangle space into two along its LONGER axis,
    at a random fraction in [0.35, 0.65]. Returns (a, b), or None for
    non-rectangle polygons (topology perturbation then degrades to
    position-only for this variant — by design, never an error)."""
    poly = space["polygon"]
    if not _is_axis_rect(poly):
        return None
    xs = sorted({p[0] for p in poly}); zs = sorted({p[1] for p in poly})
    x0, x1 = xs; z0, z1 = zs
    frac = float(rng.uniform(0.35, 0.65))
    if (x1 - x0) >= (z1 - z0):  # 沿 x 切
        xm = x0 + frac * (x1 - x0)
        pa = [[x0, z0], [xm, z0], [xm, z1], [x0, z1]]
        pb = [[xm, z0], [x1, z0], [x1, z1], [xm, z1]]
    else:                        # 沿 z 切
        zm = z0 + frac * (z1 - z0)
        pa = [[x0, z0], [x1, z0], [x1, zm], [x0, zm]]
        pb = [[x0, zm], [x1, zm], [x1, z1], [x0, z1]]
    a = dict(space, id=space["id"] + "_a", polygon=pa)
    b = dict(space, id=space["id"] + "_b", polygon=pb)
    return a, b


# ---- F4: 结构扰动 --------------------------------------------------------

def _scale_floor(L, sx, sz):
    """按 (sx, sz) 缩放**全部坐标**:floor / walls / gate_line / exits / signs /
    spaces / hotspot_region / background_zone。

    逐个字段缩放而不是"只改 floor.size":墙、闸机、出口、分区多边形全是绝对坐标
    (基础布局钉在 160×60),只改 floor 会让墙飘在场地外、出口落到墙外面 —— 那样
    生成的不是"另一个场地",而是一个坏布局。宽度类量(exit width / gate_width /
    wall_thickness / hotspot_radius)**不缩放**:它们是行人尺度的物理量,缩放会
    连带改变门的吞吐,把"场地变大"和"门变宽"两个因子混在一起。
    """
    def p(xy):
        return [float(xy[0] * sx), float(xy[1] * sz)]

    w, h = L["floor"]["size"]
    # 与其他坐标一致地保留 3 位小数:否则墙边界(已 round)与半场宽差 1e-4,
    # 边界断言只能靠放松容差来过,那是把不一致藏起来。
    L["floor"]["size"] = [round(w * sx, 3), round(h * sz, 3)]
    for wall in L.get("walls", []):
        wall["from"], wall["to"] = p(wall["from"]), p(wall["to"])
    for e in L.get("exits", []):
        e["pos"] = p(e["pos"])
    for s in L.get("signs", []):
        s["pos"] = p(s["pos"])
    for sp in L.get("spaces", []):
        sp["polygon"] = [p(q) for q in sp["polygon"]]
    if "gate_line" in L:
        gl = L["gate_line"]
        gl["z"] = float(gl["z"] * sz)
        gl["from_x"], gl["to_x"] = float(gl["from_x"] * sx), float(gl["to_x"] * sx)
        gl["gate_xs"] = [float(x * sx) for x in gl["gate_xs"]]
    for key in ("hotspot_region", "background_zone"):   # [x0, z0, w, h]
        if key in L:
            x0, z0, rw, rh = L[key]
            L[key] = [float(x0 * sx), float(z0 * sz),
                      float(rw * sx), float(rh * sz)]


def _set_gate_openings(rng, L, n_gates):
    """闸机开口数(**已退役**,2026-08-15 用户决策:不再作为扰动轴)。

    保留函数体是因为 §9.8 那次实测结论要可复现:同一布局只改 gate_xs,6→2 开口
    把闸机线那一行的 connect 均值从 0.844 推到 0.708(低连通 3→10),方向对但量级
    小,且两侧各 40 m 敞开、绕行即可。想复现那条对比就直接调它。
    """
    gl = L.get("gate_line")
    if gl is None:
        return
    x0, x1 = float(gl["from_x"]), float(gl["to_x"])
    gw = float(gl.get("gate_width", 2.0))
    lo, hi = x0 + gw, x1 - gw
    if n_gates <= 1 or hi <= lo:
        xs = [0.5 * (lo + hi)]
    else:
        step = (hi - lo) / (n_gates - 1)
        jitter = 0.25 * step
        # 必须 clamp:抖动围绕**等距中心**加,两端中心本就贴着 [lo, hi] 边界。
        xs = [min(max(lo + i * step + float(rng.uniform(-jitter, jitter)), lo), hi)
              for i in range(n_gates)]
    gl["gate_xs"] = [float(round(x, 3)) for x in sorted(xs)]


# ---- F4: 障碍物场与非矩形轮廓(用户决策:算法要适应不同空间形状)-------

def _rect_of(cx, cz, w, h):
    return (cx - w * 0.5, cz - h * 0.5, w, h)


def _rect_hit(r, x, z, pad=0.0):
    x0, z0, w, h = r
    return (x0 - pad <= x <= x0 + w + pad) and (z0 - pad <= z <= z0 + h + pad)


def _rects_overlap(a, b, pad=0.0):
    ax, az, aw, ah = a
    bx, bz, bw, bh = b
    return not (ax + aw + pad <= bx or bx + bw + pad <= ax
                or az + ah + pad <= bz or bz + bh + pad <= az)


def _obstacle_as_wall(rect):
    """把一个矩形障碍物写成一条 `walls` 记录。

    `_build_wall` 支持逐段 `thickness`(基础布局那 8 根柱子就是这么写的),所以
    一条"短而厚"的墙段**就是**一个方块 —— Godot 侧零改动,navmesh bake 会自动
    在它周围挖开。长边写进 from/to,短边写进 thickness。
    """
    x0, z0, w, h = rect
    cx, cz = x0 + w * 0.5, z0 + h * 0.5
    if w >= h:
        return {"from": [round(x0, 3), round(cz, 3)],
                "to": [round(x0 + w, 3), round(cz, 3)],
                "thickness": round(float(h), 3)}
    return {"from": [round(cx, 3), round(z0, 3)],
            "to": [round(cx, 3), round(z0 + h, 3)],
            "thickness": round(float(w), 3)}


def _forbidden_rects(L, include_signs=True):
    """障碍物不能落进去的区域:出口/牌周围的净距,以及闸机线那条带。

    `include_signs=False` 给房间块用:牌可以事后挪出(`_move_signs_out_of`,
    与切角同口径),10% 的块若连牌净距也避开,在这类带牌基座上无处可放
    (2026-08-29 实测:8 牌两排净距把大厅切成带状,24–40 m 的块 0% 可放)。
    出口/闸机线是结构性吸收/通道,仍然必须避开。
    """
    out = []
    for e in L.get("exits", []):
        out.append(_rect_of(e["pos"][0], e["pos"][1], 2 * _CLEARANCE, 2 * _CLEARANCE))
    if include_signs:
        for s in L.get("signs", []):
            out.append(_rect_of(s["pos"][0], s["pos"][1], 2 * _CLEARANCE, 2 * _CLEARANCE))
    gl = L.get("gate_line")
    if gl is not None:
        out.append((float(gl["from_x"]) - _CLEARANCE,
                    float(gl["z"]) - _CLEARANCE,
                    float(gl["to_x"] - gl["from_x"]) + 2 * _CLEARANCE,
                    2 * _CLEARANCE))
    return out


def _add_obstacles(rng, L, n, placed=None):
    """在场地内散布 n 个矩形障碍物(方块/隔断),避开出口/牌/闸机线并互不相接。

    拒绝采样而不是"算好位置":几何约束(净距、互不重叠、留在场地内)组合起来没有
    简单闭式解,而失败的代价只是这一次少放一个障碍物 —— 障碍物数量本来就是要
    扰动的量,少放一个不影响任何不变量。

    `placed`:共享的已放矩形列表(座椅组先放时传入,让障碍物绕开座椅组);
    缺省 None 时行为与旧版逐位一致。
    """
    w, h = L["floor"]["size"]
    if placed is None:
        placed = [(-w * 0.5 - 1e9, 0, 0, 0)][:0]           # 空列表,保持类型
    forbidden = _forbidden_rects(L)
    added = 0
    for _ in range(n * 12):                             # 上限次数,失败即放弃
        if added >= n:
            break
        if rng.random() < PARTITION_PROB:              # 细长隔断
            lo = float(rng.uniform(*PARTITION_LEN_RANGE))
            th = float(rng.uniform(*PARTITION_THICK_RANGE))
            ow, oh = (lo, th) if rng.random() < 0.5 else (th, lo)
        else:                                          # 方块
            ow = float(rng.uniform(*OBSTACLE_SIZE_RANGE))
            oh = float(rng.uniform(*OBSTACLE_SIZE_RANGE))
        # 细长隔断可能比缩放后的场地还长 —— 这一次采样直接放弃,不要把它硬压
        # 进场地(压出来的是贴边的假墙)。
        mx, mz = w * 0.5 - ow, h * 0.5 - oh
        if mx <= -mx or mz <= -mz:
            continue
        cx = float(rng.uniform(-mx, mx))
        cz = float(rng.uniform(-mz, mz))
        r = _rect_of(cx, cz, ow, oh)
        if any(_rects_overlap(r, f) for f in forbidden):
            continue
        # 障碍物之间留 3 m 通道:两块贴在一起会造出一条谁都过不去的假墙
        if any(_rects_overlap(r, q, pad=3.0) for q in placed):
            continue
        placed.append(r)
        L.setdefault("walls", []).append(_obstacle_as_wall(r))
        added += 1
    return added


def _wall_rect(w, default_t=0.4):
    """一条 walls 记录的外接矩形(中心线 ± 半厚,与 _add_box_segment 挤出语义一致)。"""
    x0, x1 = sorted((float(w["from"][0]), float(w["to"][0])))
    z0, z1 = sorted((float(w["from"][1]), float(w["to"][1])))
    t = float(w.get("thickness", default_t))
    if x1 - x0 >= z1 - z0:
        zc = (z0 + z1) / 2
        return (x0, zc - t / 2, x1 - x0, t)
    xc = (x0 + x1) / 2
    return (xc - t / 2, z0, t, z1 - z0)


def _move_signs_out_of_blocks(L, placed):
    """把落在任一房间块内的牌挪出(切角同口径);多轮是因为一块把牌推进
    另一块时,下一轮再捞出来。"""
    for _ in range(3):
        changed = False
        for r in placed:
            before = [(s["id"], tuple(s["pos"])) for s in L.get("signs", [])]
            _move_signs_out_of(L, r)
            after = [(s["id"], tuple(s["pos"])) for s in L.get("signs", [])]
            changed = changed or before != after
        if not changed:
            break


def _add_room_blocks(rng, L, placed):
    """放 2–4 个实心矩形房间块(普通 walls 记录,无语义标签),拒绝采样。返回块数。

    单块面积 = 场地面积 × ROOM_AREA_FRAC(用户指定 10%),长宽比在
    ROOM_ASPECT_RANGE 内随机、朝向随机。约束(用户 2026-08-29):块与块互不
    碰撞(ROOM_PAD 走廊);与结构墙(外墙/长隔断/切角封墙)净距 ROOM_WALL_PAD;
    避开出口净距区。闸机线在房间块模式下由 `_perturb_shape` 整体移除
    (用户 2026-08-29:"场景中不需要有闸机")。
    **标识牌不避**:块放好后把落在块内的牌挪出(`_move_signs_out_of`,
    切角同口径)。spawn 点被 navmap 吸附到块边,无需避 spawn 区(见模块注释)。
    旧的小墙段(柱子)已在进入本函数前移除。
    """
    w, h = L["floor"]["size"]
    wall_rects = [_wall_rect(v, float(L.get("wall_thickness", 0.4)))
                  for v in L.get("walls", [])]
    forbidden = _forbidden_rects(L, include_signs=False) + wall_rects
    # B6(2026-09-06):门洞接近走廊保护——每个出口沿其法线方向延伸至对面墙、
    # 宽度 = 门宽 + 2×ROOM_WALL_PAD 的走廊,块不得进入。治滞留缺陷:块落在
    # 净距(4 m)线外即可封死门洞接近通道,行人挤压在块前 6-10 m 永久滞留
    # (2026-09-06-straggler-defect-fix.md 实测 18-50% 滞留)。
    corridors = []
    for e in L.get("exits", []):
        ex, ez = float(e["pos"][0]), float(e["pos"][1])
        half = float(e.get("width", 1.0)) * 0.5 + ROOM_WALL_PAD
        if abs(ex) >= w * 0.5 - 1.0:      # 东/西门:走廊沿 x 全跨
            corridors.append((-w * 0.5, ez - half, w, 2 * half))
        else:                              # 南/北门:走廊沿 z 全跨
            corridors.append((ex - half, -h * 0.5, 2 * half, h))
    want = int(rng.integers(ROOM_COUNT_RANGE[0], ROOM_COUNT_RANGE[1] + 1))
    added = 0
    area_target = ROOM_AREA_FRAC * w * h
    for _ in range(want * ROOM_ATTEMPTS_PER_BLOCK):     # 拒绝采样上限
        if added >= want:
            break
        ratio = float(rng.uniform(*ROOM_ASPECT_RANGE))
        bw = (area_target * ratio) ** 0.5               # bw*bh ≡ area_target
        bh = (area_target / ratio) ** 0.5
        if rng.random() < 0.5:                          # 随机横竖朝向
            bw, bh = bh, bw
        # 中心范围 = 半场 − 半块 − 净距(对称,块两边缘都能贴到净距线)。
        # 初版误写成 w/2 − bw − 1(从 _add_obstacles 抄来,那里同样的偏差
        # 使旧障碍系统性偏西偏下——flag 关闭被金样本锁住不能顺手改),后果是
        # 块永远够不到东侧,第 3/4 块必死。
        mx = w * 0.5 - bw * 0.5 - ROOM_WALL_PAD
        mz = h * 0.5 - bh * 0.5 - ROOM_WALL_PAD
        if mx <= 0 or mz <= 0:                          # 这个长宽比在场内放不下
            continue
        cx = float(rng.uniform(-mx, mx))
        cz = float(rng.uniform(-mz, mz))
        r = _rect_of(cx, cz, bw, bh)
        if any(_rects_overlap(r, f, pad=ROOM_WALL_PAD) for f in forbidden):
            continue
        if any(_rects_overlap(r, q, pad=ROOM_PAD) for q in placed):
            continue
        if any(_rects_overlap(r, c, pad=0.0) for c in corridors):
            continue
        # 不挂 kind 之类的语义名称(用户 2026-08-29:障碍物就是障碍物,
        # 房间块够了);渲染/测试按几何(面积≈10% 场地)识别,不靠标签。
        L.setdefault("walls", []).append(_obstacle_as_wall(r))
        placed.append(r)
        added += 1
    return added


def _notch_rect(rng, L):
    """在四个角里挑一个切角矩形,要求角内不含出口(含了就换角)。"""
    w, h = L["floor"]["size"]
    fx = float(rng.uniform(*NOTCH_FRAC_RANGE))
    fz = float(rng.uniform(*NOTCH_FRAC_RANGE))
    nw, nh = w * fx, h * fz
    corners = [(-w * 0.5, -h * 0.5), (w * 0.5 - nw, -h * 0.5),
               (-w * 0.5, h * 0.5 - nh), (w * 0.5 - nw, h * 0.5 - nh)]
    for j in rng.permutation(len(corners)):
        r = (corners[int(j)][0], corners[int(j)][1], nw, nh)
        if any(_rect_hit(r, e["pos"][0], e["pos"][1]) for e in L.get("exits", [])):
            continue
        return r
    return None


def _seal_notch(L, r):
    """用两道墙把切角封死 —— 可行走区域因此变成 L 形(非矩形轮廓)。"""
    x0, z0, nw, nh = r
    x1, z1 = x0 + nw, z0 + nh
    w, h = L["floor"]["size"]
    on_left = abs(x0 + w * 0.5) < 1e-6
    on_bottom = abs(z0 + h * 0.5) < 1e-6
    vx = x1 if on_left else x0        # 竖墙的 x
    hz = z1 if on_bottom else z0      # 横墙的 z
    L.setdefault("walls", []).extend([
        {"from": [round(vx, 3), round(z0, 3)], "to": [round(vx, 3), round(z1, 3)]},
        {"from": [round(x0, 3), round(hz, 3)], "to": [round(x1, 3), round(hz, 3)]},
    ])


def _clip_rect_avoid(rect, notch):
    """把 rect 缩到不与 notch 相交的**最大**子矩形(四个候选里取面积最大)。

    热点区/背景区是行人生成区:一旦有生成点落进被封死的切角里,那些人永远走不
    出来,episode 会拖到超时 —— 那不是"数据噪声大一点",是数据废掉。
    """
    x0, z0, w, h = rect
    nx0, nz0, nw, nh = notch
    nx1, nz1 = nx0 + nw, nz0 + nh
    cands = [
        (x0, z0, max(0.0, min(x0 + w, nx0) - x0), h),                  # 切角左侧
        (max(x0, nx1), z0, max(0.0, x0 + w - max(x0, nx1)), h),        # 右侧
        (x0, z0, w, max(0.0, min(z0 + h, nz0) - z0)),                  # 下方
        (x0, max(z0, nz1), w, max(0.0, z0 + h - max(z0, nz1))),        # 上方
    ]
    best = max(cands, key=lambda r: r[2] * r[3])
    return [round(float(v), 3) for v in best]


def _clip_space_polygons(L, notch):
    """把与切角相交的矩形分区裁成 L 形多边形(6 顶点)。

    Godot 侧的 `_point_in_polygon` 是通用射线法、`_polygon_area` 是鞋带公式,
    两者都吃凹多边形,所以这里可以放心产出非凸分区 —— 分区面积/密度才和真实
    可行走区域对得上。非矩形分区跳过(与 _split_space 同样的降级策略)。
    """
    nx0, nz0, nw, nh = notch
    nx1, nz1 = nx0 + nw, nz0 + nh
    for sp in L.get("spaces", []):
        poly = sp["polygon"]
        if not _is_axis_rect(poly):
            continue
        xs = sorted({p[0] for p in poly}); zs = sorted({p[1] for p in poly})
        x0, x1 = xs; z0, z1 = zs
        if x1 <= nx0 or nx1 <= x0 or z1 <= nz0 or nz1 <= z0:
            continue                                  # 不相交
        cx0, cx1 = max(x0, nx0), min(x1, nx1)
        cz0, cz1 = max(z0, nz0), min(z1, nz1)
        # 只处理"切角咬住分区的一个角"这种情形,否则退回不裁(宁可不裁,不可裁错)
        corner_x = x0 if abs(cx0 - x0) < 1e-6 else (x1 if abs(cx1 - x1) < 1e-6 else None)
        corner_z = z0 if abs(cz0 - z0) < 1e-6 else (z1 if abs(cz1 - z1) < 1e-6 else None)
        if corner_x is None or corner_z is None:
            continue
        kx = cx1 if corner_x == x0 else cx0           # 缺口在 x 上的内边界
        kz = cz1 if corner_z == z0 else cz0
        ring = [[x0, z0], [x1, z0], [x1, z1], [x0, z1]]
        # 用"矩形减角"的 L 形:沿被咬的角插两点、挪一点
        out = []
        for px, pz in ring:
            if abs(px - corner_x) < 1e-6 and abs(pz - corner_z) < 1e-6:
                out.extend([[kx, pz], [kx, kz], [px, kz]])
            else:
                out.append([px, pz])
        sp["polygon"] = [[round(float(a), 3), round(float(b), 3)] for a, b in out]


def _move_signs_out_of(L, r):
    """落在切角里的牌沿**穿入较浅**的那个轴挪出去(挪最小距离,不改牌数)。"""
    x0, z0, nw, nh = r
    x1, z1 = x0 + nw, z0 + nh
    for s in L.get("signs", []):
        px, pz = s["pos"]
        if not (x0 <= px <= x1 and z0 <= pz <= z1):
            continue
        dx = min(px - x0, x1 - px)
        dz = min(pz - z0, z1 - pz)
        if dx <= dz:
            s["pos"][0] = round(float(x0 - 1.0 if px - x0 < x1 - px else x1 + 1.0), 3)
        else:
            s["pos"][1] = round(float(z0 - 1.0 if pz - z0 < z1 - pz else z1 + 1.0), 3)


def _perturb_sign_count(rng, L):
    """F14:增删标志牌,使牌数(= 智能体数)在 SIGN_COUNT_RANGE 内变化。

    删:随机移除;增:在已有牌的位置附近抖动出新牌(不新造几何规则,避免把牌放进墙里 ——
    已有牌的位置本身已经是可行的)。新牌的初始指向沿用被复制那块牌的指向,
    随后由策略臂决定(动作是图边,初始值只影响 t=0 的一步)。
    牌序按 id 字母序排,与 obs / 联合动作的槽位序同源(排序错位曾静默发生过)。
    """
    signs = L.get("signs", [])
    if not signs:
        return
    want = int(rng.integers(SIGN_COUNT_RANGE[0], SIGN_COUNT_RANGE[1] + 1))
    while len(signs) > want and len(signs) > 1:
        signs.pop(int(rng.integers(0, len(signs))))
    k = 0
    while len(signs) < want:
        k += 1
        src = signs[int(rng.integers(0, len(signs)))]
        signs.append({"id": "sign_z_extra%d" % k,
                      "pos": _perturb_xy(rng, src["pos"], scale=6.0),
                      "yaw_deg": float(src.get("yaw_deg", 0.0)
                                       + rng.uniform(-45, 45)),
                      "target_exit": src.get("target_exit",
                                             L["exits"][0]["id"])})
    signs.sort(key=lambda x: x["id"])
    L["signs"] = signs


def _perturb_shape(rng, L, room_blocks=False):
    """障碍物场 + 可选非矩形轮廓。返回 (障碍物数, 是否切角)。

    `room_blocks` 开启时:块场景 —— 移除闸机线/柱子/上一代块,只放房间块,
    **不切角**(用户 2026-08-29),牌挪出块外;关闭时与本函数旧版行为逐位一致
    (先障碍物后切角)。返回数 = 房间块数(room 模式)。
    """
    notched = False
    if room_blocks:
        # 块场景的障碍物 = 房间块(用户:"有 block 就够了")。
        # 移除柱子级短墙段 —— 否则 1.5 m 柱子 pad 后成栅栏,10% 的块 0% 可放;
        # 也不再撒旧随机障碍(方块/隔断),几何供给全部由块承担。
        L["walls"] = [v for v in L.get("walls", [])
                      if max(abs(v["to"][0] - v["from"][0]),
                             abs(v["to"][1] - v["from"][1])) > ROOM_ABSORB_MAX_LEN]
        # 闸机线退役(用户 2026-08-29:"场景中不需要有闸机,它也是障碍物之一")。
        # 实测它坐在大厅中部,z 向禁区会把 bh≈h/2 的大块逼到 6% 可放。
        L.pop("gate_line", None)
        # 上一代房间块同样移除(幂等:块基座上再生成不叠块)。
        _fmin = ROOM_REPLACE_MIN_FRAC * L["floor"]["size"][0] * L["floor"]["size"][1]
        L["walls"] = [v for v in L["walls"]
                      if _wall_rect(v, float(L.get("wall_thickness", 0.4)))[2]
                      * _wall_rect(v, float(L.get("wall_thickness", 0.4)))[3] < _fmin]
        # 切角退役(用户 2026-08-29:"不需要切角了"):块已提供主要空间多样性,
        # 不再切角;可行性也不再被 L 形余区挤压。
        placed: list = []
        n_obs = _add_room_blocks(rng, L, placed)
        _move_signs_out_of_blocks(L, placed)
        return n_obs, notched
    placed: list = []
    n_plain = int(rng.integers(OBSTACLE_COUNT_RANGE[0], OBSTACLE_COUNT_RANGE[1] + 1))
    n_obs = _add_obstacles(rng, L, n_plain, placed=placed)
    if rng.random() < NOTCH_PROB:
        r = _notch_rect(rng, L)
        if r is not None:
            _seal_notch(L, r)
            _move_signs_out_of(L, r)
            _clip_space_polygons(L, r)
            for key in ("hotspot_region", "background_zone"):
                if key in L:
                    L[key] = _clip_rect_avoid(L[key], r)
            notched = True
    return n_obs, notched


def _new_exit_pos(rng, L):
    """新出口落在南/北墙内侧(z = ±(H/2 - 1)),x 取中间 60% 的随机位置。

    与基础布局里 exit_north/exit_south 同款:这两个出口就是墙内侧的吸收标记,
    不需要墙上开洞(东/西两个才在墙的缺口里)。照它们的样子加,才不会造出一个
    卡在墙里的出口。
    """
    w, h = L["floor"]["size"]
    z = (h * 0.5 - 1.0) * (1.0 if rng.random() < 0.5 else -1.0)
    x = float(rng.uniform(-0.3 * w, 0.3 * w))
    return [round(x, 3), round(float(z), 3)]


def _retarget_signs(L, dropped_ids):
    """删出口后,把指向它的牌的 `target_exit` 改到几何最近的现存出口。

    `target_exit` 是回合开始时的初始指向(Godot 侧读它建牌)。留一个悬空 id
    会让 Godot 建牌时找不到目标 —— 这不是"数据里多一点噪声",是布局非法。
    """
    if not dropped_ids:
        return
    live = L["exits"]
    for s in L.get("signs", []):
        if s.get("target_exit") in dropped_ids:
            near = min(live, key=lambda e: (e["pos"][0] - s["pos"][0]) ** 2
                       + (e["pos"][1] - s["pos"][1]) ** 2)
            s["target_exit"] = near["id"]


def _perturb_structure(rng, L, i, room_blocks=False):
    """F4 的结构扰动:场地尺寸 → 出口(数量/宽度) → 形状(障碍物 + 切角)。

    顺序有讲究:先缩放场地(全字段),再定出口(净距要按缩放后的坐标算),最后放
    障碍物和切角(它们要避开出口和牌的最终位置)。闸机开口数已退役,见模块文档。
    """
    sx = float(rng.uniform(*FLOOR_SCALE_RANGE))
    sz = float(rng.uniform(*FLOOR_SCALE_RANGE))
    _scale_floor(L, sx, sz)

    exits = L["exits"]
    want = int(rng.integers(EXIT_COUNT_RANGE[0], EXIT_COUNT_RANGE[1] + 1))
    dropped = []
    while len(exits) > want:
        j = int(rng.integers(0, len(exits)))
        dropped.append(exits.pop(j)["id"])
    k = 0
    while len(exits) < want:
        k += 1
        exits.append({"id": f"exit_z_extra{k}", "pos": _new_exit_pos(rng, L),
                      "width": float(rng.choice(EXIT_WIDTHS))})
    for e in exits:
        e["width"] = float(rng.choice(EXIT_WIDTHS))
    exits.sort(key=lambda e: e["id"])       # 字母序 = obs / 动作槽位序
    _retarget_signs(L, set(dropped))

    _perturb_sign_count(rng, L)

    n_obs, notched = _perturb_shape(rng, L, room_blocks=room_blocks)
    L["name"] = "%s_v%d_e%ds%dob%d%s%s" % (L.get("name", "layout"), i, len(exits),
                                           len(L.get("signs", [])), n_obs,
                                           "n" if notched else "",
                                           "R" if room_blocks else "")


def generate_variants(base_path: str, n: int, seed: int, out_dir: str,
                      *, topo: bool = False, structural: bool = False,
                      room_blocks: bool = False) -> list[str]:
    base = json.load(open(base_path, encoding="utf-8"))
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for i in range(n):
        rng = np.random.default_rng(seed * 1000 + i)
        L = json.loads(json.dumps(base))  # deep copy
        for e in L.get("exits", []):
            e["pos"] = _perturb_xy(rng, e["pos"], scale=2.0)
        for s in L.get("signs", []):
            s["pos"] = _perturb_xy(rng, s["pos"], scale=3.0)
            s["yaw_deg"] = float(s.get("yaw_deg", 0.0) + rng.uniform(-45, 45))
        if topo:
            rects = [i for i, s in enumerate(L.get("spaces", []))
                     if _is_axis_rect(s["polygon"])]
            if rects:
                ri = int(rng.choice(rects))  # not `i`: would shadow variant idx
                pair = _split_space(rng, L["spaces"][ri])
                L["spaces"][ri:ri + 1] = [pair[0], pair[1]]
        if structural:
            _perturb_structure(rng, L, i, room_blocks=room_blocks)
        p = os.path.join(out_dir, f"layout_v{i}.json")
        json.dump(L, open(p, "w"))
        paths.append(p)
    return paths

def split_heldout(paths: list[str], k_heldout: int) -> tuple[list[str], list[str]]:
    paths = sorted(paths)
    return paths[:-k_heldout], paths[-k_heldout:]


def split_heldout_by_exit_count(paths: list[str], k_heldout: int):
    """留出集**必须**含出口数与训练集不同的变体,否则"规模无关"只是声称(G4)。

    做法:先按出口数分组,从**样本最少**的那一组开始往留出集里放 —— 那一组正是
    训练集最不可能覆盖到的规模。凑不满 k 个再按字母序补。
    """
    by_n: dict[int, list[str]] = {}
    for p in sorted(paths):
        ne = len(json.load(open(p))["exits"])
        by_n.setdefault(ne, []).append(p)
    held: list[str] = []
    for ne in sorted(by_n, key=lambda n: (len(by_n[n]), n)):
        for p in by_n[ne]:
            if len(held) < k_heldout:
                held.append(p)
    rest = [p for p in sorted(paths) if p not in set(held)]
    return rest, held


def split_heldout_whole_exit_groups(paths: list[str], k_heldout: int,
                                    exclude_count: int | None = None):
    """按**整组出口数**划分留出集 -> (rest, held, disjoint, held_counts)。

    `split_heldout_by_exit_count` 只保证"先取最稀有的一组",不保证留出集的出口数
    在训练集里**不出现**:实测 8 变体 + 4 出口的基准布局,留出集拿到 {4,4,3},而
    3 和 4 在训练集里都有 —— 那样 G4"规模无关"依旧只是声称,因为模型见过 4 出口
    的场景。这里改成整组地拿:一个出口数要么整组进留出集,要么整组留在训练集。

    exclude_count: 基准布局的出口数。它永远在训练集一侧(唯一有既往实测的布局),
    所以它那一组不能进留出集,否则同一出口数两侧都有。

    凑不满 k 个时**不悄悄降级**:返回 disjoint=False,让调用方决定是报警还是加大
    变体数 —— 静默地混进一个已见规模,指标上完全看不出来。
    """
    by_n: dict[int, list[str]] = {}
    for p in sorted(paths):
        by_n.setdefault(len(json.load(open(p))["exits"]), []).append(p)
    cand = [n for n in sorted(by_n, key=lambda n: (len(by_n[n]), n))
            if n != exclude_count]
    held: list[str] = []
    used: list[int] = []
    for n in cand:
        if len(held) >= k_heldout:
            break
        held += by_n[n]
        used.append(n)
    rest = [p for p in sorted(paths) if p not in set(held)]
    rest_counts = {len(json.load(open(p))["exits"]) for p in rest}
    if exclude_count is not None:
        rest_counts.add(int(exclude_count))
    disjoint = bool(held) and not (set(used) & rest_counts)
    return rest, held, disjoint, sorted(used)
