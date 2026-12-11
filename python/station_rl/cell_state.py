# python/station_rl/cell_state.py
"""Godot `observe_cells()` -> 两种视图:栅格张量 与 类型化稀疏图(场景通用)。

设计依据 docs/superpowers/plans/2026-08-15-wm-data-collection-design.md §2.2/§2.3。
三条红线在这里体现:

R1 无场景固定维度
    通道数 = 6 + max_exits(意图分布零填充 + 有效掩码),与本场景的 4 出口 /
    8 标志牌无关。单元数由场地包围盒自动网格化得出,不用手工语义分区。
R2 离散化自动生成
    Godot 侧固定 5 m 单元 + 子采样可通行度;这里**绝不 resize**,只 padding。
    密度是每单位面积的量,缩放会改变一个像素的物理含义、跨场景不可比。
R3 置换等变
    图视图里动作是 sign->exit 的**有向边**(relation ACTION),不是定长动作向量。
    因此换一个场景(不同牌数/出口数)不需要改任何张量形状。

栅格通道序(C = 6 + max_exits):
    0 density   ped/m²  / _DENSITY_NORM
    1 speed     m/s     / _SPEED_NORM
    2 vx        m/s     / _SPEED_NORM   (RVO 避让后的实际流速,有符号)
    3 vz        m/s     / _SPEED_NORM
    4 walkable  [0,1]   可通行面积占比
                        (图视图另用 `connect` 通道当边权,见 cells_to_graph)
    5 canvas    1.0     本场景的真实画布;collate 零填充后padding 区为 0
    6.. intent  [0,1]   去往各出口的意图占比(按 exit_ids 序,零填充到 max_exits)

意图通道是这套输入相对"一张黑白密度图"的关键增量:同一个密度场配相反的意图
分布会演化成完全不同的未来,而标志牌控制的恰恰是意图。密度图看不见意图。
"""
from __future__ import annotations

import numpy as np

MAX_EXITS = 16         # 意图通道 / 出口节点的零填充上限
# blocks 族 4-5 出口 -> waiting_hall_code 族 7-14 出口(2026-09-10)
MAX_SIGNS = 40         # 标志牌节点 / 联合动作列的零填充上限(大型站 M 档 36 牌;虹桥启用时需再评估)
# blocks 族 8 牌 -> waiting_hall_code 族 9-21 牌(2026-09-10)
CELL_BASE_CHANNELS = 6  # density, speed, vx, vz, walkable, canvas
_DENSITY_NORM = 5.0    # ped/m²,拥挤上限量级
_SPEED_NORM = 1.5      # m/s,自由步速量级
_CONNECT_EPS = 0.05    # 绕行比低于此视为不连通(边直接不建)

# 节点类型 one-hot 列(cell / exit / sign)
CELL_NODE_TYPES = 3
# 图关系类型
REL_CELL_CELL = 0
REL_EXIT_CELL = 1
REL_CELL_EXIT = 2
REL_SIGN_CELL = 3
REL_CELL_SIGN = 4
REL_SIGN_EXIT = 5   # ← 动作边(随时间变化的唯一一类边)
REL_EXIT_SIGN = 6
N_CELL_RELATIONS = 7


def n_channels(max_exits: int = MAX_EXITS) -> int:
    return CELL_BASE_CHANNELS + max_exits


def _grid_shape(cells: dict) -> tuple[int, int]:
    g = cells["grid"]
    return int(g["nz"]), int(g["nx"])


def _f32(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)


def cells_to_raster(cells: dict, max_exits: int = MAX_EXITS) -> dict:
    """-> {"raster": [C, nz, nx] float32, "exit_valid": [max_exits] float32}.

    行主序 iz*nx+ix 与 Godot 侧 `_cell_index` 一致 —— reshape(nz, nx) 直接对上。
    """
    nz, nx = _grid_shape(cells)
    n = nz * nx
    ne = len(cells["exit_ids"])
    if ne > max_exits:
        raise ValueError(f"exits {ne} > max_exits {max_exits}: 提高 MAX_EXITS "
                         f"而不是丢弃出口(丢弃会让意图分布不归一)")
    C = n_channels(max_exits)
    r = np.zeros((C, n), dtype=np.float32)
    r[0] = _f32(cells["density"]) / _DENSITY_NORM
    r[1] = _f32(cells["speed"]) / _SPEED_NORM
    r[2] = _f32(cells["vx"]) / _SPEED_NORM
    r[3] = _f32(cells["vz"]) / _SPEED_NORM
    r[4] = _f32(cells["walkable"])
    r[5] = 1.0                                   # canvas
    if ne > 0:
        intent = _f32(cells["intent"]).reshape(n, ne)
        r[CELL_BASE_CHANNELS:CELL_BASE_CHANNELS + ne] = intent.T
    valid = np.zeros(max_exits, dtype=np.float32)
    valid[:ne] = 1.0
    return {"raster": r.reshape(C, nz, nx), "exit_valid": valid}


def collate_rasters(rasters: list[np.ndarray]) -> np.ndarray:
    """零填充到批内最大画布 -> [B, C, NZ, NX]。**只 padding,不 resize**。

    canvas 通道使填充区自我标注(值 0),CNN 因此能区分"空地"与"画布外"。
    """
    C = rasters[0].shape[0]
    NZ = max(r.shape[1] for r in rasters)
    NX = max(r.shape[2] for r in rasters)
    out = np.zeros((len(rasters), C, NZ, NX), dtype=np.float32)
    for b, r in enumerate(rasters):
        out[b, :, :r.shape[1], :r.shape[2]] = r
    return out


def cell_node_feat_dim(max_exits: int = MAX_EXITS, geo: bool = False) -> int:
    # [is_cell,is_exit,is_sign, x,z] + 6 类型专属 + (F2 max_exits 测地距离) +
    # max_exits 意图 + 1 服从率条件列(T2,cells_to_graph 尾部追加)。
    # 意图**必须留在条件列之前** —— static_only_nodes 靠定长元组清零动态列,
    # 尾部追加的 compliance 列设计上不清零(ctx 图要保留全局条件)。
    # 2026-09-16 修正:公式漏加 T2 的 +1 列,新采集(带 compliance 键)节点
    # 宽 28 与模型 27 错位,Linear 直接炸(训练冒烟当场暴露)。
    return CELL_NODE_TYPES + 2 + 6 + (max_exits if geo else 0) + max_exits + 1


#: F2 测地距离列的起始下标(仅 geo=True 时存在)。
GEO_COL0 = CELL_NODE_TYPES + 2 + 6

#: 节点归一化位置列 (x, z),所有节点类型共用(单元=格心、出口/牌=自身坐标)。
POS_COLS = (CELL_NODE_TYPES, CELL_NODE_TYPES + 1)

#: 出口节点的宽度列(存的是 width/4;ctx 图不清零它,所以反事实里也能用)。
EXIT_WIDTH_COL = CELL_NODE_TYPES + 2
#: 与 Godot 侧 SimParams.SPECIFIC_FLOW 同源:人/(米·秒)。
SPECIFIC_FLOW = 1.3

#: 原始 cells_exits NPZ 行 [x,z,width,queue,evac,throughput] 的列。
#: 与下方图节点特征下标不同，不能直接混用。
EXIT_QUEUE_NPZ_COL = 3
EXIT_EVAC_NPZ_COL = 4
EXIT_THR_NPZ_COL = 5

#: 出口节点的排队列与吞吐列下标(与 _DYNAMIC_COLS_EXIT 同源)。F12 锚定头的目标。
#: 真值里「排队人数 vs 疏散人数」秩相关 −0.788,是最强的单一预测量 —— 远优于
#: 塑形奖励(0.424)与密度总量(0.360),所以决策相关的读数取这两列。
EXIT_QUEUE_COL = CELL_NODE_TYPES + 2 + 1
EXIT_EVAC_COL = CELL_NODE_TYPES + 2 + 2   # 方案9:累计疏散占比通道(0..1)
EXIT_THR_COL = CELL_NODE_TYPES + 2 + 3

#: 单元节点的密度列下标(= 类型 3 列 + x,z 2 列之后的第一个类型专属列)。
#: F11 锚定重建的目标就取这一列。写成常量而不是字面量 5:
#: 节点布局改一次就会静默错位成「重建速度场」,而损失照样会降。
DENS_COL = CELL_NODE_TYPES + 2

#: F15 运动场锚定的目标列(2026-08-22):speed, vx, vz。与 DENS_COL 同源同理由。
KIN_COLS = (DENS_COL + 1, DENS_COL + 2, DENS_COL + 3)


def cells_to_graph(cells: dict, max_exits: int = MAX_EXITS,
                   drop_empty_unwalkable: bool = True,
                   geo: bool = False) -> dict:
    """-> 类型化稀疏图(节点矩阵 + edge_index/type/weight)。

    节点序:cells(过滤后) -> exits -> signs。`sign_targets` 变成 REL_SIGN_EXIT
    边 —— 动作不进节点特征、也不进定长动作向量,换场景无需改形状(R3)。

    drop_empty_unwalkable: 丢掉 walkable==0 的单元。它们既不承载行人也不传导
    人流,保留只会把图撑大、并让 SUM-pool 被空节点稀释。掩码信息仍完整保存在
    栅格视图的 walkable/canvas 通道里。

    geo(F2): 每个节点加 max_exits 列**出口测地距离**(归一化)。"从这里到出口要绕
    多远"是全局最短路量,2 层消息传递 = 10 m 感受野,在 160 m 场地上算不出来 ——
    实测线性探针从 c 只能读出 0.085 的场地规模 R²。与其指望 GNN 现学最短路,不如
    一次 Dijkstra 预计算好当输入。
    """
    nz, nx = _grid_shape(cells)
    n = nz * nx
    g = cells["grid"]
    ox, oz, cell = float(g["ox"]), float(g["oz"]), float(g["cell"])
    ax = max(float(g["size_x"]), 1.0) / 2.0
    az = max(float(g["size_z"]), 1.0) / 2.0
    exit_ids = list(cells["exit_ids"])
    ne = len(exit_ids)
    if ne > max_exits:
        raise ValueError(f"exits {ne} > max_exits {max_exits}")

    dens = _f32(cells["density"]) / _DENSITY_NORM
    spd = _f32(cells["speed"]) / _SPEED_NORM
    vx = _f32(cells["vx"]) / _SPEED_NORM
    vz = _f32(cells["vz"]) / _SPEED_NORM
    walk = _f32(cells["walkable"])
    intent = (_f32(cells["intent"]).reshape(n, ne) if ne > 0
              else np.zeros((n, 0), dtype=np.float32))

    keep = walk > 0.0 if drop_empty_unwalkable else np.ones(n, bool)
    if not keep.any():                     # 退化布局:全不可通行,保底留全部
        keep = np.ones(n, bool)
    cid = -np.ones(n, dtype=np.int64)      # 单元线性下标 -> 节点下标
    cid[keep] = np.arange(int(keep.sum()))
    n_cell_nodes = int(keep.sum())

    # 分配宽度 = 公式 - 1:compliance 列在函数尾部按需追加(T2)
    F = cell_node_feat_dim(max_exits, geo) - 1
    nodes = np.zeros((n_cell_nodes + ne + len(cells["signs"]), F), dtype=np.float32)
    iz_all, ix_all = np.divmod(np.arange(n), nx)
    cxs = (ox + (ix_all + 0.5) * cell) / ax
    czs = (oz + (iz_all + 0.5) * cell) / az
    k = keep
    nodes[:n_cell_nodes, 0] = 1.0                      # is_cell
    nodes[:n_cell_nodes, 3] = cxs[k]
    nodes[:n_cell_nodes, 4] = czs[k]
    nodes[:n_cell_nodes, 5] = dens[k]
    nodes[:n_cell_nodes, 6] = spd[k]
    nodes[:n_cell_nodes, 7] = vx[k]
    nodes[:n_cell_nodes, 8] = vz[k]
    nodes[:n_cell_nodes, 9] = walk[k]
    nodes[:n_cell_nodes, -max_exits:][:, :ne] = intent[k]
    if geo:
        from station_rl.geodesic import geodesic_node_feat
        gfeat = geodesic_node_feat(cells, max_exits)      # [nz*nx, max_exits]
        nodes[:n_cell_nodes, GEO_COL0:GEO_COL0 + max_exits] = gfeat[k]

    e0 = n_cell_nodes
    for j, row in enumerate(cells["exits"]):
        # [x, z, width, queue_frac, evac_frac, throughput]
        nodes[e0 + j, 1] = 1.0                         # is_exit
        nodes[e0 + j, 3] = float(row[0]) / ax
        nodes[e0 + j, 4] = float(row[1]) / az
        nodes[e0 + j, 5:10] = [float(row[2]) / 4.0, float(row[3]),
                               float(row[4]), float(row[5]), 0.0]
    s0 = e0 + ne
    for j, row in enumerate(cells["signs"]):
        # [x, z, sin_yaw, cos_yaw, local_density]
        nodes[s0 + j, 2] = 1.0                         # is_sign
        nodes[s0 + j, 3] = float(row[0]) / ax
        nodes[s0 + j, 4] = float(row[1]) / az
        nodes[s0 + j, 5:10] = [float(row[2]), float(row[3]),
                               float(row[4]) / _DENSITY_NORM, 0.0, 0.0]

    src, dst, typ, wgt = [], [], [], []

    def _add(s, d, t, w):
        src.append(s); dst.append(d); typ.append(t); wgt.append(w)

    # 4 邻域。边权 = Godot 侧算好的邻接连通度(直线距离 / navmesh 绕行距离),
    # **不是**两侧可通行面积的较小值 —— 薄墙占的面积可忽略(实测 walkable 恒
    # ~0.995)却把人流彻底掐断,面积测不到切口,绕行比能。这才是拓扑。
    conn = (_f32(cells["connect"]).reshape(n, 2) if "connect" in cells
            else None)
    for i in range(n):
        if cid[i] < 0:
            continue
        iz, ix = divmod(i, nx)
        for dir_, (jz, jx) in enumerate(((iz, ix + 1), (iz + 1, ix))):
            if jx >= nx or jz >= nz:
                continue
            j = jz * nx + jx
            if cid[j] < 0:
                continue
            if conn is not None:
                w = float(conn[i, dir_])
            else:  # 合成夹具 / 旧数据回退:退化为面积度量
                w = float(min(walk[i], walk[j]))
            if w <= _CONNECT_EPS:
                continue
            _add(int(cid[i]), int(cid[j]), REL_CELL_CELL, w)
            _add(int(cid[j]), int(cid[i]), REL_CELL_CELL, w)

    def _nearest_cell(x: float, z: float) -> int:
        ix = min(max(int((x - ox) / cell), 0), nx - 1)
        iz = min(max(int((z - oz) / cell), 0), nz - 1)
        if cid[iz * nx + ix] >= 0:
            return int(cid[iz * nx + ix])
        # 落在被丢弃的单元里(出口常贴墙):退到最近的保留单元
        d = (cxs[k] * ax - x) ** 2 + (czs[k] * az - z) ** 2
        return int(np.argmin(d))

    # 每个节点的网格坐标(F3 多尺度粗化用)。**不进节点特征** —— 只当结构元数据,
    # 所以加了它不改 node_feat_dim、旧 ckpt 依旧能载。
    g_iz = np.zeros(nodes.shape[0], dtype=np.int64)
    g_ix = np.zeros(nodes.shape[0], dtype=np.int64)
    g_iz[:n_cell_nodes] = iz_all[k]
    g_ix[:n_cell_nodes] = ix_all[k]
    keep_iz, keep_ix = iz_all[k], ix_all[k]

    gslice = slice(GEO_COL0, GEO_COL0 + max_exits) if geo else None
    for j, row in enumerate(cells["exits"]):
        c = _nearest_cell(float(row[0]), float(row[1]))
        _add(e0 + j, c, REL_EXIT_CELL, 1.0)
        _add(c, e0 + j, REL_CELL_EXIT, 1.0)
        g_iz[e0 + j], g_ix[e0 + j] = keep_iz[c], keep_ix[c]
        if geo:                     # 出口/牌节点沿用其所在格的距离场
            nodes[e0 + j, gslice] = nodes[c, gslice]
    for j, row in enumerate(cells["signs"]):
        c = _nearest_cell(float(row[0]), float(row[1]))
        _add(s0 + j, c, REL_SIGN_CELL, 1.0)
        _add(c, s0 + j, REL_CELL_SIGN, 1.0)
        g_iz[s0 + j], g_ix[s0 + j] = keep_iz[c], keep_ix[c]
        if geo:
            nodes[s0 + j, gslice] = nodes[c, gslice]
    # ← 动作:每块牌当前指向的出口。-1 = 未指向,不连边(缺边本身就是"无引导")。
    for j, tgt in enumerate(cells["sign_targets"]):
        t = int(tgt)
        if 0 <= t < ne:
            _add(s0 + j, e0 + t, REL_SIGN_EXIT, 1.0)
            _add(e0 + t, s0 + j, REL_EXIT_SIGN, 1.0)

    # 服从率条件轴(2026-08-23, T2):episode 级常量,**广播**到全部节点、
    # 追加为最后一列。广播而非只给牌节点:它是全局行为参数,不是某节点的属性;
    # 追加在尾部则 _DYNAMIC_COLS_*(定长元组)不会清零它 —— ctx 图里它必须
    # 存活,否则条件进不了 c。老数据没有该键,零行为变化。
    # 2026-09-16 契约收紧:无条件追加该列(缺键 = 1.0 全员服从,与基线一致),
    # 节点宽度恒 = cell_node_feat_dim(),新旧夹具/数据不再分叉。
    comp = float(cells.get("compliance", 1.0))
    nodes = np.concatenate(
        [nodes, np.full((nodes.shape[0], 1), comp, np.float32)], axis=1)
    return {
        "nodes": nodes,
        "edge_index": np.asarray([src, dst], dtype=np.int64),
        "edge_type": np.asarray(typ, dtype=np.int64),
        "edge_weight": np.asarray(wgt, dtype=np.float32),
        "n_cell_nodes": n_cell_nodes,
        "grid_iz": g_iz, "grid_ix": g_ix,   # F3 多尺度粗化:每个节点所属的网格列
        "nz": nz, "nx": nx,                  # 原始网格形状(用于粗化)
        "exit_slice": (e0, e0 + ne),
        "sign_slice": (s0, s0 + len(cells["signs"])),
        "exit_ids": exit_ids,
        "sign_ids": list(cells["sign_ids"]),
        "sign_targets": [int(t) for t in cells["sign_targets"]],
    }


def parse_cells(cells: dict, max_exits: int = MAX_EXITS) -> dict:
    """一次调用出两种视图 + 标量。两个视图共用同一份 Godot 数据,不重复采集。"""
    out = cells_to_raster(cells, max_exits)
    out["graph"] = cells_to_graph(cells, max_exits)
    out["scalars"] = np.asarray([float(cells["evacuated_ratio"]),
                                 float(cells["time_norm"])], dtype=np.float32)
    out["grid"] = dict(cells["grid"])
    return out


# =============================================================================
# npz 存储:动态部分逐宏步存,静态部分按 layout 存一份
#
# 栅格张量既是 CNN 分支(F9)的输入,也是图视图的**唯一**逐单元数据来源 ——
# 一份数组喂两种视图,不重复存。静态的 connect / grid 参数跟 layout 一一对应,
# 用 layout_idx 索引,不必每步复制。
#
# 出口数 / 牌数按 MAX_EXITS / MAX_SIGNS 零填充 + 掩码,因此不同布局能进同一个
# npz;画布按批内最大零填充(canvas 通道自我标注)。**任何一步都不缩放**。
# =============================================================================

EXIT_ROW_DIM = 6   # [x, z, width, queue_frac, evac_frac, throughput]
SIGN_ROW_DIM = 5   # [x, z, sin_yaw, cos_yaw, local_density]


def cells_static(cells: dict) -> dict:
    """随布局固定、与时间无关的部分。"""
    nz, nx = _grid_shape(cells)
    g = cells["grid"]
    conn = (_f32(cells["connect"]).reshape(nz, nx, 2) if "connect" in cells
            else np.ones((nz, nx, 2), np.float32))
    return {"grid": np.asarray([g["nx"], g["nz"], g["cell"], g["ox"], g["oz"],
                                g["size_x"], g["size_z"]], np.float32),
            "connect": conn}


def cells_dynamic(cells: dict, max_exits: int = MAX_EXITS,
                  max_signs: int = MAX_SIGNS) -> dict:
    """逐宏步的部分:栅格 + 出口行 + 牌行 + 两个掩码。"""
    ne = len(cells["exit_ids"])
    nsg = len(cells["signs"])
    if nsg > max_signs:
        raise ValueError(f"signs {nsg} > max_signs {max_signs}")
    ex = np.zeros((max_exits, EXIT_ROW_DIM), np.float32)
    if ne:
        ex[:ne] = np.asarray(cells["exits"], np.float32)
    sg = np.zeros((max_signs, SIGN_ROW_DIM), np.float32)
    if nsg:
        sg[:nsg] = np.asarray(cells["signs"], np.float32)
    r = cells_to_raster(cells, max_exits)
    return {"raster": r["raster"], "exit_mask": r["exit_valid"],
            "exits": ex, "signs": sg,
            "sign_mask": np.asarray([1.0] * nsg + [0.0] * (max_signs - nsg),
                                    np.float32)}


def pack_episode_cells(cell_list: list[dict], T: int,
                       max_exits: int = MAX_EXITS,
                       max_signs: int = MAX_SIGNS) -> dict:
    """(T+1) 个宏步观测 -> 定长数组。栅格用 float16 存(归一化后值域 ~[0,2],
    f16 三位有效数字够用,体积减半)。"""
    n = min(len(cell_list), T + 1)
    first = cells_dynamic(cell_list[0], max_exits, max_signs)
    C, nz, nx = first["raster"].shape
    out = {"raster": np.zeros((T + 1, C, nz, nx), np.float16),
           "exits": np.zeros((T + 1, max_exits, EXIT_ROW_DIM), np.float32),
           "signs": np.zeros((T + 1, max_signs, SIGN_ROW_DIM), np.float32),
           "exit_mask": first["exit_mask"], "sign_mask": first["sign_mask"]}
    for t in range(n):
        d = first if t == 0 else cells_dynamic(cell_list[t], max_exits, max_signs)
        out["raster"][t] = d["raster"].astype(np.float16)
        out["exits"][t] = d["exits"]
        out["signs"][t] = d["signs"]
    return out


def unpack_cells(raster, exits, signs, exit_mask, sign_mask, grid, connect,
                 sign_targets, exit_ids=None, sign_ids=None) -> dict:
    """从 npz 的定长数组还原成 observe_cells() 形状的 dict,供 cells_to_graph /
    cells_to_raster 直接消费 —— 训练期不必再走一遍 Godot。

    掩码在这里就地裁掉填充行:图视图必须只看真实出口/牌,否则零填充的假节点会
    进 SUM-pool、并让 masked softmax 的分母算错。
    """
    ne = int(round(float(np.sum(exit_mask))))
    nsg = int(round(float(np.sum(sign_mask))))
    nx, nz, cell, ox, oz, sx, sz = [float(v) for v in grid]
    nx, nz = int(nx), int(nz)
    n = nx * nz
    r = np.asarray(raster, np.float32)
    # 多布局同批时,栅格与 connect 按**全体最大**网格零填充(_pad_stack),而这个
    # 布局的真实网格只有 nz×nx。按填充后的形状往下走要么直接崩(实测 reshape
    # (5,377) vs 585),要么更糟:静默把别的布局的单元数读进密度通道。真实尺寸
    # 只认 grid,不认数组形状。
    if r.ndim == 3:                           # (C, nz, nx)
        r = r[:, :nz, :nx].reshape(r.shape[0], -1)
    elif r.shape[-1] > n:                     # (C, n)
        r = r[..., :n]
    conn = np.asarray(connect, np.float32)
    if conn.ndim == 3:                        # (nz, nx, 2),两轴都可能被填充
        conn = conn[:nz, :nx]
    intent = r[CELL_BASE_CHANNELS:CELL_BASE_CHANNELS + ne].reshape(ne, n).T
    return {
        "grid": {"nx": nx, "nz": nz, "cell": cell, "ox": ox, "oz": oz,
                 "size_x": sx, "size_z": sz},
        "exit_ids": list(exit_ids) if exit_ids is not None
        else [f"exit_{i}" for i in range(ne)],
        "sign_ids": list(sign_ids) if sign_ids is not None
        else [f"sign_{i}" for i in range(nsg)],
        # 反归一化回物理量:cells_to_raster 会再归一化一次,往返恒等。
        "density": (r[0] * _DENSITY_NORM).reshape(-1),
        "speed": (r[1] * _SPEED_NORM).reshape(-1),
        "vx": (r[2] * _SPEED_NORM).reshape(-1),
        "vz": (r[3] * _SPEED_NORM).reshape(-1),
        "walkable": r[4].reshape(-1),
        "intent": intent.reshape(-1),
        "connect": conn.reshape(-1),
        "exits": np.asarray(exits, np.float32)[:ne].tolist(),
        "signs": np.asarray(signs, np.float32)[:nsg].tolist(),
        "sign_targets": [int(t) for t in np.asarray(sign_targets)[:nsg]],
        "evacuated_ratio": 0.0, "time_norm": 0.0,
    }


# 静态特征列:位置 + 类型 one-hot + 出口宽度 / 牌朝向。**不含**任何随时间变的量
# (密度/流速/意图/队长/疏散比)。上下文 c 只能看这些 —— 状态由 z 携带,若 c 也
# 能看状态,动作对 z' 的因果贡献就会被状态旁路稀释。
_DYNAMIC_COLS_CELL = (5, 6, 7, 8)          # density, speed, vx, vz
_DYNAMIC_COLS_EXIT = (6, 7, 8)             # queue_frac, evac_frac, throughput
_DYNAMIC_COLS_SIGN = (7,)                  # local_density


def static_only_nodes(graph: dict, max_exits: int = MAX_EXITS) -> np.ndarray:
    """把节点矩阵里随时间变的列清零 -> 纯布局特征。动作仍留在**边**上。"""
    nodes = graph["nodes"].copy()
    nc = graph["n_cell_nodes"]
    e0, e1 = graph["exit_slice"]
    s0, s1 = graph["sign_slice"]
    nodes[:nc, list(_DYNAMIC_COLS_CELL)] = 0.0
    # 意图分布:意图列紧贴在尾部 compliance 列(T2)**之前**,负索引必须跳过
    # 它 —— [-max_exits:] 会右移一格,把意图首列留在 c 里(状态泄漏进上下文,
    # 违反"同动作换状态 c 恒 0"设计约束 4;2026-09-16 训练冒烟暴露)。
    nodes[:nc, -(max_exits + 1):-1] = 0.0            # 意图分布
    nodes[e0:e1, list(_DYNAMIC_COLS_EXIT)] = 0.0
    nodes[s0:s1, list(_DYNAMIC_COLS_SIGN)] = 0.0
    return nodes


def collate_cell_graphs(graphs: list[dict], nodes_key: str = "nodes"):
    """PyG 风格批处理 + 每样本的牌/出口节点下标(全局偏移后)。

    逆动力学是"按节点预测边"(每块牌在本布局的出口上做 masked softmax),所以
    必须知道每个样本的牌节点与出口节点落在批张量的哪些行 —— 只给池化后的 c
    是不够的。
    """
    B = len(graphs)
    N = max(g["nodes"].shape[0] for g in graphs)
    F = graphs[0]["nodes"].shape[1]
    S = max(g["sign_slice"][1] - g["sign_slice"][0] for g in graphs)
    E = max(g["exit_slice"][1] - g["exit_slice"][0] for g in graphs)
    nodes = np.zeros((B, N, F), np.float32)
    mask = np.zeros((B, N), bool)
    cell_mask = np.zeros((B, N), np.float32)
    sign_idx = np.zeros((B, S), np.int64)
    exit_idx = np.zeros((B, E), np.int64)
    sign_mask = np.zeros((B, S), np.float32)
    exit_mask = np.zeros((B, E), np.float32)
    # -1 = padding。粗化时必须能把填充节点排除掉,否则它们会并进 (0,0) 块,
    # 让左上角那一块的表征被一堆零污染(而且污染量随批内最大画布变化)。
    grid_iz = -np.ones((B, N), np.int64)
    grid_ix = -np.ones((B, N), np.int64)
    eis, ets, ews = [], [], []
    for b, g in enumerate(graphs):
        src = g[nodes_key]
        nb = src.shape[0]
        nodes[b, :nb] = src
        mask[b, :nb] = True
        cell_mask[b, :g["n_cell_nodes"]] = 1.0
        if "grid_iz" in g:
            grid_iz[b, :nb] = g["grid_iz"]
            grid_ix[b, :nb] = g["grid_ix"]
        eis.append(g["edge_index"] + b * N)
        ets.append(g["edge_type"])
        ews.append(g["edge_weight"])
        s0, s1 = g["sign_slice"]
        e0, e1 = g["exit_slice"]
        sign_idx[b, :s1 - s0] = np.arange(s0, s1) + b * N
        exit_idx[b, :e1 - e0] = np.arange(e0, e1) + b * N
        sign_mask[b, :s1 - s0] = 1.0
        exit_mask[b, :e1 - e0] = 1.0
    return {"nodes": nodes, "mask": mask, "cell_mask": cell_mask,
            "edge_index": np.concatenate(eis, axis=1),
            "edge_type": np.concatenate(ets),
            "edge_weight": np.concatenate(ews),
            "grid_iz": grid_iz, "grid_ix": grid_ix,
            "sign_idx": sign_idx, "exit_idx": exit_idx,
            "sign_mask": sign_mask, "exit_mask": exit_mask}


def coarse_structure(grid_iz, grid_ix, k: int):
    """F3:把 [B,N] 的网格坐标按 k×k 聚成粗块 -> (block_of_node, n_blocks, cedge).

    返回
    ----
    block_of_node : [B*N] int64,与扁平化的节点表征同序;-1 = 填充节点(不参与)
    n_blocks      : 粗块总数(已含 batch 偏移,块编号在 [0, n_blocks) 内连续)
    cedge         : [2, E] int64,粗块之间的 4 邻域无向边(两个方向都建)

    为什么要粗化:细网格是 5 m 单元 + **4 邻域**,L 层消息传递的感受野是 5L 米。
    160 m 的场地上,2 层 = 10 m,连"这条通道被墙切断了"都传不出去,更算不出
    到出口的最短路。粗块把 k 格并成一格,同样层数的感受野变成 5kL 米。
    块间连通性用"块内节点数>0"来定 —— 全不可通行的块被 drop_empty_unwalkable
    整块删掉,于是**墙体在粗图上表现为缺块**,这正是拓扑要传的信号。
    """
    if k < 1:
        raise ValueError(f"coarse k 必须 >= 1,收到 {k}")
    B, N = grid_iz.shape
    bz = np.where(grid_iz >= 0, grid_iz // k, -1)
    bx = np.where(grid_ix >= 0, grid_ix // k, -1)
    cnx = int(bx.max()) + 1 if bx.max() >= 0 else 1
    cnz = int(bz.max()) + 1 if bz.max() >= 0 else 1
    # 每个样本占一段 [b*cnz*cnx, (b+1)*cnz*cnx),块编号在批内不串台
    per = cnz * cnx
    raw = np.where(bz >= 0, bz * cnx + bx, -1)
    off = (np.arange(B, dtype=np.int64) * per)[:, None]
    block = np.where(raw >= 0, raw + off, -1).reshape(-1)

    present = np.zeros((B, cnz, cnx), bool)
    ok = raw >= 0
    bidx = np.repeat(np.arange(B), N).reshape(B, N)
    present[bidx[ok], bz[ok], bx[ok]] = True
    src, dst = [], []
    for dz, dx in ((0, 1), (1, 0)):
        a = present[:, : cnz - dz, : cnx - dx]
        b_ = present[:, dz:, dx:]
        both = a & b_
        bi, zi, xi = np.nonzero(both)
        u = bi * per + zi * cnx + xi
        v = bi * per + (zi + dz) * cnx + (xi + dx)
        src.append(u); dst.append(v)
        src.append(v); dst.append(u)
    if src:
        cedge = np.stack([np.concatenate(src), np.concatenate(dst)])
    else:
        cedge = np.zeros((2, 0), np.int64)
    return block, B * per, cedge.astype(np.int64)


def set_action_edges(graph: dict, actions) -> dict:
    """把图里的动作边(REL_SIGN_EXIT/REL_EXIT_SIGN)替换成给定的联合动作。

    采数据时存的 `sign_targets` 是**上一步**的动作(observe_cells 在施加动作前
    被调用),训练时要建"状态 t + 动作 t"的图,必须用 actions[t] 覆盖掉它。

    actions=None:只删不加,得到一张**没有动作边**的图。逆动力学的节点表示必须
    走这条路 —— 否则它是从"给定的动作边"上读答案(实测 inv_acc 0.998),既不是
    G2 要测的量,训练时那一项也白给梯度。
    """
    if actions is None:
        keep = ~np.isin(graph["edge_type"], (REL_SIGN_EXIT, REL_EXIT_SIGN))
        out = dict(graph)
        out.update({"edge_index": graph["edge_index"][:, keep],
                    "edge_type": graph["edge_type"][keep],
                    "edge_weight": graph["edge_weight"][keep],
                    "sign_targets": [-1] * len(graph["sign_targets"])})
        return out
    e0, e1 = graph["exit_slice"]
    s0, _ = graph["sign_slice"]
    ne = e1 - e0
    nsg = len(graph["sign_targets"])
    keep = ~np.isin(graph["edge_type"], (REL_SIGN_EXIT, REL_EXIT_SIGN))
    ei = graph["edge_index"][:, keep]
    et = graph["edge_type"][keep]
    ew = graph["edge_weight"][keep]
    acts = np.asarray(actions).reshape(-1)[:nsg]
    src, dst, typ = [], [], []
    for j, a in enumerate(acts):
        t = int(a)
        if 0 <= t < ne:
            src += [s0 + j, e0 + t]
            dst += [e0 + t, s0 + j]
            typ += [REL_SIGN_EXIT, REL_EXIT_SIGN]
    if src:
        ei = np.concatenate([ei, np.asarray([src, dst], np.int64)], axis=1)
        et = np.concatenate([et, np.asarray(typ, np.int64)])
        ew = np.concatenate([ew, np.ones(len(src), np.float32)])
    out = dict(graph)
    out.update({"edge_index": ei, "edge_type": et, "edge_weight": ew,
                "sign_targets": [int(a) for a in acts]})
    return out
