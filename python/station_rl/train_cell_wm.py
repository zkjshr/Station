# python/station_rl/train_cell_wm.py
"""场景通用世界模型的训练循环 + 验收指标。

与 train_wm.py 的差别只在数据通道:这里读 npz 里的 `cells_*` 数组,重建单元图,
动作作为图边进上下文。obs 那一路(204 维)完全不碰。

minibatch 而非 full-batch:P0 实测旧的 `for _ in range(epochs)` 每 epoch 只做
**一次** full-batch 更新,30 个 epoch 一共 30 次更新 —— 剂量严重不足。但 P0
同时证明单靠加剂量救不回来(minibatch 臂发散到 1e17,且与 lr 无关),真正的病根
是潜变量尺度自由。所以这里 minibatch 与 LayerNorm+方差铰链必须同时在。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os

import numpy as np
import torch

from station_rl.cell_state import (EXIT_QUEUE_COL, cells_to_graph,
                                  unpack_cells)
from station_rl.cell_world_model import (cf_rank_loss, wm_step,
    CellWorldModel, _return_to_go, build_actionfree_ctx, build_batch,
    unroll_loss)
from station_rl.checkpoint_soup import average_state_dicts

#: 设计文档 §9.2:主奖励信号是**累积量**(value 头预测 W 步 return-to-go),单步
#: reward 头降为辅助。实测给定瞬时动作,未来 W 步奖励的 R² 从 0.083(W=1) 升到
#: 0.415(W=21) —— 单步那个量本身接近噪声,给它 1.0 的权重是让模型去拟合噪声。
LAMBDAS = {"r": 0.1, "v": 1.0, "d": 0.1, "c": 0.5, "inv": 1.0, "var": 1.0}


def training_lambdas(args):
    """构造训练损失权重；未显式给 reward_weight 时保持旧默认。"""
    lambdas = dict(LAMBDAS)
    for key, name in (("dens", "dens_recon"), ("exit", "exit_head"),
                      ("exit_roll", "exit_roll"), ("cf", "cf_rank"),
                      ("kin", "kin_recon"), ("kin_occ_min_dens", "kin_occ_min_dens"),
                      ("intent", "intent_recon"), ("mass", "mass_anchor"),
                      ("prev_noise", "prev_noise"), ("hotspotw", "hotspot_w"),
                      ("c", "lam_c")):
        lambdas[key] = float(getattr(args, name))
    lambdas["r"] = float(getattr(args, "reward_weight", LAMBDAS["r"]))
    lambdas["v"] = float(getattr(args, "lam_v", LAMBDAS["v"]))
    lambdas["d"] = float(getattr(args, "lam_d", LAMBDAS["d"]))
    lambdas["exit_arrival_peak"] = float(getattr(args, "exit_arrival_peak", 0.0))
    return lambdas

#: 设计文档 §9.1:1 env step = 2 sim-s,宏步 = 3 × 2 s = 6 s,20 宏步/episode,
#: 训练展开 k=10(= 60 sim-s = 半个 episode)。
MACRO_ACTION_REPEAT = 3
DEFAULT_K = 10
NOISE_PROTOCOL_V1 = "aligned_observation_action"


def observation_action_groups(cells, actions, rows, t0, k, contexts=None):
    """按窗口起点的模型可见状态和未来动作构造严格副本键。"""
    groups = []
    for i in rows:
        i = int(i)
        h = hashlib.sha256(b"observation_action_v1")
        if contexts is not None:
            h.update(str(contexts[i]).encode("utf-8"))
        action = np.asarray(actions[i, t0:t0 + k])
        h.update(str(action.shape).encode("ascii"))
        h.update(np.ascontiguousarray(action).tobytes())
        for key in ("cells_raster", "cells_exits", "cells_signs"):
            if key not in cells:
                continue
            state = np.asarray(cells[key][i, t0])
            h.update(key.encode("ascii"))
            h.update(str(state.dtype).encode("ascii"))
            h.update(str(state.shape).encode("ascii"))
            h.update(np.ascontiguousarray(state).tobytes())
        groups.append(h.hexdigest())
    return np.asarray(groups)


def load_cells_data(npz_path: str, k: int = DEFAULT_K, layout_filter=None,
                    reward_scale: float | None = None, eps_per_layout: int = 0,
                    noise_protocol: str = "legacy_coarse",
                    allow_terminal_padding: bool = False) -> dict:
    """-> {"cells": [ep][t] dict, "actions": [N,T,S], "rewards", "dones", ...}.

    图**不在这里建**:cells_to_graph 对 384 单元要几毫秒,而同一个 (ep, t) 在
    训练中会被多次采样。这里只还原 cells dict,建图交给带缓存的 _graph_at。
    严格噪声协议额外保留逐窗口分组所需字段，不改变默认训练数据行为。
    """
    if noise_protocol not in ("legacy_coarse", NOISE_PROTOCOL_V1):
        raise ValueError(f"未知噪声协议: {noise_protocol}")
    d = np.load(npz_path)
    if "cells_raster" not in d.files:
        raise ValueError(f"{npz_path} 没有 cells_* 数组:采集时要传 "
                         f"record_cells=True")
    length, lidx = d["length"], d["layout_idx"]
    sel = [i for i in range(len(length))
           if (layout_filter is None or int(lidx[i]) in layout_filter)
           and (int(length[i]) >= 1 if allow_terminal_padding
                else int(length[i]) >= k + 1)]
    if eps_per_layout:
        # F10:每个布局最多取 M 条。为什么需要它 —— 只调 layout_filter 会让"布局
        # 多样性"和"数据总量"一起变(8 布局=160 条 vs 19 布局=380 条),改善了也
        # 分不清是哪个的功劳。配上这个开关才能造出同总量、只差多样性的对照臂。
        cnt: dict[int, int] = {}
        keep = []
        for i in sel:
            li = int(lidx[i])
            if cnt.get(li, 0) < eps_per_layout:
                cnt[li] = cnt.get(li, 0) + 1
                keep.append(i)
        sel = keep
    if not sel:
        raise ValueError(f"没有满足窗口条件的 episode: k={k}, terminal_padding={allow_terminal_padding}")
    if allow_terminal_padding:
        available = min(int(d["actions"].shape[1]), int(d["rewards"].shape[1]),
                        int(d["dones"].shape[1]), int(d["cells_raster"].shape[1]) - 1)
        if available < k + 1:
            raise ValueError(f"数组可用帧数不足: 需要{k + 1}, 实际{available + 1}")
        T_use = k + 1
    else:
        T_use = int(min(int(length[i]) for i in sel))
    R = np.stack([d["rewards"][i, :T_use] for i in sel])
    # 与旧版同样的 reward 缩放:1000 人时单步 reward ~24、rtg ~800,不缩放会让
    # value 损失压死一致性/reward 损失并把展开推向发散。线性变换,rtg 同步缩放。
    # F6:评测集必须复用**训练集**的 reward_scale。各自按自己的极值归一,H* 就
    # 不可比 —— 留出布局的回报量级本来就不同(实测变体回报 0.30~10.05 对基础
    # 7.16),那样比出来的"外推变差"里混着一个纯尺度因子。
    if reward_scale is None:
        reward_scale = float(max(1.0, np.abs(R).max()))
    reward_scale = float(reward_scale)
    strict = noise_protocol == NOISE_PROTOCOL_V1
    meta = json.load(open(npz_path.replace(".npz", "") + ".meta.json"))
    scale_per_ep = (np.asarray(d["scale_per_ep"], np.float32)[sel]
                    if "scale_per_ep" in d.files else np.full(
                        len(sel), math.log(max(float(meta.get("config", {}).get(
                            "max_pedestrians", 1000)), 1.0) / 1000.0), np.float32))
    return {
        "npz": {kk: d[kk] for kk in d.files if kk.startswith("cells_")},
        "sel": sel, "layout_idx": lidx, "T_use": T_use,
        # T2:服从率条件轴。老数据没有该列 -> None(视图不盖章、图不加列,
        # 与旧行为逐位一致 —— 2026-08-23 实测:默认填 0.6 会给无条件化模型
        # 喂 F+1 列的图,直接形状炸)。条件化训练集必须先 stamp_compliance。
        "compliance": (d["compliance_per_episode"][sel].astype(np.float32)
                       if "compliance_per_episode" in d.files else None),
        "actions": np.stack([d["actions"][i, :T_use] for i in sel]),
        "rewards": torch.as_tensor(R / reward_scale, dtype=torch.float32),
        "dones": torch.as_tensor(
            np.stack([d["dones"][i, :T_use] for i in sel]), dtype=torch.float32),
        "reward_scale": reward_scale,
        "meta": meta,
        # 留着路径:副本组等字段不在 data["npz"](那里只放 cells_*,省内存),
        # 需要时按列从原文件读。
        "npz_path": npz_path,
        "cell": _cell_label(d, npz_path),
        # 合并 NPZ 自带逐 episode log(max_ped/1000) 时必须保留并按 sel 对齐;
        # 旧单档数据没有该列才回退到 meta 的标量配置。
        "scale_per_ep": scale_per_ep,
        "arms": sorted({str(x) for x in d["arm_per_episode"]})
                if "arm_per_episode" in d.files else [],
        "groups": np.array([
            f"{d['arm_per_episode'][i] if 'arm_per_episode' in d.files else ''}"
            f"|{d['layout_file_per_episode'][i] if 'layout_file_per_episode' in d.files else int(lidx[i])}"
            for i in sel]),
        "noise_protocol": noise_protocol,
        "force_t0_zero": bool(allow_terminal_padding),
        "noise_actions": np.asarray(d["actions"]) if strict else None,
        "noise_contexts": np.array([
            f"{d['arm_per_episode'][i] if 'arm_per_episode' in d.files else ''}"
            f"|{meta['layouts'][int(lidx[i])]}"
            for i in range(len(length))]) if strict else None,
    }


def noise_floor(cum, groups):
    """组内方差 ÷ 总方差，逐 h 一个数。

    能否解释为不可约误差取决于 groups 是否条件于模型可见输入及完整动作；
    仅有布局/臂标签时，不构成任何模型的严格误差下界。
    """
    cum = np.asarray(cum, dtype=np.float64)
    groups = np.asarray(groups)
    tot = cum.var(axis=0)
    tot = np.where(tot < 1e-12, 1.0, tot)
    within, wn = np.zeros(cum.shape[1]), 0
    for kk in np.unique(groups):
        m = groups == kk
        if m.sum() < 2:
            continue
        within += cum[m].var(axis=0) * m.sum()
        wn += int(m.sum())
    if wn == 0:
        return np.full(cum.shape[1], np.nan), 0
    return (within / wn) / tot, wn


def data_noise_floor(data, k):
    """历史 coarse 协议：从 episode 起始窗计算组内方差比。

    严格协议不使用此入口；它在每个实际评价窗口重新分组并计算。
    没有 `groups`(合成夹具 / 旧数据)时返回全 nan —— 调用方回落到固定 α,而不是
    悄悄按 0 处理把门开到最大。
    """
    if "groups" not in data:
        return np.full(k, np.nan), 0
    cum = np.cumsum(data["rewards"].cpu().numpy()[:, :k], axis=1)
    return noise_floor(cum, data["groups"])


def _cell_label(d, npz_path):
    """格名取自落盘的 `cell_per_episode`(F6),没有则回落到 meta。**不按文件名猜**。"""
    if "cell_per_episode" in d.files and len(d["cell_per_episode"]):
        vals = {str(x) for x in d["cell_per_episode"]}
        if len(vals) > 1:
            raise ValueError(f"{npz_path} 混了多个格:{vals}")
        return vals.pop()
    try:
        return str(json.load(open(npz_path.replace(".npz", "")
                                  + ".meta.json")).get("cell", ""))
    except OSError:
        return ""


class _CellsView:
    """按 (row, t) 还原 cells dict,带缓存。

    graph_cache=True 时额外缓存 `cells_to_graph` 的输出,由 `graph()` 返回。
    实测(profile,batch_rows=8):单步构图 166 ms 里 cells_to_graph 占 149 ms
    (90%),而它是 (row, t) 的纯函数;且 build_batch 与 build_actionfree_ctx
    今天各自建一次同样的图。两者见到"已建好的图"(无 `grid` 键)会直接复用,
    所以缓存一次两边都省。

    可缓存性依据:set_action_edges 用 `dict(graph)` 浅拷贝后 update,
    static_only_nodes 用 `nodes.copy()`,都不原地改传入的图 —— 缓存不会被污染。
    默认关闭:__call__ 的行为与旧版逐位相同,现有探针无需改动。
    """

    CACHE_CAP = 512  # 缓存条目上限(LRU);每条 ~100 KB 级,峰值 ~50 MB

    def __init__(self, data: dict, graph_cache: bool = False, geo: bool = False):
        self.d = data
        self._cache: dict = {}
        self._gcache: dict | None = {} if graph_cache else None
        self._geo = bool(geo)

    def graph(self, row: int, t: int, geo: bool = False) -> dict:
        """(row, t) -> 已建好的图。未开缓存时退回返回 cells dict(调用方等价)。"""
        if self._gcache is None:
            return self(row, t)
        if bool(geo) != self._geo:
            raise ValueError("graph cache 的 geo=%r 与请求的 geo=%r 不一致 —— "
                             "节点特征维度会对不上" % (self._geo, geo))
        key = (row, t)
        g = self._gcache.get(key)
        if g is None:
            g = cells_to_graph(self(row, t), geo=self._geo)
            self._gcache[key] = g
            # 图建好后原 cells 不再需要,腾出内存(全量数据下这一项不小)
            self._cache.pop(key, None)
        return g

    def __call__(self, row: int, t: int) -> dict:
        key = (row, t)
        if key not in self._cache:
            # 2026-09-16 内存上限:缓存在长训里无界增长(每步 ~80 个新 (row,t)
            # x 每项含 768 格栅格重建,实测 11 分钟 1.1 -> 10.8 GB,jetsam
            # vm-compressor-space-shortage 把整台机器拖死)。加 LRU 上限:
            # 超限丢最早项,重访时重建(几十毫秒),训练语义不变。
            if len(self._cache) >= self.CACHE_CAP:
                self._cache.pop(next(iter(self._cache)))
            n = self.d["npz"]
            i = self.d["sel"][row]
            li = int(self.d["layout_idx"][i])
            self._cache[key] = unpack_cells(
                n["cells_raster"][i, t], n["cells_exits"][i, t],
                n["cells_signs"][i, t], n["cells_static_exit_mask"][li],
                n["cells_static_sign_mask"][li], n["cells_static_grid"][li],
                n["cells_static_connect"][li],
                self.d["actions"][row, min(t, self.d["T_use"] - 1)])
            # T2:该 episode 的服从率盖进 cells —— cells_to_graph 会广播成
            # 最后一列节点特征,条件进 c 的通路从这里开始。
            if self.d.get("compliance") is not None:
                self._cache[key]["compliance"] = float(
                    self.d["compliance"][row])
        return self._cache[key]


def exit_target_var(data: dict, k: int, n_rows: int = 64, seed: int = 0,
                    util: bool = False, evac: bool = False,
                    arrivals: bool = False, clip_p: float | None = None):
    """整份数据上逐列估 [排队, 吞吐] 的方差,用于 F12 的归一化。

    必须用数据集级方差而不是单批方差:出口每样本只有 4~5 个值、吞吐量级 ~0.005,
    单批方差可接近 0,相对误差会炸(实测 l_exit 7.1 > 1.0)。

    util(G11 实验 B):方差在**利用率**目标上估(值 ÷ 该出口窗口容量),
    与 unroll_loss 里 exit_util 的残差变换同口径。
    """
    from station_rl.cell_state import (EXIT_EVAC_COL, EXIT_QUEUE_COL,
                                        EXIT_THR_COL, SPECIFIC_FLOW)
    rng = np.random.default_rng(seed)
    view = _CellsView(data)
    N, T = len(data["sel"]), data["T_use"]
    cfg = data.get("meta", {}).get("config", {})
    window_s = float(int(cfg.get("action_repeat", MACRO_ACTION_REPEAT)) * 2.0)
    max_ped = float(cfg.get("max_pedestrians", 1000))
    rows = rng.choice(N, size=min(n_rows, N), replace=False)
    acc = {EXIT_QUEUE_COL: [], EXIT_THR_COL: []}
    if evac:
        acc[EXIT_EVAC_COL] = []
    if arrivals:
        acc["arrivals"] = []
    for r in rows:
        for t in range(0, T, max(1, T // 6)):
            c = view(int(r), int(t))
            ex = np.asarray(c["exits"], np.float64)
            ne = len(c["exit_ids"])
            if ne == 0:
                continue
            if arrivals and t + 1 < T:
                ex2 = np.asarray(view(int(r), int(t) + 1)["exits"], np.float64)
                ne2 = min(ne, len(ex2))
            # cells 的 exits 行 = [x, z, width, queue_frac, evac_frac, throughput]
            cap = ex[:ne, 2] * SPECIFIC_FLOW * window_s / max(max_ped, 1.0)
            q, thr = ex[:ne, 3], ex[:ne, 5]
            if util:
                q, thr = q / np.maximum(cap, 1e-8), thr / np.maximum(cap, 1e-8)
            acc[EXIT_QUEUE_COL].extend(q.tolist())
            acc[EXIT_THR_COL].extend(thr.tolist())
            if evac:
                acc[EXIT_EVAC_COL].extend(ex[:ne, 4].tolist())
            if arrivals and t + 1 < T:
                # 到达反解(与训练目标同口径): arr = q_{t+1}-q_t+thr_{t+1}
                arr_v = (ex2[:ne2, 3] - ex[:ne2, 3] + ex2[:ne2, 5])
                acc["arrivals"].extend(arr_v.tolist())
    out = []
    _order = [EXIT_QUEUE_COL, EXIT_THR_COL]
    if evac:
        _order.append(EXIT_EVAC_COL)
    if arrivals:
        _order = [EXIT_QUEUE_COL, "arrivals", EXIT_THR_COL]
    for col in _order:
        v = np.asarray(acc[col], np.float64)
        # B8(2026-09-06, flag 默认关=逐位不变):分位截断方差。修复集(走廊
        # 保护+出流 2.6x)下吞吐出现单窗 347 人的极端尾(P95 仅 48),max 归一
        # 的方差被尾值撑大 ~10x,正常窗(8-16 人)相对残差趋零,出口头塌缩
        # (v3 实测 H*_exit ρ全 -0.08 vs v2 0.87)。P99 截断把归一化锚回
        # 主体分布,极端窗残差照常参与损失、只是不再撑大分母。
        if clip_p is not None and v.size > 100:
            v = np.minimum(v, float(np.percentile(v, clip_p)))
        out.append(float(v.var()) if v.size > 1 else 1.0)
    return out


def exit_target_var_by_scale(data: dict, k: int, util: bool = False,
                             evac: bool = False, arrivals: bool = False,
                             clip_p: float | None = None, global_cap=None):
    scales = np.asarray(data.get("scale_per_ep"), np.float32)
    if scales.size == 0 or len(scales) != len(data["sel"]):
        raise ValueError("逐规模出口方差需要逐 episode scale")
    original_sel = np.asarray(data["sel"])
    out = {}
    for scale in sorted(float(value) for value in np.unique(scales)):
        indices = np.flatnonzero(scales == np.float32(scale))
        view = dict(data)
        view["sel"] = original_sel[indices]
        view["scale_per_ep"] = scales[indices]
        values = exit_target_var(
            view, k, n_rows=len(indices), util=util, evac=evac,
            arrivals=arrivals, clip_p=clip_p)
        if global_cap is not None:
            cap = np.asarray(global_cap, dtype=np.float64)
            if cap.shape != (len(values),):
                raise ValueError("global_cap 列数与出口头不一致")
            if not np.isfinite(cap).all() or (cap < 0).any():
                raise ValueError("global_cap 必须有限且非负")
            values = np.minimum(cap, values).tolist()
        out[scale] = values
    return out


def kin_target_var(data: dict, k: int, n_rows: int = 64, seed: int = 0,
                   min_dens: float = 0.0):
    """整份数据上逐通道估 [speed, vx, vz] 的方差(F15 归一化用)。

    与 exit_target_var 同一纪律(教训 4):单批方差在自由流/疏散尾声会塌 0。
    返回的是**归一化后目标**(图节点列 = 原值 / _SPEED_NORM)的方差,与损失里
    的目标同尺度。
    min_dens(B3)>0 时只统计占用单元(与损失掩码同口径):归一化的语义是
    「1.0 = 在**被监督的**单元上与猜均值同差」,空格不监督就不该进方差。
    """
    from station_rl.cell_state import _SPEED_NORM, _DENSITY_NORM
    rng = np.random.default_rng(seed)
    view = _CellsView(data)
    N, T = len(data["sel"]), data["T_use"]
    rows = rng.choice(N, size=min(n_rows, N), replace=False)
    acc = [[], [], []]
    thr = min_dens / _DENSITY_NORM if min_dens > 0 else -1.0
    for r in rows:
        for t in range(0, T, max(1, T // 6)):
            c = view(int(r), int(t))
            dens = np.asarray(c["density"], np.float64)
            m = dens >= thr if thr > 0 else np.ones(len(dens), bool)
            acc[0].extend((np.asarray(c["speed"], np.float64)[m] / _SPEED_NORM).tolist())
            acc[1].extend((np.asarray(c["vx"], np.float64)[m] / _SPEED_NORM).tolist())
            acc[2].extend((np.asarray(c["vz"], np.float64)[m] / _SPEED_NORM).tolist())
    out = []
    for ch in range(3):
        v = np.asarray(acc[ch], np.float64)
        out.append(float(v.var()) if v.size > 1 else 1.0)
    return out


def build_cf_groups(data: dict):
    """-> [[row, ...], ...] 同初始状态的行分组(同 布局/e/副本、不同臂)。

    键取自 `replica_group_per_episode`("s来源|布局|臂序|e")与 `replica_idx`,
    **去掉臂序** —— 环境种子公式不含策略项,所以同 (来源, 布局, e, 副本) 的不同臂
    共享同一批人与热点圆心(实测初始栅格逐位相同)。
    """
    from collections import defaultdict
    # `data["npz"]` 只保留 cells 相关字段(省内存),副本组字段不在里面 ——
    # 从原始文件按需读这两列(它们很小)。
    raw = np.load(data["npz_path"], allow_pickle=True)
    if "replica_group_per_episode" not in raw.files:
        raise SystemExit("数据没有 replica_group_per_episode,无法构造反事实对")
    rg, ri = raw["replica_group_per_episode"], raw["replica_idx_per_episode"]
    groups = defaultdict(list)
    for row, i in enumerate(data["sel"]):
        p = str(rg[i]).split("|")
        if len(p) < 3:
            continue
        # **从末尾解析**:格式是 [来源前缀...] | 布局 | 臂序 | e。
        # 重复合并会叠加前缀("s0|s0|li|pi|e"),按固定下标取会把「布局」当成「e」,
        # 于是把不同布局/不同 e 的 episode 归进同一个反事实组(2026-08-21 实测:
        # 组数从应有的 432 掉到 176)。去掉臂序,其余全部作为键。
        li, pi, e = p[-3], p[-2], p[-1]
        src = "|".join(p[:-3])
        groups[(src, li, e, int(ri[i]))].append(row)
    # B4(2026-09-05):t0 出生快照竞态守卫(见 _filter_cf_groups_by_t0)。
    R = (data.get("npz") or {}).get("cells_raster")
    if R is not None:
        groups, dropped = _filter_cf_groups_by_t0(groups, R, data["sel"])
        if dropped:
            print("B4 cf 组 t0 竞态守卫: 剔除 %d 行(出生快照不一致)" % dropped)
    return [v for v in groups.values() if len(v) >= 2]


def _filter_cf_groups_by_t0(groups: dict, R, sel) -> tuple[dict, int]:
    """按组校验 t0 密度栅格逐位一致,剔除不一致成员(B4,2026-09-05)。

    采集端 reset 后立即抓栅格,与密度网格刷新存在竞态;机器高负载时个别行
    的 t0 会抓到出生动画中途(实测 v2cal 10/1116 行,峰值单元人数被压成团)。
    这样的行进反事实对会让 make_cf_batch 的硬断言直接炸掉训练。干净数据
    零剔除 = 行为不变(v1 全量通过);硬断言保留作最后一道防线。
    """
    dropped = 0
    out = {}
    for key, rows in groups.items():
        ref = R[sel[rows[0]], 0, 0]
        keep = [rows[0]]
        for r in rows[1:]:
            if np.array_equal(ref, R[sel[r], 0, 0]):
                keep.append(r)
        dropped += len(rows) - len(keep)
        if len(keep) >= 2:
            out[key] = keep
    return out, dropped


def episode_exit_throughput(data: dict):
    """-> [N_sel, T] 每个宏步的全场吞吐(各出口之和),用于反事实排序的真值。"""
    E = data["npz"]["cells_exits"]
    sel = np.asarray(data["sel"], np.int64)
    return np.asarray(E[sel][:, :, :, 5].sum(-1), np.float64)


def make_cf_batch(view: _CellsView, data: dict, cf_groups, thr, rng, t0: int,
                  k: int, n_pairs: int = 4, geo: bool = False,
                  graph_cache: bool = False, target: str = "thr"):
    """造一批反事实对 -> (batch_a, batch_b, 真值累计量差)。t0 必须为 0。

    两个 batch 的第 0 步状态**必须**是同一个(同组不同臂),这里做硬断言:
    一旦分组键写错,排序损失就会在不同初始状态之间比较,而损失照样会降。

    target(G10 E-target,默认 "thr" 与旧行为逐位一致):
      "thr"    -> 真值差用累计吞吐(thr 数组);
      "reward" -> 真值差用累计塑形 reward(data["rewards"],已按 reward_scale 缩放);
      "value"  -> 与 reward 同真值(value 头预测的也是累计 reward,cf 损失在
                  模型读数侧取 value 头 v 而非 reward 头 r)。
    """
    rows_a, rows_b, diffs = [], [], []
    seg = slice(t0, t0 + k)
    thr_seg = slice(t0 + 1, t0 + k + 1)
    for _ in range(n_pairs):
        g = cf_groups[int(rng.integers(0, len(cf_groups)))]
        if len(g) < 2:
            continue
        i, j = rng.choice(len(g), size=2, replace=False)
        ra, rb = g[int(i)], g[int(j)]
        rows_a.append(ra)
        rows_b.append(rb)
        if target in ("reward", "value"):
            rew = data["rewards"].detach().cpu().numpy()
            diffs.append(float(rew[ra, seg].sum() - rew[rb, seg].sum()))
        else:
            diffs.append(float(thr[ra, thr_seg].sum() - thr[rb, thr_seg].sum()))
    if not rows_a:
        return None
    ba = make_batch(view, data, rows_a, t0, k, geo=geo, graph_cache=graph_cache)
    bb = make_batch(view, data, rows_b, t0, k, geo=geo, graph_cache=graph_cache)
    na = np.asarray(ba["steps"][0][0]["nodes"])
    nb = np.asarray(bb["steps"][0][0]["nodes"])
    if not np.allclose(na, nb, atol=1e-5):
        raise RuntimeError("反事实对的初始状态不同 —— 分组键错了,排序损失会比较"
                           "不同的初始条件,而损失照样会降")
    return ba, bb, np.asarray(diffs, np.float64)


def make_batch(view: _CellsView, data: dict, rows, t0: int, k: int,
               geo: bool = False, graph_cache: bool = False):
    steps, inv_ctx = [], []
    get = (lambda r, t: view.graph(r, t, geo=geo)) if graph_cache else view
    for t in range(k + 1):
        cl = [get(r, t0 + t) for r in rows]
        # 动作边用 actions[t0+t];最后一步没有动作,复用前一步(它只进 ctx,而
        # ctx 在第 k 步之后不参与损失)。
        ti = min(t0 + t, data["T_use"] - 1)
        al = [data["actions"][r, ti] for r in rows]
        steps.append(build_batch(cl, al, geo=geo))
        inv_ctx.append(build_actionfree_ctx(cl, geo=geo))
    out = {"steps": steps, "inv_ctx": inv_ctx,
           "actions": data["actions"][np.asarray(rows)][:, t0:t0 + k],
           "rewards": data["rewards"][rows, t0:t0 + k],
           "dones": data["dones"][rows, t0:t0 + k]}
    if "scale_per_ep" in data:
        out["scale"] = torch.as_tensor(
            np.asarray(data["scale_per_ep"])[np.asarray(rows)], dtype=torch.float32)
    return out


def _make_ckpt_saver(wm, a):
    """周期存档闭包:与主训练结束时的保存同构(缺 metrics.json,评估后补)。"""
    previous, previous_it = None, None

    def _save(model, it):
        nonlocal previous, previous_it
        os.makedirs(a.out, exist_ok=True)
        payload = {"state_dict": model.state_dict(),
                   "z_dim": a.z_dim, "c_dim": a.z_dim,
                   "dens_hidden": int(a.dens_hidden),
                   "pool_keep_scale": bool(a.pool_keep_scale),
                   "geo_feat": bool(a.geo_node_feat),
                   "rgcn_layers": int(a.rgcn_layers),
                   "coarse_k": int(a.coarse_k),
                   "dens_recon": bool(a.dens_recon > 0.0),
                   "exit_head": bool(a.exit_head > 0.0),
                   "exit_cap": bool(a.exit_cap),
                   "exit_cond": bool(a.exit_cond),
                   "exit_util": bool(a.exit_util),
                   "cf_target": str(a.cf_target),
                   "kin_recon": bool(a.kin_recon > 0.0),
                   "kin_occ_min_dens": float(a.kin_occ_min_dens),
                   "intent_recon": bool(a.intent_recon > 0.0),
                   "compliance_cond": bool(a.compliance_cond),
                   "dens_occ": bool(a.dens_occ),
                   "dens_feedback": bool(a.dens_feedback),
                   "roll_anchor": float(a.roll_anchor),
                   "anchor_sigma": float(a.anchor_noise),
                   "lam_c": float(a.lam_c),
                   "reward_weight": float(getattr(a, "reward_weight", LAMBDAS["r"])),
                   "reward_aux": bool(getattr(a, "reward_aux", 0.0) > 0.0),
                   "exit_evac": bool(getattr(a, "exit_evac", 0.0) > 0.0),
                   "exit_arrivals": bool(getattr(a, "exit_arrivals", 0.0) > 0.0),
                   "scale_cond": bool(getattr(a, "scale_cond", False)),
                   "scale_film": bool(getattr(a, "scale_film", False)),
                   "gru_input_norm": bool(getattr(a, "gru_input_norm", False)),
                   "residual_gru": bool(getattr(a, "residual_gru", False)),
                   "residual_gate_init": float(getattr(a, "residual_gate_init", 0.0)),
                   "residual_scale_gate": bool(getattr(a, "residual_scale_gate", False)),
                   "cohort_dynamics": bool(getattr(a, "cohort_dynamics", False)),
                   "exit_service_rates": getattr(wm, "exit_service_rate", torch.tensor([])).detach().cpu().tolist(),
                   "exit_arrival_peak": float(getattr(a, "exit_arrival_peak", 0.0)),
                   "exit_arrival_row_oversample": float(getattr(a, "exit_arrival_row_oversample", 1.0)),
                   "exit_scale_norm": bool(getattr(a, "exit_scale_norm", False)),
                   "exit_var_by_scale": getattr(a, "exit_var_by_scale", {}),
                   "exit_scale_cap_global": bool(getattr(a, "exit_scale_cap_global", False))}
        soup_enabled = bool(getattr(a, "soup_last_two", False))
        if soup_enabled:
            payload["soup_last_two"] = True
        torch.save(payload, os.path.join(a.out, "cell_wm.pt"))
        if soup_enabled:
            current = {key: value.detach().cpu().clone()
                       for key, value in model.state_dict().items()}
            if previous is not None:
                soup = dict(payload)
                soup["state_dict"] = average_state_dicts(previous, current)
                soup["weight_average"] = {
                    "method": "last_two", "previous_it": previous_it,
                    "current_it": it, "weights": [0.5, 0.5]}
                torch.save(soup, os.path.join(a.out, "cell_wm_soup.pt"))
            previous, previous_it = current, it
        print("  [it=%d] 周期存档 cell_wm.pt" % it, flush=True)
    return _save if a.out else None


def scheduled_k(k, k_schedule, it, steps):
    if not k_schedule:
        return int(k)
    segment = len(k_schedule) * int(it) // max(1, int(steps))
    return int(k_schedule[min(segment, len(k_schedule) - 1)])


def validate_horizons(T_use, k, k_schedule):
    max_k = max(k_schedule or [int(k)])
    if max_k >= int(T_use):
        raise ValueError(
            f"课程窗口 k={max_k} 超过 T_use={T_use}：需要 length>=k+1；"
            f"请用 --k {max_k} 过滤长 episode，或缩短课程")


def arrival_row_probabilities(data, exit_service_rates, oversample=1.0):
    oversample = float(oversample)
    if not np.isfinite(oversample) or oversample < 1.0:
        raise ValueError("exit_arrival_row_oversample 必须为 >=1 的有限数")
    if oversample == 1.0 or not exit_service_rates:
        return None
    rates = np.asarray(exit_service_rates, dtype=np.float64)
    cells = data["npz"]["cells_exits"]
    if cells.shape[-1] < 6 or cells.shape[-2] < len(rates):
        raise ValueError("exit_service_rates 与 cells_exits 出口维度不匹配")
    cap = rates * 6.0
    weights = np.ones(len(data["sel"]), dtype=np.float64)
    for row, episode in enumerate(data["sel"]):
        n = min(int(data["T_use"]), cells.shape[1] - 1)
        q = cells[episode, :n + 1, :len(rates), 3]
        thr = cells[episode, :n + 1, :len(rates), 5]
        arrivals = q[1:] - q[:-1] + thr[1:]
        if bool(np.any(arrivals > cap[None, :])):
            weights[row] = oversample
    return weights / weights.sum()


def sample_t0(data, rng, k):
    if data.get("force_t0_zero", False):
        return 0
    return int(rng.integers(0, max(1, data["T_use"] - int(k))))


def train_cell_wm(wm, data, steps=200, k=DEFAULT_K, batch_rows=8, lr=1e-3, seed=0,
                  cf_pairs=4,
                  log_every=20, lambdas=None, tb_dir: str = "",
                  graph_cache: bool = False,
                  roll_anchor=0.0, anchor_sigma=0.0, cf_target: str = "thr",
                  periodic_ckpt=None, z_refresh: float = 0.0,
                  k_schedule: list | None = None, exit_var_by_scale=None,
                  row_probabilities=None):
    lambdas = lambdas or LAMBDAS
    cf_groups, thr_ep = [], None
    if float(lambdas.get("cf", 0.0)) > 0.0:
        cf_groups = build_cf_groups(data)
        thr_ep = episode_exit_throughput(data)
        print("反事实对:%d 组可配对(每步随机取 %d 对)" % (len(cf_groups), cf_pairs),
              flush=True)
    tb = None
    if tb_dir:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(log_dir=tb_dir)
    rng = np.random.default_rng(seed)
    view = _CellsView(data, graph_cache=graph_cache,
                      geo=getattr(wm, "geo_feat", False))
    opt = torch.optim.Adam(wm.parameters(), lr=lr)
    N = len(data["sel"])
    hist = []
    # 轮 d:k 课程表(如 "5,10,20")按步数三等分逐段升档;空 = 恒定 k。
    k_sched = list(k_schedule or [])

    def _k_at(it_: int) -> int:
        return scheduled_k(k, k_sched, it_, steps)

    for it in range(steps):
        k_t = _k_at(it)
        rows = rng.choice(N, size=min(batch_rows, N), replace=False,
                          p=row_probabilities)
        t0 = sample_t0(data, rng, k_t)
        batch = make_batch(view, data, rows, t0, k_t, geo=getattr(wm, "geo_feat", False),
                           graph_cache=graph_cache)
        # 退火:前 50% 训练线性升到目标值,之后保持 —— 一起步就全滚动/全噪声
        # 会让动力学还没学会走就被迫跑(与 F13-b 的教训同源)。
        ramp = min(1.0, it / max(1, int(0.5 * steps)))
        sched = ({"p": float(roll_anchor) * ramp,
                  "sigma": float(anchor_sigma) * ramp}
                 if (roll_anchor > 0.0 or anchor_sigma > 0.0) else None)
        refresh_z = (wm.encode_state(batch["steps"][0][0])
                     if z_refresh > 0.0 else None)
        # S1:上一窗真密度(归一化)作为残差基线传给 decode_density
        nodes_prev = torch.as_tensor(batch["steps"][0][0]["nodes"])
        prev_dens = nodes_prev[:, :, 5]  # DENS_COL=5
        out = unroll_loss(wm, batch, k_t, lambdas, sched=sched,
                          z_refresh=z_refresh, refresh_z=refresh_z,
                          prev_dens=prev_dens,
                          prev_noise=float(lambdas.get("prev_noise", 0.0)),
                          exit_var_by_scale=exit_var_by_scale)
        lam_cf = float(lambdas.get("cf", 0.0))
        if lam_cf > 0.0 and cf_groups:
            # **必须 t0=0**:同组不同臂只在 episode 起点共享状态,第一个宏步之后
            # 就分岔了(断言曾在 t0>0 上正确报错)。所以这一项学的是「从起点看,
            # 哪套动作序列更好」—— 正是 B1 度量的量。episode 中途的重规划反事实
            # 需要**分岔采集**(同一状态处分叉出不同动作),现有数据没有。
            cfb = make_cf_batch(view, data, cf_groups, thr_ep, rng, 0, k,
                                n_pairs=cf_pairs,
                                geo=getattr(wm, "geo_feat", False),
                                graph_cache=graph_cache,
                                target=str(cf_target))
            if cfb is not None:
                l_cf = cf_rank_loss(wm, cfb[0], cfb[1], k, cfb[2],
                                    target=str(cf_target))
                out["loss"] = out["loss"] + lam_cf * l_cf
                out["l_cf"] = l_cf
        opt.zero_grad()
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 10.0)
        opt.step()
        if log_every and (it % log_every == 0 or it == steps - 1):
            rec = {kk: float(v.detach()) if torch.is_tensor(v) else float(v)
                   for kk, v in out.items()}
            rec["it"] = it
            hist.append(rec)
        if periodic_ckpt and (it + 1) % 1000 == 0:
            try:
                periodic_ckpt(wm, it + 1)
            except Exception as exc:
                print("periodic_ckpt 失败:", exc, flush=True)
            print("it%4d loss %.4f  c %.4f  r %.4f  v %.4f  inv %.4f  var %.4f%s"
                  % (it, rec["loss"], rec["l_c"], rec["l_r"], rec["l_v"],
                     rec["l_inv"], rec["l_var"],
                     ("  dens %.4f" % rec["l_dens"] if rec.get("l_dens") else "")
                     + ("  exit %.4f" % rec["l_exit"] if rec.get("l_exit") else "")
                     + ("  exitR %.4f" % rec["l_exit_roll"]
                        if rec.get("l_exit_roll") else "")
                     + ("  kin %.4f" % rec["l_kin"] if rec.get("l_kin") else "")
                     + ("  intent %.4f" % rec["l_intent"]
                        if rec.get("l_intent") else "")
                     + ("  cf %.4f" % rec["l_cf"] if rec.get("l_cf") else "")),
                  flush=True)
            if tb is not None:
                for kk, vv in rec.items():
                    if kk != "it":
                        tb.add_scalar(f"train/{kk}", vv, it)
                tb.flush()
    if tb is not None:
        tb.close()
    return hist


@torch.no_grad()
def stage0_metrics(wm, data, k=DEFAULT_K, n_rows=16, seed=0, n_windows=4,
                   graph_cache: bool = False):
    """三个门:潜变量方差(抗坍缩)、动作敏感性(F1 的核心验收)、reward MSE。

    action_sensitivity 的定义换成了适配图边动作的版本:同一个状态,把**整条
    联合动作**随机换掉,量 z' 的相对变化。旧版量的是 one-hot 动作维度的扰动,
    在联合动作被截断的前提下那个量本来就没意义。

    在多个随机 t0 上取样,不只 t0=0:开局所有 episode 长得几乎一样,只看 t0=0
    会把 Var(r) 压到接近 0,H* 的相对阈值 α·Var(r) 随之失真(实测 0.0024,比
    reward_mse 小一个数量级,门永远过不了)。
    """
    rng = np.random.default_rng(seed)
    geo = getattr(wm, "geo_feat", False)
    view = _CellsView(data, graph_cache=graph_cache, geo=geo)
    N = len(data["sel"])
    acc = {kk: [] for kk in ("latent_var_min", "action_sensitivity",
                             "reward_mse", "reward_delta", "inv_acc")}
    all_r, all_pred = [], []
    for _ in range(n_windows):
        rows = rng.choice(N, size=min(n_rows, N), replace=False)
        t0 = sample_t0(data, rng, k)
        batch = make_batch(view, data, rows, t0, k, geo=geo,
                           graph_cache=graph_cache)
        sb, cb = batch["steps"][0]
        z = wm.encode_state(sb)
        c, h_nodes = wm.encode_ctx(cb)
        z1, r, _, _ = wm_step(wm, z, c, h_nodes, cb)

        acts = batch["actions"][:, 0]                     # [B, S]
        ne = max(int(cb["exit_mask"][0].sum()), 1)
        alt = (acts + 1 + rng.integers(0, max(ne - 1, 1), size=acts.shape)) % ne
        cl = [(view.graph(r_, t0, geo=geo) if graph_cache else view(r_, t0))
              for r_ in rows]
        _, cb2 = build_batch(cl, [alt[i] for i in range(len(rows))], geo=geo)
        c2, h2 = wm.encode_ctx(cb2)
        z2, r2, _, _ = wm_step(wm, z, c2, h2, cb2)

        denom = z1.norm(dim=-1).clamp(min=1e-8)
        acc["action_sensitivity"].append(float(((z1 - z2).norm(dim=-1) / denom).mean()))
        acc["reward_delta"].append(float((r - r2).abs().mean()))
        zs = torch.stack([wm.encode_state(sb_) for sb_, _ in batch["steps"]])
        acc["latent_var_min"].append(
            float(zs.reshape(-1, wm.z_dim).var(dim=0).min()))
        # G2:逆动力学**逐牌**准确率。它此前只在损失里、从不被测量 —— 而杀死判据
        # ("< 40% 则宏观态势不足以辨识单牌动作")要的就是这个数,且必须能在留出格
        # 上分别报,否则"外推"无从判断。用编码器真值对 (z_t, z_{t+1}),不用展开值。
        sb1, _ = batch["steps"][1]
        inv_b = batch["inv_ctx"][0]
        h_free = wm.ctx_enc.nodes(inv_b)[0]
        logits = wm.inverse_logits(z, wm.encode_state(sb1), h_free, inv_b)
        pred = logits.argmax(-1)
        sm = torch.as_tensor(cb["sign_mask"]) > 0.0
        # 牌维对齐(2026-08-21 F14 牌数可变后暴露):`pred`/`sm` 的牌维 = **批内最大
        # 牌数**(collate 按批内最大填充),而 `acts` 是按 MAX_SIGNS=12 的定长数组。
        # 牌数恒为 8 时两者恰好相等,牌数可变就会 11 vs 12 形状不匹配直接抛错。
        # 以掩码宽度为准截断:超出批内最大牌数的列必然是填充位,不该参与准确率。
        tgt = torch.as_tensor(acts)[:, :pred.shape[1]]
        sm = sm[:, :pred.shape[1]]
        acc["inv_acc"].append(float(((pred == tgt) & sm).sum()
                                    / sm.sum().clamp(min=1)))
        all_r.append(batch["rewards"][:, 0])
        all_pred.append(r)
    rr = torch.cat(all_r)
    pp = torch.cat(all_pred)
    out = {kk: float(np.mean(v)) for kk, v in acc.items() if v}
    out["reward_mse"] = float(((pp - rr) ** 2).mean())
    out["reward_var"] = float(rr.var())
    return out


@torch.no_grad()
def _spearman(p, t):
    """Spearman 秩相关(纯 numpy;连续值,不管 ties)。"""
    p, t = np.asarray(p, np.float64), np.asarray(t, np.float64)
    rp = np.empty(len(p)); rp[np.argsort(p, kind="stable")] = np.arange(len(p))
    rt = np.empty(len(t)); rt[np.argsort(t, kind="stable")] = np.arange(len(t))
    sp, st = rp - rp.mean(), rt - rt.mean()
    return float((sp * st).sum()
                 / max(float(np.sqrt((sp ** 2).sum() * (st ** 2).sum())), 1e-12))


def _spearman_within(p, t, groups, min_n=8):
    """组内 Spearman 的宏平均(what-if 排序的同布局口径)。"""
    groups = np.asarray(groups)
    vals = [_spearman(np.asarray(p)[groups == g], np.asarray(t)[groups == g])
            for g in np.unique(groups) if (groups == g).sum() >= min_n]
    return float(np.mean(vals)) if vals else float("nan")


@torch.no_grad()
def cumulative_metrics(wm, data, k=DEFAULT_K, n_rows=0, seed=0, n_windows=4,
                       alpha=None, graph_cache: bool = False, noise_protocol=None):
    """H\\* 按**累积回报**定义(设计文档 §9.2/§9.3,替代旧的单步 reward_mse)。

    从 z_{t0} 开始闭环展开 k 步,把每步预测奖励累加,与真实累积回报比。
    `h_star` = 满足 `cum_mse(h) < alpha·Var(R_h)` 的**连续**最大 h —— 一旦某个
    h 掉出去就停,因为想象 horizon 是个契约上界,不能"中间坏掉后面又好了"。

    单步指标之所以不能当门:实测给定瞬时动作,未来 W 步奖励的 R² 从 0.083(W=1)
    升到 0.415(W=21),W=1 处测的基本是噪声。这里同时报 `per_h`,第三章要把这条
    随 h 变化的曲线画出来当论据,而不是只报一个数。

    alpha=None(默认): 逐 h 取 `max(0.25, 2 × 组内方差比)`。legacy_coarse
    仅保留供历史复核；aligned_observation_action 要求每个评价窗口都有
    可见状态及未来动作相同的重复副本，噪声与误差使用相同窗口和样本。

    n_rows=0(默认): 每个窗口用**全部** episode。原来的 16 条抽样让指标自己带上
    了抽样噪声(实测把 seed 抖动带宽从 0.53 放大到 2.68,盖住了一切效应量),
    详见 wm_diag_levels.cumulative_pairs 的同一处修正。
    """
    protocol = noise_protocol or data.get("noise_protocol", "legacy_coarse")
    strict = protocol == NOISE_PROTOCOL_V1
    if protocol not in ("legacy_coarse", NOISE_PROTOCOL_V1):
        raise ValueError(f"未知噪声协议: {protocol}")
    if strict:
        if n_rows:
            raise ValueError("严格副本评价要求 n_rows=0")
        if data.get("noise_actions") is None or data.get("noise_contexts") is None:
            raise ValueError("严格副本评价缺少原始动作和布局上下文")
        nf = ngroups = None
    else:
        nf, ngroups = data_noise_floor(data, k)
    if alpha is None and not strict:
        a_h = np.where(np.isfinite(nf), np.maximum(0.25, 2.0 * nf), 0.25)
    elif alpha is None:
        a_h = None
    else:
        a_h = np.full(k, float(alpha)) if np.isscalar(alpha) else np.asarray(alpha)
    # B2(2026-09-02):exit 通道并入 H* 报告契约。奖励头在短程是弱传感器
    # (hstar_decomp 探针:truth 链 R²@h1 只有 0.33-0.57),而决策(模型内搜索)
    # 真正读的是出口头的累积吞吐。这里按 cf_rank 的消费口径(步后读 z)
    # 测滚动链的逐 h 累积吞吐:MSE 前缀门 + h=k 秩相关两条腿。
    exit_on = (bool(getattr(wm, "exit_head", False))
               and "cells_exits" in data.get("npz", {}))
    thr_total = a_e = nf_e = None
    if exit_on:
        thr_total = episode_exit_throughput(data)          # [N_sel, T]
        if not strict:
            if "groups" in data:
                nf_e, _ = noise_floor(np.cumsum(thr_total[:, :k], axis=1),
                                      data["groups"])
            else:
                nf_e = np.full(k, np.nan)
            if alpha is None:
                a_e = np.where(np.isfinite(nf_e), np.maximum(0.25, 2.0 * nf_e), 0.25)
            else:
                a_e = np.full(k, float(alpha)) if np.isscalar(alpha) else np.asarray(alpha)
        lay_row = np.asarray([int(data["layout_idx"][int(i)])
                              for i in data["sel"]])
    rng = np.random.default_rng(seed)
    geo = getattr(wm, "geo_feat", False)
    view = _CellsView(data, graph_cache=graph_cache, geo=geo)
    N = len(data["sel"])
    pred_cum = [[] for _ in range(k)]   # per-h 预测累积
    true_cum = [[] for _ in range(k)]
    v_pred, v_true = [], []
    pred_cum_e = [[] for _ in range(k)] if exit_on else None
    true_cum_e = [[] for _ in range(k)] if exit_on else None
    lay_seen = [] if exit_on else None
    noise_windows = []
    for _ in range(n_windows):
        rows = (np.arange(N) if not n_rows
                else rng.choice(N, size=min(n_rows, N), replace=False))
        t0 = sample_t0(data, rng, k)
        if strict:
            ep_rows = np.asarray(data["sel"])[rows]
            groups = observation_action_groups(
                data["npz"], data["noise_actions"], ep_rows, t0, k,
                data["noise_contexts"])
            _, inverse, counts = np.unique(
                groups, return_inverse=True, return_counts=True)
            keep = counts[inverse] >= 2
            if not keep.any():
                raise ValueError(f"t0={t0} 没有同可见状态和完整未来动作的重复副本")
            rows, groups = rows[keep], groups[keep]
            noise_windows.append({"t0": t0, "groups": groups,
                                  "rows": len(rows),
                                  "replicate_groups": len(np.unique(groups))})
        if exit_on:
            lay_seen.append(lay_row[rows])
        batch = make_batch(view, data, rows, t0, k, geo=geo,
                           graph_cache=graph_cache)
        rtg = _return_to_go(batch["rewards"], batch["dones"])
        z = wm.encode_state(batch["steps"][0][0])
        cum_p = torch.zeros(len(rows))
        cum_t = torch.zeros(len(rows))
        cum_pe = torch.zeros(len(rows)) if exit_on else None
        cum_te = torch.zeros(len(rows)) if exit_on else None
        batch_scale = batch.get("scale")
        cohort_initial_eval = None
        cohort_remaining_eval = None
        cohort_active_eval = None
        if getattr(wm, "cohort_dynamics", False):
            if batch_scale is None:
                cohort_initial_eval = wm.max_ped.expand(len(rows)).detach().clone()
            else:
                cohort_initial_eval = 1000.0 * torch.exp(
                    torch.as_tensor(batch_scale, dtype=wm.max_ped.dtype,
                                    device=wm.max_ped.device).reshape(-1))
            cohort_remaining_eval = cohort_initial_eval.clone()
            cohort_active_eval = torch.ones_like(cohort_initial_eval)
        for h in range(k):
            c, hctx = wm.encode_ctx(batch["steps"][h][1])
            cohort_state_eval = None
            if getattr(wm, "cohort_dynamics", False):
                fraction = (cohort_remaining_eval / cohort_initial_eval).clamp(0.0, 1.0)
                cohort_state_eval = torch.stack([fraction, 1.0 - fraction], dim=-1)
            z, r, v, _ = wm_step(wm, z, c, hctx, batch["steps"][h][1], batch_scale,
                                 cohort_state_eval)
            if h == 0:                      # value 头:直接预测整窗累积量
                v_pred.append(v)
                v_true.append(rtg[:, 0])
            cum_p = cum_p + r
            cum_t = cum_t + batch["rewards"][:, h]
            pred_cum[h].append(cum_p.clone())
            true_cum[h].append(cum_t.clone())
            if exit_on:
                em = torch.as_tensor(batch["steps"][h][1]["exit_mask"])
                pred_e = wm.decode_exits(z, hctx, batch["steps"][h][1])
                if getattr(wm, "exit_arrivals", False):
                    # 方案11:吞吐由解析服务层读出(q^svc 递归,起点=窗口真值队列)
                    if h == 0:
                        n0 = torch.as_tensor(batch["steps"][0][0]["nodes"])
                        ei0 = torch.as_tensor(batch["steps"][0][1]["exit_idx"])
                        q0 = (n0.reshape(-1, n0.shape[-1])
                              .index_select(0, ei0.reshape(-1))
                              .reshape(*ei0.shape, -1)[..., EXIT_QUEUE_COL])
                        q_svc_eval = q0.detach().clone()
                    thr_e, q_svc_eval = wm.service_step(
                        q_svc_eval, pred_e[..., 1], batch["steps"][h][1],
                        remaining=cohort_remaining_eval)
                    if getattr(wm, "cohort_dynamics", False):
                        cohort_remaining_eval = (cohort_remaining_eval
                                                 - thr_e.sum(dim=-1)).clamp(min=0.0)
                        cohort_active_eval = cohort_active_eval * (
                            1.0 - batch["dones"][:, h])
                        cohort_remaining_eval = (cohort_remaining_eval
                                                 * cohort_active_eval)
                    cum_pe = cum_pe + (thr_e * em).sum(-1)
                else:
                    cum_pe = cum_pe + (pred_e[..., 1] * em).sum(-1)
                cum_te = cum_te + torch.as_tensor(
                    thr_total[rows, t0 + h + 1], dtype=torch.float32)
                pred_cum_e[h].append(cum_pe.clone())
                true_cum_e[h].append(cum_te.clone())
    if strict:
        groups = np.concatenate([window["groups"] for window in noise_windows])
        nf, ngroups = noise_floor(np.column_stack([
            torch.cat(true_cum[h]).detach().cpu().numpy() for h in range(k)]), groups)
        if alpha is None:
            a_h = np.maximum(0.25, 2.0 * nf)
        if exit_on:
            nf_e, _ = noise_floor(np.column_stack([
                torch.cat(true_cum_e[h]).detach().cpu().numpy() for h in range(k)]), groups)
            a_e = np.maximum(0.25, 2.0 * nf_e)
    per_h, h_star = [], 0
    for h in range(k):
        p, t = torch.cat(pred_cum[h]), torch.cat(true_cum[h])
        mse, var = float(((p - t) ** 2).mean()), float(t.var())
        ok = mse < float(a_h[h]) * max(var, 1e-12)
        per_h.append({"h": h + 1, "cum_mse": mse, "cum_var": var, "ok": ok,
                      "alpha": float(a_h[h]),
                      "noise_floor": float(nf[h]) if np.isfinite(nf[h]) else None})
        if ok and h_star == h:              # 只认从 h=1 起连续通过的前缀
            h_star = h + 1
    vp, vt = torch.cat(v_pred), torch.cat(v_true)
    out = {"h_star": h_star, "alpha": [float(x) for x in a_h], "per_h": per_h,
           "noise_groups": int(ngroups),
           "value_mse": float(((vp - vt) ** 2).mean()),
           "value_var": float(vt.var())}
    if strict:
        out.update({"noise_protocol": protocol,
                    "noise_window_starts": [w["t0"] for w in noise_windows],
                    "noise_window_rows": [w["rows"] for w in noise_windows],
                    "noise_replicate_groups_per_window": [
                        w["replicate_groups"] for w in noise_windows]})
    if exit_on:
        per_h_e, h_star_e = [], 0
        lay_all = np.concatenate(lay_seen)
        for h in range(k):
            p, t = torch.cat(pred_cum_e[h]), torch.cat(true_cum_e[h])
            mse, var = float(((p - t) ** 2).mean()), float(t.var())
            ok = mse < float(a_e[h]) * max(var, 1e-12)
            per_h_e.append({
                "h": h + 1, "cum_mse": mse, "cum_var": var,
                "cum_bias": float((p - t).mean()), "ok": ok,
                "alpha": float(a_e[h]),
                "noise_floor": (float(nf_e[h]) if np.isfinite(nf_e[h])
                                else None),
                "cum_r2": 1.0 - mse / max(var, 1e-12),
                "rho_all": _spearman(p.detach().cpu().numpy(), t.cpu().numpy()),
                "rho_layout": _spearman_within(p.detach().cpu().numpy(), t.cpu().numpy(),
                                               lay_all)})
            if ok and h_star_e == h:
                h_star_e = h + 1
        out["exit"] = {"h_star": h_star_e, "per_h": per_h_e,
                       "alpha": [float(x) for x in a_e]}
    return out


def _cell_report(cum, post):
    rep = {"h_star": int(cum["h_star"]), "per_h": cum["per_h"],
           "value_mse": cum["value_mse"], "value_var": cum["value_var"],
           "action_sensitivity": post["action_sensitivity"],
           "inv_acc": post.get("inv_acc")}
    if "exit" in cum:
        rep["h_star_exit"] = int(cum["exit"]["h_star"])
        rep["exit_rho_final"] = cum["exit"]["per_h"][-1]["rho_all"]
        rep["exit_per_h"] = cum["exit"]["per_h"]
    return rep


def _build_model(a):
    """main 的模型构造入口。抽成函数是为了让测试能拦住“CLI 标志写了、
    构造没传”这类静默丢失(2026-10-28 reward_aux 就这么丢过一次)。"""
    raw_rates = getattr(a, "exit_service_rates", "")
    rates = ([float(x) for x in raw_rates.split(",") if x.strip()]
             if isinstance(raw_rates, str) else list(raw_rates))
    return CellWorldModel(z_dim=a.z_dim, c_dim=a.z_dim,
                        dens_hidden=a.dens_hidden,
                        dens_occ=a.dens_occ,
                        dens_feedback=a.dens_feedback,
                        pool_keep_scale=a.pool_keep_scale,
                        geo_feat=a.geo_node_feat,
                        rgcn_layers=a.rgcn_layers, coarse_k=a.coarse_k,
                        dens_recon=a.dens_recon > 0.0,
                        exit_head=a.exit_head > 0.0,
                        exit_cap=bool(a.exit_cap),
                        exit_cond=bool(a.exit_cond),
                        exit_util=bool(a.exit_util),
                        kin_recon=a.kin_recon > 0.0,
                        intent_recon=a.intent_recon > 0.0,
                        compliance_cond=bool(a.compliance_cond),
                        reward_aux=bool(a.reward_aux > 0.0),
                        exit_evac=bool(a.exit_evac > 0.0),
                        exit_arrivals=bool(a.exit_arrivals > 0.0),
                        scale_cond=bool(a.scale_cond),
                        scale_film=bool(getattr(a, "scale_film", False)),
                        gru_input_norm=bool(getattr(a, "gru_input_norm", False)),
                        residual_gru=bool(getattr(a, "residual_gru", False)),
                        residual_gate_init=float(getattr(a, "residual_gate_init", 0.0)),
                        residual_scale_gate=bool(getattr(a, "residual_scale_gate", False)),
                        cohort_dynamics=bool(getattr(a, "cohort_dynamics", False)),
                        exit_service_rates=rates)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--batch-rows", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--z-dim", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--pool-keep-scale", action="store_true",
                    help="F1:池化改 [SUM/√N, MEAN, log N] -> Linear,保住尺度")
    ap.add_argument("--geo-node-feat", action="store_true",
                    help="F2:节点特征加出口测地距离场。**未定论,默认保持关闭**。"
                         "形状信息确实进了 c(偏 R² 0.29→0.40);最终指标当时量到 "
                         "L_geom 1.94 vs 基线 1.07,但那把尺子后来发现带抽样噪声"
                         "(seed 抖动带宽 2.68,全量重测只有 0.53),1.94 与 1.07 的"
                         "差落在判不清的区间。要复用它必须先按修好的尺子重测,"
                         "并且不要在它之上叠新修复")
    ap.add_argument("--tb", default="", metavar="DIR",
                    help="TensorBoard 日志目录,空 = 不写。默认 <out>/tb")
    ap.add_argument("--rgcn-layers", type=int, default=2,
                    help="F3:R-GCN 层数。细网格 5 m + 4 邻域 -> 感受野 = 5×层数 米")
    ap.add_argument("--exit-head", type=float, default=0.0, metavar="LAMBDA",
                    help="F12:逐出口[排队,吞吐]锚定头的权重。>0 才建头并计入损失;"
                         "0(默认)行为与旧版逐位相同。模型内搜索用它替代塑形奖励头"
                         "(奖励对疏散人数只有 0.424 的秩相关)")
    ap.add_argument("--cf-rank", type=float, default=0.0, metavar="LAMBDA",
                    help="F13-c:反事实排序损失权重。用同初始状态、不同动作的对,"
                         "直接优化「预测累计吞吐的臂间排序」——拟合损失不优化排序")
    ap.add_argument("--cf-target", choices=["thr", "reward", "value"], default="thr",
                    help="G10 E-target/E-cfvalue: cf 排序损失监督目标。thr=累计吞吐(旧,"
                         "逐位默认),reward=逐步塑形 reward 之和(roll 分数),value=value 头"
                         "h=0 整窗 return-to-go(what-if 官方排序读数 score_value)")
    ap.add_argument("--cf-pairs", type=int, default=4,
                    help="每步取几对反事实(每对要多跑一遍 k 步想象,直接影响耗时)")
    ap.add_argument("--exit-cap", action="store_true",
                    help="F13-a:吞吐改为「门容量 × softplus」参数化(容量由门宽算出)")
    ap.add_argument("--exit-cond", action="store_true",
                    help="G11 实验 A:出口条件化解码头 —— decode_exits 输入显式并入"
                         "出口静态协变量 [x, z, width/4, 容量归一](取自 ctx 静态图,"
                         "不破坏 c 可离线性)。默认关,关闭时与旧版逐位相同")
    ap.add_argument("--exit-util", action="store_true",
                    help="G11 实验 B:决策头监督目标换成无量纲利用率(残差除以本出口"
                         "窗口容量,exit_var 同口径),读出端乘回容量恢复物理单位。"
                         "与 --exit-cap 互斥。默认关,关闭时与旧版逐位相同")
    ap.add_argument("--exit-roll", type=float, default=0.0, metavar="LAMBDA",
                    help="F13-b:在想象出来的 z 上也训出口头(它被用在哪就在哪训)")
    ap.add_argument("--exit-var-clip", type=float, default=0.0, metavar="P",
                    help="B8(2026-09-06):exit_target_var 方差估计的 P 截断"
                         "(0-100,如 99 = P99)。0(默认)= 不截断,旧行为逐位"
                         "不变。治修复集吞吐长尾(单窗 347 人)把 exit_var 撑大"
                         "~10x 导致出口头塌缩")
    ap.add_argument("--dens-recon", type=float, default=0.0, metavar="LAMBDA",
                    help="F11:锚定重建项的权重。>0 才建重建头并计入损失;"
                         "0(默认)时行为与旧版逐位相同。目标 = 逐格密度场,已按"
                         "目标方差归一,所以 1.0 = 与该项「猜均值」同量级")
    ap.add_argument("--kin-recon", type=float, default=0.0, metavar="LAMBDA",
                    help="F15:运动场锚定头的权重(逐格 speed/vx/vz)。>0 才建头;"
                         "逐通道按数据集级方差归一(kin_var)。WM 复现基本图的"
                         "速度场从此头读")
    ap.add_argument("--kin-occ-min-dens", type=float, default=0.0, metavar="RHO",
                    help="B3(2026-09-05):kin 损失的占用掩码阈值(ped/m²,按真"
                         "密度,需要 --kin-recon)。0(默认)= 不掩码,空格的 0 "
                         "速度目标照常计入(旧行为逐位不变)。>0 时空格不贡献 "
                         "speed/vx/vz 损失 —— 治 FD 低密段预测「人越多越快」"
                         "(诊断:69%% 单元时刻为空格,损失被 0 目标主导)")
    ap.add_argument("--intent-recon", type=float, default=0.0, metavar="LAMBDA",
                    help="F16:意图场锚定头的权重(逐格×逐出口,占用加权交叉熵)。"
                         ">0 才建头;CE 无量纲,不需要方差归一")
    ap.add_argument("--roll-anchor", type=float, default=0.0, metavar="P",
                    help="E1(2026-08-23):dens/kin/intent 锚定以概率 P(退火)在滚动链"
                         "的 z 上计算 —— 直接优化 decode(roll(z))≈场。治「动力学"
                         "离流形」(l_c 小但解码崩的错配)")
    ap.add_argument("--anchor-noise", type=float, default=0.0, metavar="SIGMA",
                    help="E2:锚定头解码输入加 sigma(退火)高斯噪声 —— 去噪式"
                         "鲁棒化,覆盖流形外残差球")
    ap.add_argument("--prev-noise", type=float, default=0.0, metavar="SIGMA",
                    help="轮 15:训练时给 prev-field 反馈通道注入 N(0,SIGMA) 噪声"
                         "(归一化密度口径;治闭环滚动误差累积)")
    ap.add_argument("--dens-occ", action="store_true",
                    help="轮 12-b:占用分解头(BCE 占用 + softplus 条件密度,乘积期望)")
    ap.add_argument("--dens-feedback", action="store_true",
                    help="轮 12-b:dens 解码输入加上一窗密度反馈通道(+1 维)")
    ap.add_argument("--mass-anchor", type=float, default=0.0, metavar="LAMBDA",
                    help="A4(2026-09-17):质量守恒锚权重。dens 损失追加 |Σpred-Σtrue|/Σtrue"
                         "(逐窗 cell 掩码内)—— 相对误差口径对幅度整体压缩不敏感,该项"
                         "直接锚绝对幅度(治 WM 弥散低幅预测)")
    ap.add_argument("--dens-hidden", type=int, default=64,
                    help="轮 a(2026-09-17):dens 头隐藏宽度(64=旧口径,256=加宽)")
    ap.add_argument("--k-schedule", default="",
                    help="轮 d(2026-09-17):k 课程表,逗号分隔(如 5,10,20),"
                         "按训练步数三等分逐段升档;空 = 恒定 k(--k)")
    ap.add_argument("--terminal-padding", action="store_true",
                    help="允许终止后的零填充进入长窗口；仅t0=0且done吸收，默认关闭")
    ap.add_argument("--z-refresh", type=float, default=0.0, metavar="P",
                    help="轮 c(2026-09-17):滚动中每窗以概率 P 把 z 重置为初始窗"
                         "编码(初始 occupancy 重注入);0 = 关")
    ap.add_argument("--hotspot-w", type=float, default=0.0, metavar="W",
                    help="A5(2026-09-17):dens 逐格权重 = 1 + W*(真密度/窗内最大)。"
                         "高密格(人群所在)误差加权,治相对误差被空格稀释")
    ap.add_argument("--lam-c", type=float, default=0.5, metavar="LAMBDA",
                    help="E3:一致性损失(l_c)权重,默认 0.5。加大直接压缩滚动残差")
    ap.add_argument("--reward-weight", type=float, default=LAMBDAS["r"],
                    metavar="LAMBDA",
                    help="单步奖励读出损失权重，默认 0.1；只改变该损失项")
    ap.add_argument("--lam-v", type=float, default=LAMBDAS["v"], metavar="LAMBDA",
                    help="value 头损失权重,默认 1.0;预算中性试点可置 0 腾预算")
    ap.add_argument("--lam-d", type=float, default=LAMBDAS["d"], metavar="LAMBDA",
                    help="done 头损失权重,默认 0.1;预算中性试点可置 0 腾预算")
    ap.add_argument("--scale-cond", action="store_true",
                    help="规模条件化: log(max_ped/1000) 拼接 GRU 输入,模型显式感知密度档")
    ap.add_argument("--scale-film", action="store_true",
                    help="FiLM 规模条件化:替代输入拼接,调制 GRU 隐状态;需同时开 --scale-cond")
    ap.add_argument("--gru-input-norm", action="store_true",
                    help="对进入 GRU 的 [z,c,scale] 做 LayerNorm;默认关闭,保留原行为")
    ap.add_argument("--residual-gru", action="store_true",
                    help="逐维门控残差 GRU;默认关闭,保留原行为")
    ap.add_argument("--residual-gate-init", type=float, default=0.0,
                    help="residual_gru 的逐维门控初始化;默认0,置1等价于raw初始化")
    ap.add_argument("--residual-scale-gate", action="store_true",
                    help="零初始化逐维scale残差门控修正;需residual_gru和scale_cond")
    ap.add_argument("--cohort-dynamics", action="store_true",
                    help="到达—服务层加入有限cohort剩余人数与终止吸收;需exit_arrivals")
    ap.add_argument("--exit-scale-norm", action="store_true",
                    help="仅用训练集逐scale方差归一标准出口teacher/rollout损失;默认关闭")
    ap.add_argument("--exit-scale-cap-global", action="store_true",
                    help="逐规模出口方差与全局方差逐列取min,只增强低规模;需--exit-scale-norm")
    ap.add_argument("--soup-last-two", action="store_true",
                    help="另存相邻两个千步 checkpoint 的固定50/50权重平均,不改变训练")
    ap.add_argument("--exit-arrivals", type=float, default=0.0, metavar="0/1",
                    help="方案11:出口头预测[队列,到达],吞吐改由解析服务层"
                         "min(q+arr,cap)计算;与 --exit-evac 互斥")
    ap.add_argument("--exit-service-rates", default="", metavar="R1,R2,...",
                    help="逐出口实际exit_absorb_rate(人/秒),按出口槽字母序;"
                         "设置后容量=rate×窗口秒,不再用width×SPECIFIC_FLOW近似")
    ap.add_argument("--exit-arrival-peak", type=float, default=0.0, metavar="LAMBDA",
                    help="超过实际服务容量的到达目标加权;默认0保持旧损失逐位不变")
    ap.add_argument("--exit-arrival-row-oversample", type=float, default=1.0, metavar="W",
                    help="含超容量到达的episode采样权重;默认1保持原均匀无放回采样")
    ap.add_argument("--exit-evac", type=float, default=0.0, metavar="0/1",
                    help="方案 9:出口头第三通道直接监督累计疏散占比 evac_frac"
                         "(sigmoid);1 开启,需 --exit-head")
    ap.add_argument("--reward-aux", type=float, default=0.0, metavar="0/1",
                    help="方案 4a:奖励头旁路接收出口头逐出口聚合(Σ/max thr、"
                         "Σ/max queue、n_exits);1 开启,需 --exit-head")
    ap.add_argument("--compliance-cond", action="store_true",
                    help="T2:服从率条件轴(数据须含 compliance_per_episode 或"
                         "以默认 0.6 充当)。节点特征末列广播,F_in+1")
    ap.add_argument("--coarse-k", type=int, default=0,
                    help="F3:多尺度粗块边长(单元数),0 = 关。每层细传播后在 "
                         "k×k 粗块图上再传一跳并播回,感受野 ×k")
    ap.add_argument("--eval-npz", action="append", default=[], metavar="PATH",
                    help="留出格的 npz,可重复。格名从 cell_per_episode 读,"
                         "四格(train/P/L/LP)各报一份 H*")
    ap.add_argument("--n-layouts", type=int, default=0, metavar="N",
                    help="F10:只取前 N 个布局。0 = 全部(默认)")
    ap.add_argument("--eps-per-layout", type=int, default=0, metavar="M",
                    help="F10:每布局最多 M 条 episode。0 = 全部(默认)。"
                         "与 --n-layouts 配合造同总量、只差多样性的对照臂")
    ap.add_argument("--graph-cache", action="store_true",
                    help="缓存 cells_to_graph 的输出(纯性能,数值逐位不变)。"
                         "实测单步构图里它占 90%%,且 build_batch 与 "
                         "build_actionfree_ctx 今天各建一次同样的图。"
                         "代价是内存:缓存 N_episode×T 张图,开前先量峰值 RSS")
    ap.add_argument("--device", default="",
                    help="cpu/cuda/mps。空 = 不设 default device(与旧版逐位相同);"
                         "设了则全部张量默认建在该设备上")
    a = ap.parse_args()
    if a.exit_scale_norm and (
            not a.scale_cond or a.exit_head <= 0.0 or a.exit_arrivals > 0.0
            or a.exit_evac > 0.0 or a.exit_util):
        raise SystemExit("--exit-scale-norm 需要scale_cond与标准queue/throughput出口头")
    if a.exit_scale_cap_global and not a.exit_scale_norm:
        raise SystemExit("--exit-scale-cap-global 需要 --exit-scale-norm")
    if a.device:
        torch.set_default_device(a.device)
        print("device=%s" % a.device)
    torch.manual_seed(a.seed)
    data = load_cells_data(
        a.npz, k=a.k, eps_per_layout=a.eps_per_layout,
        layout_filter=set(range(a.n_layouts)) if a.n_layouts > 0 else None,
        allow_terminal_padding=bool(a.terminal_padding))
    n_lay = len(set(int(data["layout_idx"][i]) for i in data["sel"]))
    print("episodes=%d layouts=%d T_use=%d reward_scale=%.3f"
          % (len(data["sel"]), n_lay, data["T_use"], data["reward_scale"]))
    wm = _build_model(a)
    wm.exit_scale_norm = bool(a.exit_scale_norm)
    wm.exit_scale_cap_global = bool(a.exit_scale_cap_global)
    wm.exit_var_by_scale = {}
    print("F1 pool_keep_scale=%s  F2 geo_node_feat=%s  "
          "F3 rgcn_layers=%d coarse_k=%d  F11 dens_recon=%.3g  F12 exit_head=%.3g"
          "  F15 kin=%.3g  F16 intent=%.3g  T2 compliance_cond=%s  "
          "G11 exit_cond=%s"
          % (a.pool_keep_scale, a.geo_node_feat, a.rgcn_layers, a.coarse_k,
             a.dens_recon, a.exit_head, a.kin_recon, a.intent_recon,
             a.compliance_cond, bool(a.exit_cond)))
    print("  G11 exit_util=%s  scale_cond=%s scale_film=%s "
          "gru_input_norm=%s residual_gru=%s residual_gate_init=%g "
          "residual_scale_gate=%s exit_scale_norm=%s exit_scale_cap_global=%s"
          % (bool(a.exit_util), bool(a.scale_cond), bool(a.scale_film),
             bool(a.gru_input_norm), bool(a.residual_gru), a.residual_gate_init,
             bool(a.residual_scale_gate), bool(a.exit_scale_norm),
             bool(a.exit_scale_cap_global)))
    if a.kin_recon > 0.0:
        kv = kin_target_var(data, k=a.k, min_dens=a.kin_occ_min_dens)
        wm.kin_var.copy_(torch.as_tensor(kv, dtype=wm.kin_var.dtype))
        print("  F15 数据集级目标方差: speed %.3g  vx %.3g  vz %.3g" % tuple(kv))
        if a.kin_occ_min_dens > 0.0:
            print("  B3 kin 占用掩码: 真密度 >= %.3g ped/m² 的单元才计入速度损失"
                  % a.kin_occ_min_dens)
    exit_var_by_scale = None
    a.exit_var_by_scale = {}
    if a.exit_head > 0.0:
        ev = exit_target_var(data, k=a.k, util=bool(a.exit_util),
                             evac=bool(a.exit_evac > 0.0),
                             arrivals=bool(a.exit_arrivals > 0.0),
                             clip_p=(a.exit_var_clip if a.exit_var_clip > 0 else None))
        wm.exit_var.copy_(torch.as_tensor(ev, dtype=wm.exit_var.dtype))
        if a.exit_scale_norm:
            exit_var_by_scale = exit_target_var_by_scale(
                data, k=a.k,
                clip_p=(a.exit_var_clip if a.exit_var_clip > 0 else None),
                global_cap=ev if a.exit_scale_cap_global else None)
            a.exit_var_by_scale = exit_var_by_scale
            wm.exit_var_by_scale = exit_var_by_scale
            print("  F12 逐规模出口方差:", {
                round(key, 6): [round(value, 6) for value in values]
                for key, values in exit_var_by_scale.items()})
        # 窗口秒数从**数据的 meta** 读,不从命令行 —— 训练脚本没有 --action-repeat,
        # 而且这个值必须与采数据时用的一致,靠人手传就会错配。
        cfg = data["meta"].get("config", {})
        ar = int(cfg.get("action_repeat", MACRO_ACTION_REPEAT))
        wm.window_s.fill_(float(ar * 2.0))
        wm.max_ped.fill_(float(cfg.get("max_pedestrians", 1000)))
        if getattr(wm, "scale_cond", False):
            import math
            wm.scale_log.fill_(math.log(max(float(cfg.get("max_pedestrians", 1000)), 1.0) / 1000.0))
        print("  F12/F13 窗口 %.0f s(action_repeat=%d),人数上限 %.0f"
              % (float(wm.window_s), ar, float(wm.max_ped)))
        print("  F12 数据集级目标方差: 排队 %.3g  吞吐 %.3g" % (ev[0], ev[1]))
    print("  G10 E-target: cf 排序目标 = %s" % a.cf_target)
    lambdas = training_lambdas(a)
    if a.kin_occ_min_dens > 0.0 and a.kin_recon <= 0.0:
        raise SystemExit("--kin-occ-min-dens 需要 --kin-recon > 0(没有头就没有"
                         "可掩码的损失),别静默空转")
    k_sched = ([int(x) for x in a.k_schedule.split(",") if x.strip()]
               if a.k_schedule else [])
    validate_horizons(data["T_use"], a.k, k_sched)
    pre = stage0_metrics(wm, data, k=(k_sched[-1] if k_sched else a.k),
                         graph_cache=bool(a.graph_cache))
    print("PRE ", {kk: round(v, 5) for kk, v in pre.items()})
    hist = train_cell_wm(wm, data, steps=a.steps, k=a.k,
                         batch_rows=a.batch_rows, lr=a.lr, seed=a.seed,
                         lambdas=lambdas, cf_pairs=a.cf_pairs,
                         tb_dir=(a.tb or (os.path.join(a.out, "tb") if a.out else "")),
                         graph_cache=bool(a.graph_cache),
                         roll_anchor=a.roll_anchor, anchor_sigma=a.anchor_noise,
                         cf_target=str(a.cf_target),
                         periodic_ckpt=_make_ckpt_saver(wm, a),
                         z_refresh=a.z_refresh, k_schedule=k_sched,
                         exit_var_by_scale=exit_var_by_scale,
                         row_probabilities=arrival_row_probabilities(
                             data, wm.exit_service_rate.detach().cpu().tolist(),
                             getattr(a, "exit_arrival_row_oversample", 1.0)))
    post = stage0_metrics(wm, data, k=a.k, graph_cache=bool(a.graph_cache))
    print("POST", {kk: round(v, 5) for kk, v in post.items()})
    ratio = post["action_sensitivity"] / max(pre["action_sensitivity"], 1e-12)
    print("action_sensitivity %.5f -> %.5f (×%.2f)"
          % (pre["action_sensitivity"], post["action_sensitivity"], ratio))
    # 先落 ckpt 再跑评估(2026-09-02 教训:评估格阶段被杀,3h 训练成果随没保存的
    # ckpt 一起丢)。ckpt 只依赖模型与配置,与评估无关;metrics.json 仍留在最后
    # (含评估结果)。
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        # flag 一起存:探针/诊断必须按**训练时**的配置重建模型,否则节点特征维度
        # 对不上(或更糟:对得上但语义错位)。
        torch.save({"state_dict": wm.state_dict(),
                    "z_dim": a.z_dim, "c_dim": a.z_dim,
                    "dens_hidden": int(a.dens_hidden),
                    "pool_keep_scale": bool(a.pool_keep_scale),
                    "geo_feat": bool(a.geo_node_feat),
                    "rgcn_layers": int(a.rgcn_layers),
                    "coarse_k": int(a.coarse_k),
                    "dens_recon": bool(a.dens_recon > 0.0),
                    "exit_head": bool(a.exit_head > 0.0),
                    "exit_cap": bool(a.exit_cap),
                    "exit_cond": bool(a.exit_cond),
                    "exit_util": bool(a.exit_util),
                    "cf_target": str(a.cf_target),
                    "kin_recon": bool(a.kin_recon > 0.0),
                    "kin_occ_min_dens": float(a.kin_occ_min_dens),
                    "intent_recon": bool(a.intent_recon > 0.0),
                    "compliance_cond": bool(a.compliance_cond),
                        "dens_occ": bool(a.dens_occ),
                        "dens_feedback": bool(a.dens_feedback),
                    "roll_anchor": float(a.roll_anchor),
                    "anchor_sigma": float(a.anchor_noise),
                    "lam_c": float(a.lam_c),
                    "reward_weight": float(getattr(a, "reward_weight", LAMBDAS["r"])),
                    "reward_aux": bool(getattr(a, "reward_aux", 0.0) > 0.0),
                    "exit_evac": bool(getattr(a, "exit_evac", 0.0) > 0.0),
                    "exit_arrivals": bool(getattr(a, "exit_arrivals", 0.0) > 0.0),
                    "scale_cond": bool(getattr(a, "scale_cond", False)),
                    "scale_film": bool(getattr(a, "scale_film", False)),
                   "gru_input_norm": bool(getattr(a, "gru_input_norm", False)),
                   "residual_gru": bool(getattr(a, "residual_gru", False)),
                   "residual_gate_init": float(getattr(a, "residual_gate_init", 0.0)),
                   "residual_scale_gate": bool(getattr(a, "residual_scale_gate", False)),
                   "cohort_dynamics": bool(getattr(a, "cohort_dynamics", False)),
                   "exit_service_rates": getattr(wm, "exit_service_rate", torch.tensor([])).detach().cpu().tolist(),
                   "exit_arrival_peak": float(getattr(a, "exit_arrival_peak", 0.0)),
                   "exit_arrival_row_oversample": float(getattr(a, "exit_arrival_row_oversample", 1.0)),
                   "exit_scale_norm": bool(getattr(a, "exit_scale_norm", False)),
                   "exit_var_by_scale": getattr(a, "exit_var_by_scale", {}),
                   "exit_scale_cap_global": bool(getattr(a, "exit_scale_cap_global", False))},
                   os.path.join(a.out, "cell_wm.pt"))
    # H* 按**累积回报**定相对阈值(设计文档 §9.2/§9.3)。单步 reward_mse 仍打印,
    # 但只作辅助参考 —— 在这个问题上单步量本身接近噪声,不能当门。
    cum = cumulative_metrics(wm, data, k=a.k, graph_cache=bool(a.graph_cache))
    print("H* = %d / %d macro steps (alpha 随噪声下界逐 h 定, = %d sim-s)"
          % (cum["h_star"], a.k, cum["h_star"] * MACRO_ACTION_REPEAT * 2))
    if "exit" in cum:
        last_e = cum["exit"]["per_h"][-1]
        print("H*_exit = %d / %d (出口头累积吞吐; 末位 ρ全 %.2f ρ布局 %.2f R² %.2f)"
              % (cum["exit"]["h_star"], a.k, last_e["rho_all"],
                 last_e["rho_layout"], last_e["cum_r2"]))
    for row in cum["per_h"]:
        print("  h=%2d cum_mse %.5f  a=%.2f a×Var=%.5f  噪声下界 %s  %s"
              % (row["h"], row["cum_mse"], row["alpha"],
                 row["alpha"] * row["cum_var"],
                 "%.3f" % row["noise_floor"] if row["noise_floor"] else "n/a",
                 "ok" if row["ok"] else "FAIL"))
    print("value head mse %.5f  Var(rtg) %.5f"
          % (cum["value_mse"], cum["value_var"]))
    # F6:二维留出网格逐格报 H*。第四章依赖 P 格(策略外推),第五章选址依赖 L 格
    # (布局外推);只报一个总数等于没报外推。
    per_cell = {data["cell"] or "train": _cell_report(cum, post)}
    for path in a.eval_npz:
        ed = load_cells_data(path, k=a.k, reward_scale=data["reward_scale"])
        name = ed["cell"] or os.path.basename(path)
        if name in per_cell:
            raise SystemExit(f"格名重复:{name}(训练集与 {path} 同格?)")
        ecum = cumulative_metrics(wm, ed, k=a.k, graph_cache=bool(a.graph_cache))
        epost = stage0_metrics(wm, ed, k=a.k, graph_cache=bool(a.graph_cache))
        per_cell[name] = _cell_report(ecum, epost)
        extra = ""
        if "exit" in ecum:
            extra = "  H*exit=%d/%d ρ=%.2f" % (
                ecum["exit"]["h_star"], a.k, ecum["exit"]["per_h"][-1]["rho_all"])
        print("[%s] episodes=%d arms=%s  H*=%d/%d  inv_acc=%.3f  act_sens=%.5f%s"
              % (name, len(ed["sel"]), ",".join(ed["arms"]), ecum["h_star"], a.k,
                 epost.get("inv_acc", float("nan")),
                 epost["action_sensitivity"], extra))
    if a.eval_npz:
        print("留出网格 H*:", {kk: v["h_star"] for kk, v in per_cell.items()})
    if a.out:
        # ckpt 已在 POST 后落盘(见上,2026-09-02 教训);这里只补 metrics.json
        # (含评估结果)。
        json.dump({"pre": pre, "post": post, "hist": hist, "cum": cum,
                   "per_cell": per_cell,
                   "flags": {"rgcn_layers": int(a.rgcn_layers),
                             "coarse_k": int(a.coarse_k),
                             "pool_keep_scale": bool(a.pool_keep_scale),
                             "geo_node_feat": bool(a.geo_node_feat),
                             "dens_recon": float(a.dens_recon),
                             "exit_head": float(a.exit_head),
                             "exit_cap": bool(a.exit_cap),
                             "exit_cond": bool(a.exit_cond),
                             "exit_util": bool(a.exit_util),
                             "cf_target": str(a.cf_target),
                             "exit_roll": float(a.exit_roll),
                             "reward_aux": bool(a.reward_aux > 0.0),
                             "exit_evac": bool(a.exit_evac > 0.0),
                             "exit_arrivals": bool(a.exit_arrivals > 0.0),
                             "scale_cond": bool(a.scale_cond),
                             "scale_film": bool(a.scale_film),
                             "kin_recon": float(a.kin_recon),
                             "kin_occ_min_dens": float(a.kin_occ_min_dens),
                             "intent_recon": float(a.intent_recon),
                             "compliance_cond": bool(a.compliance_cond),
                        "dens_occ": bool(a.dens_occ),
                        "dens_feedback": bool(a.dens_feedback),
                    "roll_anchor": float(a.roll_anchor),
                             "anchor_sigma": float(a.anchor_noise),
                             "lam_c": float(a.lam_c),
                    "reward_weight": float(getattr(a, "reward_weight", LAMBDAS["r"])),
                    "reward_aux": bool(getattr(a, "reward_aux", 0.0) > 0.0),
                    "exit_evac": bool(getattr(a, "exit_evac", 0.0) > 0.0),
                    "exit_arrivals": bool(getattr(a, "exit_arrivals", 0.0) > 0.0),
                    "scale_cond": bool(getattr(a, "scale_cond", False)),
                    "scale_film": bool(getattr(a, "scale_film", False)),
                   "gru_input_norm": bool(getattr(a, "gru_input_norm", False)),
                   "residual_gru": bool(getattr(a, "residual_gru", False)),
                   "residual_gate_init": float(getattr(a, "residual_gate_init", 0.0)),
                   "residual_scale_gate": bool(getattr(a, "residual_scale_gate", False)),
                   "cohort_dynamics": bool(getattr(a, "cohort_dynamics", False)),
                   "exit_service_rates": getattr(wm, "exit_service_rate", torch.tensor([])).detach().cpu().tolist(),
                   "exit_arrival_peak": float(getattr(a, "exit_arrival_peak", 0.0)),
                   "exit_arrival_row_oversample": float(getattr(a, "exit_arrival_row_oversample", 1.0)),
                   "exit_scale_norm": bool(getattr(a, "exit_scale_norm", False)),
                   "exit_var_by_scale": getattr(a, "exit_var_by_scale", {}),
                   "exit_scale_cap_global": bool(getattr(a, "exit_scale_cap_global", False))},
                   "reward_scale": data["reward_scale"]},
                  open(os.path.join(a.out, "metrics.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
