"""留出布局上的场级 rollout 可视化:平面图 + 动态演化拼图 + 预测 vs 真值定量图。

用途(2026-08-29 设计,经用户确认)
--------------------------------
给「现在模型到底预测得怎么样」一个**场级**答案,补足 make_figures 只有汇总指标的
缺口。全部产物零新增训练、零新增采集:

- 模型:`runs/v4final/wm_s0`(标定后物理,5 种子里的综合最优)
- 数据:`runs/v3cal/data_L_geom.npz` —— 5 个**训练时没见过的**留出布局,
  每条 episode 带 21 宏步(×6 s)的 12 通道栅格真值
- 滚动口径:与 wm_dyn_probe 相同 —— 只用 t=0 的真值编码 z,之后按**记录的
  真实动作序列**滚动 GRU,逐步解码密度场/速度场/出口读数。这测的是开环
  动力学,不是重建(重建列由 h=0 帧单独给出)。

产出(--out 目录下)
------------------
- ``plan_<layout>.png``                平面图:墙/出口/牌(颜色=指向出口)/5m 网格
- ``evolution_dens_<layout>.png``      行=真值/预测/误差,列=t=0/18/36/54 s
- ``evolution_speed_<layout>.png``     同上,速度场(空格掩码)
- ``quant_<layout>.png``               逐格散点@h9 + 逐出口累计疏散 + 场内人数守恒曲线
- ``summary_by_layout.png`` / ``.json`` 逐布局指标(该布局**全部** episode)

用法
----
    cd python && python3 -m station_rl.wm_field_evolution \
        --wm runs/v4final/wm_s0/cell_wm.pt \
        --npz runs/v3cal/data_L_geom.npz --out runs/figs_evolution
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from station_rl.cell_state import _DENSITY_NORM, _SPEED_NORM, DENS_COL
from station_rl.cell_world_model import build_batch, load_cell_wm
from station_rl.make_figures import _note, _setup
from station_rl.train_cell_wm import _CellsView, load_cells_data

# 栅格通道序(cell_state 模块 docstring 是单源):0 density / 1 speed / 4 walkable
CH_DENS, CH_SPEED, CH_WALK = 0, 1, 4
# 出口行(cell_state.EXIT_ROW_DIM):[x, z, width, queue_frac, evac_frac, throughput]
EX_X, EX_Z, EX_W, EX_QUEUE, EX_EVAC, EX_THR = range(6)
# 速度场只在「有人」的格子上有定义:真值或预测密度低于此(ped/m²)则掩掉
OCC_DENS = 0.1


# ------------------------------------------------------------------ 纯工具
def _scatter_to_grid(vals, grid_iz, grid_ix, cell_mask, nz: int, nx: int):
    """逐节点量 -> (nz, nx) 场;非单元格(墙/画布外)为 NaN。

    单元节点与 (iz, ix) 一一对应(cells_to_graph 的 keep 过滤保证),所以
    直接散置无歧义。vals/grid_iz/grid_ix/cell_mask 均为 [N]。
    """
    out = np.full((nz, nx), np.nan, np.float64)
    m = np.asarray(cell_mask) > 0
    iz = np.asarray(grid_iz)[m]
    ix = np.asarray(grid_ix)[m]
    v = np.asarray(vals, np.float64)[m]
    ok = (iz >= 0) & (iz < nz) & (ix >= 0) & (ix < nx)
    out[iz[ok], ix[ok]] = v[ok]
    return out


def _pooled_r2(pred, tgt, mask):
    """合并口径 R² = 1 − SE/Var,误差与方差都在掩码内全局合并。

    与 wm_dyn_probe.masked_r2 同义,这里接受任意形状数组(按掩码拉平)。
    无有效点或零方差时返回 nan —— 不把 0 当答案。
    """
    w = np.asarray(mask, bool)
    if not w.any():
        return float("nan")
    p = np.asarray(pred, np.float64)[w]
    t = np.asarray(tgt, np.float64)[w]
    var = float(t.var())
    if var < 1e-12:
        return float("nan")
    return 1.0 - float(((p - t) ** 2).mean()) / var


def _grid_params(data, li: int):
    """cells_static_grid[li] = [nx, nz, cell, ox, oz, size_x, size_z]。"""
    g = data["npz"]["cells_static_grid"][li].astype(np.float64)
    nx, nz, cell, ox, oz = int(g[0]), int(g[1]), float(g[2]), float(g[3]), float(g[4])
    return {"nx": nx, "nz": nz, "cell": cell, "ox": ox, "oz": oz,
            "size_x": float(g[5]), "size_z": float(g[6])}


def _layout_names(data):
    """layout_idx -> 布局 JSON 文件名(layout_file 列不在 data['npz'],从原文件读)。"""
    d = np.load(data["npz_path"], allow_pickle=True)
    files = d["layout_file_per_episode"]
    lidx = data["layout_idx"]
    return {int(lidx[i]): str(files[i]) for i in data["sel"]}


# ------------------------------------------------------------------ rollout
def _truth_dens(sb) -> torch.Tensor:
    """状态批里的真值密度(归一化口径)-> [B, N],喂 decode_density 反馈通道。"""
    n = np.asarray(sb["nodes"])
    d = torch.as_tensor(n[:, :, DENS_COL] if n.ndim == 3 else n[:, DENS_COL])
    return d.float()


@torch.no_grad()
def rollout_rows(wm, data, rows, horizon: int, chunk: int = 32,
                 dens_fb: str = "teacher"):
    """从 t=0 真值出发,按记录动作滚 horizon 步。

    dens_feedback 模型的 prev_dens 口径:teacher(默认,与训练逐位一致)/
    closed(喂自身预测)/none(仅旧非残差模型)。详见循环内注释。

    -> {"dens": [R, H+1, nz, nx], "speed": 同形, "exits": [R, H+1, E, 2], "gp": ...}
    密度 ped/m²、速度 m/s;出口行 [排队(人), 窗口吞吐(人/6s)]。
    h=0 帧 = 输入回显(t=0 是编码器输入,不做动力学预测),h>=1 = 滚动预测。
    """
    if not getattr(wm, "dens_recon", False):
        raise SystemExit("ckpt 缺 dens 重建头,解不出密度场(--dens-recon 训的才有)")
    # kin 重建头在只开 --dens-recon 的模型上不存在:速度场留全 NaN,下游按此跳过
    have_kin = bool(getattr(wm, "kin_recon", False))
    geo = bool(getattr(wm, "geo_feat", False))
    max_ped = float(getattr(wm, "max_ped", torch.tensor(1000.0)))
    view = _CellsView(data)
    gp = _grid_params(data, int(data["layout_idx"][data["sel"][rows[0]]]))
    nz, nx = gp["nz"], gp["nx"]

    R = len(rows)
    H = horizon
    dens = np.full((R, H + 1, nz, nx), np.nan)
    speed = np.full((R, H + 1, nz, nx), np.nan)
    exits = None
    for i0 in range(0, R, chunk):
        rc = rows[i0:i0 + chunk]
        # t=0 状态编码 + 0..H 各时刻 ctx(动作边随时间变,h_nodes 随之变)
        sb0, cb0 = build_batch([view(r, 0) for r in rc],
                               [data["actions"][r, 0] for r in rc], geo=geo)
        z = wm.encode_state(sb0)
        C, HN, CB, SB = {}, {}, {}, {0: sb0}
        for t in range(H + 1):
            if t == 0:
                CB[t] = cb0
            else:
                SB[t], CB[t] = build_batch([view(r, t) for r in rc],
                                           [data["actions"][r, t] for r in rc],
                                           geo=geo)
            C[t], HN[t] = wm.encode_ctx(CB[t])
        giz = np.asarray(CB[0]["grid_iz"])
        gix = np.asarray(CB[0]["grid_ix"])
        cmask = np.asarray(CB[0]["cell_mask"])     # 单元集合随时间不变,用 t=0 的
        E = np.asarray(CB[0]["exit_mask"]).shape[1]
        EW = 3 if getattr(wm, "exit_evac", False) else 2
        arrivals_mode = bool(getattr(wm, "exit_arrivals", False))
        q_svc = None
        if exits is None:
            exits = np.full((R, H + 1, E, EW), np.nan)
        # S1 残差协议(2026-09-19,同 wm_abm_compare):dens_feedback 模型的
        # decode_density 必须喂 prev_dens,否则残差模型"裸奔"读数全假。
        # teacher = 喂真值上窗(h=0 喂 t0 真值,同训练 pt=max(t-1,0));
        # closed  = 喂模型自身上一窗预测(闭环,测误差累积)。
        d_fb = getattr(wm, "dens_feedback", False) and dens_fb != "none"
        for h in range(0, H + 1):
            if h == 0:
                # t=0 是编码器输入而非预测目标:密度场直接回显真值。残差模型
                # 在 t0 没有可读的解码口径(不喂 prev 幅度全错,喂 prev 得到的
                # 只是头输出的修正量,2026-09-25 出图实测);运动场保持原重建
                # 路径,旧行为逐位不变
                d_pred = _truth_dens(SB[0]).cpu().numpy()
                k_pred = (wm.decode_kinematics(z, HN[0], CB[0]).cpu().numpy()
                          if have_kin else None)
            else:
                z, wm.dynamics_step(z, C[h - 1])
                if d_fb:
                    pd = (_truth_dens(SB[h - 1]) if dens_fb == "teacher"
                          else torch.as_tensor(np.array(d_pred,
                                                        dtype=np.float32)))
                else:
                    pd = None
                d_pred = wm.decode_density(z, HN[h], CB[h],
                                           prev_dens=pd).cpu().numpy()
                k_pred = (wm.decode_kinematics(z, HN[h], CB[h]).cpu().numpy()
                          if have_kin else None)
            if arrivals_mode:
                # 方案11:吞吐/队列由解析服务层递归读出(q^svc 起点=窗口真值队列)
                import torch as _torch
                from station_rl.cell_state import EXIT_QUEUE_COL as _QCOL
                _pred = wm.decode_exits(z, HN[h], CB[h])
                if h == 0:
                    _n0 = _torch.as_tensor(SB[0]["nodes"])
                    _ei = _torch.as_tensor(CB[0]["exit_idx"])
                    q_svc = (_n0.reshape(-1, _n0.shape[-1])
                             .index_select(0, _ei.reshape(-1))
                             .reshape(*_ei.shape, -1)[..., _QCOL].detach().clone())
                _thr, q_svc = wm.service_step(q_svc, _pred[..., 1], CB[h])
                e_pred = _torch.stack([q_svc, _thr], dim=-1).cpu().numpy()
            else:
                e_pred = wm.decode_exits(z, HN[h], CB[h]).cpu().numpy()
            for b in range(len(rc)):
                r = i0 + b
                dens[r, h] = _scatter_to_grid(
                    d_pred[b] * _DENSITY_NORM, giz[b], gix[b], cmask[b], nz, nx)
                if k_pred is not None:
                    speed[r, h] = _scatter_to_grid(
                        k_pred[b, :, 0] * _SPEED_NORM, giz[b], gix[b], cmask[b], nz, nx)
                exits[r, h] = e_pred[b] * max_ped
        del C, HN, CB, sb0, cb0
    return {"dens": dens, "speed": speed, "exits": exits, "gp": gp}


def truth_rows(data, rows, horizon: int):
    """真值场(物理单位),与 rollout_rows 同形;出口行保留原 6 列(份额口径)。"""
    gp = _grid_params(data, int(data["layout_idx"][data["sel"][rows[0]]]))
    nz, nx = gp["nz"], gp["nx"]
    R, H = len(rows), horizon
    dens = np.zeros((R, H + 1, nz, nx))
    speed = np.zeros((R, H + 1, nz, nx))
    walk = np.zeros((R, nz, nx))
    exits = None
    n = data["npz"]
    for r, row in enumerate(rows):
        i = data["sel"][row]
        li = int(data["layout_idx"][i])
        ne = int(round(float(n["cells_static_exit_mask"][li].sum())))
        ras = n["cells_raster"][i, :H + 1].astype(np.float32)  # (H+1, C, NZ, NX)
        dens[r] = ras[:, CH_DENS, :nz, :nx] * _DENSITY_NORM
        speed[r] = ras[:, CH_SPEED, :nz, :nx] * _SPEED_NORM
        walk[r] = ras[0, CH_WALK, :nz, :nx]
        ex = n["cells_exits"][i, :H + 1, :ne].astype(np.float64)
        if exits is None:
            exits = np.zeros((R, H + 1, ne, ex.shape[-1]))
        exits[r] = ex
    return {"dens": dens, "speed": speed, "walk": walk, "exits": exits, "gp": gp}


def field_mass(dens, walk, cell: float):
    """场内人数 = Σ 密度 × 单元面积 × 可通行比例(pred 的非单元位是 NaN,nansum 跳过)。"""
    return np.nansum(dens * walk[:, None] * cell ** 2, axis=(2, 3))  # (R, T)


# ------------------------------------------------------------------ 指标
def layout_metrics(pred, truth, horizon: int, max_ped: float, hs=(1, 3, 9)):
    """逐布局指标(合并该布局全部 episode)。R² 无量纲;偏差/残差为 %。"""
    walk = truth["walk"]                                     # (R, nz, nx)
    wm2 = walk > 0
    out = {"dens_r2": {}, "speed_r2": {}, "dens_rmse": {}}
    for h in hs:
        if h > horizon:
            continue
        # 掩码含 isfinite:低可通行格子(如 --walk-min 置 NaN 后)不进指标
        dm = wm2 & np.isfinite(pred["dens"][:, h])
        out["dens_r2"][h] = _pooled_r2(pred["dens"][:, h], truth["dens"][:, h], dm)
        out["dens_rmse"][h] = (float(np.sqrt(((pred["dens"][:, h]
                                                - truth["dens"][:, h])[dm]
                                               ** 2).mean()))
                               if dm.any() else float("nan"))
        if np.isfinite(pred["speed"]).any():
            occ = wm2 & (truth["dens"][:, h] > OCC_DENS)
            out["speed_r2"][h] = _pooled_r2(
                np.nan_to_num(pred["speed"][:, h], nan=0.0),
                truth["speed"][:, h], occ)
    # 疏散:h 时刻累计 = Σ_{t=1..h} Σ_e 吞吐(人);真值用 evac_frac 累计列 × max_ped
    mass0 = field_mass(truth["dens"], truth["walk"], truth["gp"]["cell"])[:, 0]
    ev_t = truth["exits"][:, :, :, EX_EVAC].sum(axis=2) * max_ped         # (R, H+1)
    if pred["exits"].shape[-1] == 3:
        # 方案9:第三通道直接给出累计疏散占比(份额),×max_ped 即人数水平。
        ev_p = pred["exits"][:, 1:, :, 2].sum(axis=2)                  # (R, H, rollout 已×max_ped)
    else:
        ev_p = np.cumsum(pred["exits"][:, 1:, :, 1].sum(axis=2), axis=1)  # (R, H)
    pt, tt = ev_p[:, horizon - 1], ev_t[:, horizon]
    ok = tt > 1.0
    out["evac_corr"] = (float(np.corrcoef(pt[ok], tt[ok])[0, 1])
                        if ok.sum() >= 3 and pt[ok].std() > 1e-9 else float("nan"))
    out["evac_rel_dev_med"] = (float(np.median(np.abs(pt[ok] - tt[ok]) / tt[ok]) * 100)
                               if ok.any() else float("nan"))
    # 守恒:场内预测质量 + 预测已疏散 ≈ 初始人数
    mass_p = field_mass(pred["dens"], truth["walk"], truth["gp"]["cell"])[:, horizon]
    resid = np.abs(mass_p + ev_p[:, horizon - 1] - mass0) / np.maximum(mass0, 1.0)
    out["mass_resid_med"] = float(np.median(resid) * 100)
    out["n_episodes"] = int(len(mass0))
    out["mass0_med"] = float(np.median(mass0))
    return out


# ------------------------------------------------------------------ 画图
def _imshow_field(ax, field, gp, cmap, vmin, vmax):
    """z 向下为正(Godot 顶视惯例),世界坐标(米)。NaN(墙/画布外)留白。"""
    cmap = cmap.copy()
    cmap.set_bad("white")
    return ax.imshow(np.ma.masked_invalid(field), origin="upper", cmap=cmap,
                     vmin=vmin, vmax=vmax,
                     extent=[gp["ox"], gp["ox"] + gp["nx"] * gp["cell"],
                             gp["oz"] + gp["nz"] * gp["cell"], gp["oz"]],
                     aspect="equal")


def _overlay_structure(ax, layout, lw=1.0):
    """墙线(厚度感知:块≥10m 深灰填充,与 fig_plan 同语义) + 出口 + 牌。世界系(米)。"""
    from matplotlib.patches import Rectangle
    wt = float(layout.get("wall_thickness", 0.4))
    for w in layout.get("walls", []):
        t = float(w.get("thickness", wt))
        x0, x1 = sorted((float(w["from"][0]), float(w["to"][0])))
        z0, z1 = sorted((float(w["from"][1]), float(w["to"][1])))
        if t >= 10.0:
            if x1 - x0 >= z1 - z0:
                zc = (z0 + z1) / 2
                rect = Rectangle((x0, zc - t / 2), x1 - x0, t)
            else:
                xc = (x0 + x1) / 2
                rect = Rectangle((xc - t / 2, z0), t, z1 - z0)
            rect.set(facecolor="#666666", edgecolor="black", linewidth=0.3, zorder=5)
            ax.add_patch(rect)
        else:
            ax.plot([w["from"][0], w["to"][0]], [w["from"][1], w["to"][1]],
                    color="black", lw=max(lw, 1.2), solid_capstyle="butt", zorder=5)
    for e in layout.get("exits", []):
        ax.plot(e["pos"][0], e["pos"][1], marker="s", ms=5, color="#1a9850",
                mec="black", mew=0.5, zorder=6)
    for s in layout.get("signs", []):
        ax.plot(s["pos"][0], s["pos"][1], marker="^", ms=4, color="#2166ac",
                mec="black", mew=0.4, zorder=6)


def fig_plan(layout, gp, name, out_path, plt, subtitle="(留出格,训练时未见)"):
    """平面图:轮廓/墙/出口(宽度)/牌(颜色=指向,箭头=朝向)/分区/5m 网格。"""
    exits = layout.get("exits", [])
    colors = {e["id"]: plt.get_cmap("tab10")(j % 10) for j, e in enumerate(exits)}
    fig, ax = plt.subplots(figsize=(9, 5))
    for sp in layout.get("spaces", []):
        poly = np.asarray(sp["polygon"], float)
        ax.fill(poly[:, 0], poly[:, 1], alpha=0.10, color="#4393c3", zorder=1)
        ax.text(poly[:, 0].mean(), poly[:, 1].mean(), sp.get("name", ""),
                fontsize=9, color="#2166ac", ha="center", va="center", zorder=2)
    # 墙按厚度画实心矩形(中心线对称挤出,_add_box_segment 语义);
    # 房间级大块(厚 ≥ 10 m)用深灰填充,与黑墙区分 —— 否则大块障碍在图上
    # 看起来只是条细线,空间结构完全不可读(2026-08-29 用户反馈)。
    # 按厚度而非语义标签着色:块场景里障碍物不挂 kind(用户裁决)。
    from matplotlib.patches import Rectangle
    wt = float(layout.get("wall_thickness", 0.4))
    for w in layout.get("walls", []):
        x0, x1 = sorted((float(w["from"][0]), float(w["to"][0])))
        z0, z1 = sorted((float(w["from"][1]), float(w["to"][1])))
        t = float(w.get("thickness", wt))
        block = t >= 10.0
        if x1 - x0 >= z1 - z0:                      # 水平段:厚在 z
            zc = (z0 + z1) / 2
            rect = Rectangle((x0, zc - t / 2), x1 - x0, t)
        else:                                       # 垂直段:厚在 x
            xc = (x0 + x1) / 2
            rect = Rectangle((xc - t / 2, z0), t, z1 - z0)
        rect.set(facecolor="#666666" if block else "black",
                 edgecolor="black", linewidth=0.3, zorder=5)
        ax.add_patch(rect)
    cell = gp["cell"]
    for ix in range(gp["nx"] + 1):
        ax.axvline(gp["ox"] + ix * cell, color="#cccccc", lw=0.3, zorder=2)
    for iz in range(gp["nz"] + 1):
        ax.axhline(gp["oz"] + iz * cell, color="#cccccc", lw=0.3, zorder=2)
    top_edge_n = 0
    for e in exits:
        ax.plot(e["pos"][0], e["pos"][1], marker="s", ms=11, color=colors[e["id"]],
                mec="black", mew=1.0, zorder=6)
        # 贴边的出口标签往场内收,防出界;同贴上沿的交错两层,防互撞
        dx, dy = 6, 6
        if e["pos"][1] < gp["oz"] + 0.18 * gp["size_z"]:
            dy = -14 - 12 * (top_edge_n % 2)
            top_edge_n += 1
        if e["pos"][0] > gp["ox"] + 0.85 * gp["size_x"]:
            dx = -70
        ax.annotate(f'{e["id"]}(宽{e["width"]:.1f}m)', e["pos"], fontsize=8,
                    xytext=(dx, dy), textcoords="offset points", zorder=7)
    for s in layout.get("signs", []):
        tgt = s.get("target_exit", "")
        c = colors.get(tgt, "#666666")
        rad = np.deg2rad(float(s.get("yaw_deg", 0.0)))
        ax.arrow(s["pos"][0], s["pos"][1], 3.0 * np.sin(rad), 3.0 * np.cos(rad),
                 width=0.22, head_width=1.3, head_length=1.4, color=c, zorder=7,
                 length_includes_head=True)
        ax.plot(s["pos"][0], s["pos"][1], marker="^", ms=8, color=c, mec="black",
                mew=0.8, zorder=8)
        # 牌数量多时(如 M17-20 的 36-39 块)逐牌文本必然互撞(2026-09-25
        # 视觉评审):只画三角+指向箭头,颜色已编码指向出口
        if len(layout.get("signs", [])) <= 16:
            ax.annotate(s["id"], s["pos"], fontsize=7.5, xytext=(5, -10),
                        textcoords="offset points", zorder=8)
    ax.set_xlim(gp["ox"] - 3, gp["ox"] + gp["size_x"] + 3)
    ax.set_ylim(gp["oz"] + gp["size_z"] + 3, gp["oz"] - 3)   # z 向下为正
    ax.set_aspect("equal")
    ax.set_xlabel("x / m"); ax.set_ylabel("z / m(向下为正)")
    hs = [plt.Line2D([], [], marker="s", ls="", color=colors[e["id"]], mec="black",
                     label=e["id"]) for e in exits]
    ax.legend(handles=hs, fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, -0.16), ncol=5, title="牌颜色 = 指向出口")
    ax.set_title(f"测试布局平面图:{name}{subtitle}")
    note = ("黑线=墙,方块=出口,三角=标识牌(颜色=其指向的出口,箭头=朝向),"
            "灰格=世界模型的 5 m 单元。")
    if any(float(w.get("thickness", 0.0)) >= 10.0 for w in layout.get("walls", [])):
        note += "深灰块=大型障碍块(实心,不可走人)。"
    _note(ax, note, y=-0.44)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig_evolution(pred, truth, channel, frames, layout, name, sec_per_step,
                  out_path, plt, seen=False, fb_note="", walk_note=""):
    """行=真值/预测/误差,列=frames 指定的宏步。channel ∈ {"dens", "speed"}。

    pred/truth 只含展示 episode 一条(第 0 轴长度 1)。
    """
    is_d = channel == "dens"
    gp = truth["gp"]
    walk0 = truth["walk"][0]
    # 真值也掩到单元位上:与预测同口径(白=无单元/墙,黑=单元内密度≈0),
    # 否则真值把墙画成 0 值黑、预测画成留白,两行的「白/黑」语义不一致。
    Ft = np.where(walk0 > 0, truth[channel][0], np.nan)      # (H+1, nz, nx)
    Fp = pred[channel][0]
    if is_d:
        cmap, unit, title, vmin = "inferno", "ped/m²", "密度场", 0.0
        st = np.concatenate([Ft[h][Ft[h] > 0] for h in frames])
        sp = np.concatenate([np.nan_to_num(Fp[h], nan=0.0).ravel() for h in frames])
        sp = sp[sp > 0.01]
        vmax = max(0.5, float(np.percentile(st, 99)) if st.size else 0.5,
                   float(np.percentile(sp, 99)) if sp.size else 0.5)
    else:
        cmap, unit, title, vmin, vmax = "viridis", "m/s", "速度场", 0.0, 1.6
        occ = ((truth["dens"][0] > OCC_DENS)
               | (np.nan_to_num(pred["dens"][0], nan=0.0) > OCC_DENS))
        Ft = np.where(occ, Ft, np.nan)
        Fp = np.where(occ, Fp, np.nan)
    fig, axes = plt.subplots(3, len(frames), figsize=(3.3 * len(frames), 5.6),
                             squeeze=False)
    emax = 1e-9
    im_f = im_e = None
    for j, h in enumerate(frames):
        ft, fp = Ft[h], Fp[h]
        err = np.where(np.isnan(fp) | np.isnan(ft), np.nan, fp - ft)
        if np.isfinite(err).any():
            emax = max(emax, float(np.nanpercentile(np.abs(err), 98)))
        for i, f in enumerate((ft, fp, err)):
            ax = axes[i][j]
            if i < 2:
                im_f = _imshow_field(ax, f, gp, plt.get_cmap(cmap), vmin, vmax)
            else:
                c2 = plt.get_cmap("RdBu_r").copy()
                c2.set_bad("white")
                im_e = ax.imshow(np.ma.masked_invalid(f), origin="upper", cmap=c2,
                                 vmin=-emax, vmax=emax,
                                 extent=[gp["ox"],
                                         gp["ox"] + gp["nx"] * gp["cell"],
                                         gp["oz"] + gp["nz"] * gp["cell"], gp["oz"]],
                                 aspect="equal")
            _overlay_structure(ax, layout)
            if i == 0:
                ax.set_title(f"t = {h * sec_per_step:.0f} s(h={h})", fontsize=10)
            if j == 0:
                ax.set_ylabel(["真值", "预测", "误差"][i], fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.suptitle(f"{title}动态演化:{name}"
                 f"({'训练格,模型训练时见过此几何' if seen else '留出布局,模型训练时未见此几何'})",
                 fontsize=12)
    fig.subplots_adjust(top=0.90)
    # 色标:版面定稿后在网格右侧显式开两根竖轴。锚定面板轴(无论锚单列还是
    # 锚全部)放完色标再 subplots_adjust 都会被挪位叠回面板(2026-09-25 二审);
    # 显式轴不占面板空间,列宽天然一致,bbox_inches="tight" 会把它收进画布。
    pf, pe = axes[1][-1].get_position(), axes[2][-1].get_position()
    cbx = pf.x1 + 0.014
    cax_f = fig.add_axes([cbx, pf.y0, 0.009, pf.height])
    cax_e = fig.add_axes([cbx, pe.y0, 0.009, pe.height])
    cb = fig.colorbar(im_f, cax=cax_f)
    cb.set_label(unit, fontsize=8)
    cb.ax.tick_params(labelsize=7)
    cbe = fig.colorbar(im_e, cax=cax_e)
    cbe.set_label(f"预测−真值 / {unit}", fontsize=8)
    cbe.ax.tick_params(labelsize=7)
    cap = ("模型只用 t=0 的真实状态起步,之后按记录的真实动作序列滚动。"
           if is_d else
           "速度场只在有人的格子上有意义(真值或预测密度 <0.1 ped/m² 的格子留白)。")
    if is_d:
        cap += fb_note + walk_note
    axes[2][0].text(0.0, -0.28, cap + f"t=0 列是模型输入(=真值),h≥1 列才是"
                    f"动力学预测。场色标 0–{vmax:.2f} {unit},误差色标 ±{emax:.2f}。",
                    transform=axes[2][0].transAxes, fontsize=8.5, va="top",
                    color="#333333")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig_quant(pred, truth, show_p, show_t, metrics, name, mass0_show, max_ped,
              horizon, sec_per_step, exit_names, out_path, plt, walk_note=""):
    """三联:逐格密度散点@horizon + 逐出口累计疏散 + 场内人数守恒曲线。

    (a) 用全部 episode(pred/truth);(b)(c) 只用展示 episode(show_p/show_t,
    第 0 轴长度 1)。
    """
    h = horizon
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    # (a) 散点(该布局全部 episode 合并)
    wm2 = truth["walk"] > 0
    pt = pred["dens"][:, h][wm2]
    tt = truth["dens"][:, h][wm2]
    ok = np.isfinite(pt)
    pt, tt = pt[ok], tt[ok]
    if len(pt) > 20000:
        idx = np.random.default_rng(0).choice(len(pt), 20000, replace=False)
        pt, tt = pt[idx], tt[idx]
    ax = axes[0]
    ax.scatter(tt, pt, s=3, alpha=0.15, color="#2166ac", edgecolors="none")
    lim = max(0.5, float(np.percentile(tt, 99.5)) if len(tt) else 1.0)
    ax.plot([0, lim], [0, lim], "k--", lw=1)
    r2 = metrics["dens_r2"].get(h, float("nan"))
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("真值密度 / ped/m²"); ax.set_ylabel("预测密度 / ped/m²")
    ax.set_title(f"逐格密度 @t={h * sec_per_step:.0f}s,R²={r2:.3f}")
    # (b) 逐出口累计疏散(展示 episode)
    ax = axes[1]
    ts = np.arange(h + 1) * sec_per_step
    ev_t = show_t["exits"][0, :, :, EX_EVAC] * max_ped       # (H+1, E)
    ev_p = np.cumsum(show_p["exits"][0, :, :, 1], axis=0)
    for e in range(ev_t.shape[1]):
        c = plt.get_cmap("tab10")(e % 10)
        ax.plot(ts, ev_t[:, e], color=c, lw=1.8, label=str(exit_names[e]))
        ax.plot(ts, ev_p[:, e], color=c, lw=1.4, ls="--")
    ax.set_ylabel("累计疏散人数")
    ax.set_title("逐出口累计疏散(展示 episode,实=真 虚=预测)")
    # 图例只留出口名一项并挪到轴下方:9 出口 × 真/虚 18 项画在轴内会盖住
    # 前 30 s 曲线(2026-09-25 视觉评审);本面板不设 xlabel(单位由左右两
    # 面板标明),图例直接让出轴下方第一行
    ax.legend(fontsize=6.5, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.10))
    # (c) 场内人数守恒(展示 episode)
    ax = axes[2]
    remain_t = mass0_show - ev_t.sum(axis=1)
    remain_p = mass0_show - ev_p.sum(axis=1)
    field_p = field_mass(show_p["dens"], show_t["walk"], show_t["gp"]["cell"])[0]
    resid_show = (abs(field_p[h] + ev_p.sum(axis=1)[h] - mass0_show)
                  / max(mass0_show, 1.0) * 100)
    ax.plot(ts, remain_t, color="black", lw=2, label="真值(出口守恒)")
    ax.plot(ts, remain_p, color="#d73027", lw=1.6, ls="--", label="预测(出口守恒)")
    ax.plot(ts, field_p, color="#fc8d59", lw=1.4, ls=":", label="预测场内质量(密度场)")
    ax.set_xlabel("t / s"); ax.set_ylabel("场内人数")
    ax.set_title(f"场内人数(初始 {mass0_show:.0f} 人)\n该条 h{h} 残差 "
                 f"{resid_show:.1f}%,布局中位 {metrics['mass_resid_med']:.1f}%",
                 fontsize=10)
    ax.legend(fontsize=8)
    fig.suptitle(f"预测 vs 真值定量对比:{name}", fontsize=12)
    _note(axes[0], "(a) 该布局全部 episode 的逐格合并;(b)(c) 为演化拼图同一条展示 "
                   "episode。疏散真值=各出口 evac_frac×定员;预测=逐窗口吞吐累计。"
                   + walk_note,
          y=-0.48)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig_summary(all_metrics, names, horizon, out_path, plt):
    """逐布局指标汇总(每布局一组柱;不按布局平均 —— 布局间难度不同)。"""
    lys = list(all_metrics.keys())
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.0), constrained_layout=True)
    x = np.arange(len(lys)); w = 0.27
    hs = sorted({h for m in all_metrics.values() for h in m["dens_r2"]})
    for j, hh in enumerate(hs):
        axes[0].bar(x + (j - (len(hs) - 1) / 2) * w,
                    [all_metrics[l]["dens_r2"].get(hh, np.nan) for l in lys],
                    w, label=f"h={hh}({hh * 6}s)")
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_title("密度场 R²(逐格合并)"); axes[0].legend(fontsize=8)
    if any(m["speed_r2"] for m in all_metrics.values()):
        axes[1].bar(x, [all_metrics[l]["speed_r2"].get(horizon, np.nan) for l in lys],
                    0.5, color="#7570b3")
        axes[1].axhline(0, color="k", lw=0.8)
        axes[1].set_title(f"速度场 R²@h{horizon}(占用格)")
    else:
        axes[1].text(0.5, 0.5, "速度场未训练(kin_recon 关)",
                     ha="center", va="center", transform=axes[1].transAxes)
        axes[1].set_axis_off()
    axes[2].bar(x, [all_metrics[l]["evac_corr"] for l in lys], 0.5,
                color="#1b9e77")
    axes[2].axhline(0.5, color="k", lw=0.8, ls="--")
    axes[2].set_title(f"疏散人数相关 @h{horizon}(虚线 0.5 参考)")
    axes[2].set_ylim(-0.1, 1.0)
    axes[3].bar(x - w / 2, [all_metrics[l]["evac_rel_dev_med"] for l in lys], w,
                label="疏散人数偏差中位%")
    axes[3].bar(x + w / 2, [all_metrics[l]["mass_resid_med"] for l in lys], w,
                label="守恒残差中位%")
    axes[3].set_title("绝对校准(中位 %)"); axes[3].legend(fontsize=8)
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8)
    fig.suptitle("逐布局指标(开环滚动,全部 episode)", fontsize=12)
    _note(axes[0], "对照基准:R²<0 = 不如猜均值。布局间不平均:难度不同,逐布局报。",
          y=-0.28)
    fig.savefig(out_path)
    plt.close(fig)


# ------------------------------------------------------------------ main
def _match_ids(rows_xz, json_items):
    """cells_exits/signs 的 (x,z) -> 布局 JSON id(最近邻,不假设顺序一致)。"""
    names = []
    for x, z in np.asarray(rows_xz, float):
        d = [(float(it["pos"][0]) - x) ** 2 + (float(it["pos"][1]) - z) ** 2
             for it in json_items]
        names.append(str(json_items[int(np.argmin(d))]["id"]) if json_items
                     else f"?{len(names)}")
    return names


def _take_show(d, i):
    """取第 i 条 episode 的子 dict(第 0 轴是 episode 的数组才切)。"""
    n = None
    for v in d.values():
        if isinstance(v, np.ndarray) and v.ndim >= 1:
            n = v.shape[0]
            break
    return {k: (v[i:i + 1] if isinstance(v, np.ndarray) and v.shape[:1] == (n,)
                else v) for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", default="runs/v4final/wm_s0/cell_wm.pt")
    ap.add_argument("--npz", default="runs/v3cal/data_L_geom.npz")
    ap.add_argument("--layouts-dir", default="runs/v3cal/layouts")
    ap.add_argument("--horizon", type=int, default=9)
    ap.add_argument("--frames", default="0,3,6,9")
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--dens-fb", choices=["teacher", "closed", "none"],
                    default="teacher",
                    help="dens_feedback 模型的 prev_dens 口径:teacher=真值上窗"
                         "(与训练一致,默认)/closed=自身预测/none=不喂(旧模型)")
    ap.add_argument("--walk-min", type=float, default=0.0,
                    help="展示与场级指标的可通行比例下限:如 0.8 则障碍块覆盖"
                         "格子留白(仓库口径,AGENTS.md 坑4);0=只掩 "
                         "walkable==0,与旧行为逐位一致")
    ap.add_argument("--out", default="runs/figs_evolution")
    ap.add_argument("--seen", action="store_true",
                    help="数据是训练格时加上:图题标'训练时见过'(默认标留出格)")
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _setup(plt)

    os.makedirs(a.out, exist_ok=True)
    frames = [int(x) for x in a.frames.split(",")]
    assert max(frames) <= a.horizon, "frames 超出 horizon"
    wm = load_cell_wm(a.wm)
    max_ped = float(getattr(wm, "max_ped", torch.tensor(1000.0)))
    sec = float(getattr(wm, "window_s", torch.tensor(6.0)))
    # k=1:只要 length>=2 的 episode 全保留(L_geom 全长 21),T_use 不被截短
    data = load_cells_data(a.npz, k=1)
    assert data["T_use"] > a.horizon, f"T_use={data['T_use']} 不够 horizon={a.horizon}"
    names_of = _layout_names(data)
    all_metrics = {}
    for li in sorted({int(data["layout_idx"][i]) for i in data["sel"]}):
        name = names_of[li].replace(".json", "")
        rows = [r for r in range(len(data["sel"]))
                if int(data["layout_idx"][data["sel"][r]]) == li]
        layout = json.load(open(os.path.join(a.layouts_dir, names_of[li])))
        print(f"[{name}] {len(rows)} episodes, rollout h=0..{a.horizon}", flush=True)
        pred = rollout_rows(wm, data, rows, a.horizon, a.chunk, a.dens_fb)
        truth = truth_rows(data, rows, a.horizon)
        # 低可通行格子(障碍块覆盖区)在场图/散点/场级指标统一置 NaN 留白;
        # 模型输入图不含此掩码(只改展示口径,不动节点集)
        if a.walk_min > 0.0:
            wm_disp = truth["walk"] > a.walk_min
            for f in (pred["dens"], truth["dens"]):
                f[:, :] = np.where(wm_disp[:, None, :, :], f, np.nan)
            print(f"  [walk-min {a.walk_min}: 本布局 "
                  f"{int((truth['walk'][0] <= a.walk_min).sum())} 格留白]",
                  flush=True)
        m = layout_metrics(pred, truth, a.horizon, max_ped)
        all_metrics[name] = m
        sp = f"  speed R² {m['speed_r2']}" if m["speed_r2"] else ""
        print(f"  dens R² {m['dens_r2']}  dens RMSE {m['dens_rmse']}{sp}"
              f"  evac corr {m['evac_corr']:.3f}  疏散偏差中位 {m['evac_rel_dev_med']:.1f}%"
              f"  守恒残差中位 {m['mass_resid_med']:.1f}%", flush=True)

        fig_plan(layout, truth["gp"], name, os.path.join(a.out, f"plan_{name}.png"),
                 plt, subtitle="(训练格,模型训练时见过)" if a.seen
                 else "(留出格,训练时未见)")
        # 展示 episode:初始人数取该布局中位(确定性规则,避开极端条)
        mass0 = field_mass(truth["dens"], truth["walk"], truth["gp"]["cell"])[:, 0]
        show_i = int(np.argsort(mass0)[len(mass0) // 2])
        show_p, show_t = _take_show(pred, show_i), _take_show(truth, show_i)
        chans = (("dens", "speed") if np.isfinite(show_p["speed"]).any()
                 else ("dens",))
        for ch in chans:
            fig_evolution(show_p, show_t, ch, frames, layout, name, sec,
                          os.path.join(a.out, f"evolution_{ch}_{name}.png"), plt,
                          seen=a.seen,
                          fb_note=("[prev_dens 口径:teacher(真值上窗)]"
                                   if a.dens_fb == "teacher" else
                                   "[prev_dens 口径:closed(自身预测)]")
                          if getattr(wm, "dens_feedback", False) else "",
                          walk_note=(f"[可通行比例≤{a.walk_min:.2f} 的格子留白"
                                     f"(含障碍块覆盖区)]")
                          if a.walk_min > 0.0 else "")
        exit_names = _match_ids(truth["exits"][0, 0, :, EX_X:EX_Z + 1],
                                layout.get("exits", []))
        fig_quant(pred, truth, show_p, show_t, m, name, float(mass0[show_i]),
                  max_ped, a.horizon, sec, exit_names,
                  os.path.join(a.out, f"quant_{name}.png"), plt,
                  walk_note=(f"(密度口径:可通行比例≤{a.walk_min:.2f} 的格子"
                             f"已剔除)" if a.walk_min > 0.0 else ""))
    fig_summary(all_metrics, [k.replace("layout_", "") for k in all_metrics],
                a.horizon, os.path.join(a.out, "summary_by_layout.png"), plt)
    json.dump(all_metrics, open(os.path.join(a.out, "summary_by_layout.json"), "w"),
              indent=2, ensure_ascii=False)
    print("->", os.path.join(a.out, "summary_by_layout.json"))


if __name__ == "__main__":
    main()
