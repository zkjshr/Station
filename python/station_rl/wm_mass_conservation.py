"""质量守恒探针(ch3 P4 验收项,2026-08-22)。

流体类比对态势场模型的硬要求:**场内人数变化 = 边界流出**,即
    mass(t) + cum_out(t) = N   (burst 出生,t0 之后无新人)

比 R² 硬得多的物理一致性判据,且不需要训练就能量任何 ckpt。

臂:
  truth  : 数据本身的恒等式残差 —— **量具校准**。它不为 ~0 说明口径错了
           (比如密度面积换算/吞吐单位),必须先修口径再看模型数字。
  roll   : WM 滚动 z 解码的(质量 + 累计流出)对同一 N 的相对偏差。
  frozen : 冻住 z0 的同款读数(对照:不滚动力学的"守恒"长什么样)。

指标(逐 h,跨 t0 与 episode 平均):
  conserv = |mass_pred + cum_out_pred − N| / N      守恒误差
  mass_err = |mass_pred − mass_true| / N             场内质量误差
  evac_corr: 终点累计流出 vs 真值疏散人数的 Pearson(跨 (episode,t0))
"""
from __future__ import annotations

import argparse
import gc
import json

import numpy as np
import torch

from station_rl.cell_state import DENS_COL, EXIT_THR_COL, _DENSITY_NORM
from station_rl.cell_world_model import build_batch, load_cell_wm
from station_rl.train_cell_wm import DEFAULT_K, _CellsView, load_cells_data

CHUNK = 32
DENSITY_NORM = _DENSITY_NORM


def field_mass(density_norm: np.ndarray, cell_area: float) -> float:
    """归一化密度列(÷5.0)× 格面积 -> 场内人数。纯函数,便于单测。"""
    return float(np.asarray(density_norm, np.float64).sum()
                 * DENSITY_NORM * cell_area)


def conservation_err(mass: float, cum_out: float, n_total: float) -> float:
    """|mass + cum_out − N| / N。纯函数。"""
    return abs(mass + cum_out - n_total) / max(1e-9, n_total)


def _episode_n(mass_true: list[float], cum_true: list[float]) -> float:
    """每 episode 的守恒常数:取各时刻 mass+cum 的中位数(burst 下应为常数)。"""
    vals = [m + c for m, c in zip(mass_true, cum_true)]
    return float(np.median(vals))


@torch.no_grad()
def run_conservation(wm, npz_path: str, k: int, horizon: int,
                     t0_stride: int = 3, max_rows: int = 0) -> dict:
    if not getattr(wm, "dens_recon", False):
        raise SystemExit("ckpt 没有 --dens-recon 头,无法解码密度场")
    if not getattr(wm, "exit_head", False):
        raise SystemExit("ckpt 没有 --exit-head,无法解码边界流出")
    d = load_cells_data(npz_path, k=k)
    if max_rows > 0:
        d["sel"] = d["sel"][:max_rows]        # 干跑量具用,不代表全集
    view = _CellsView(d)
    T, N = d["T_use"], len(d["sel"])
    geo = bool(getattr(wm, "geo_feat", False))
    max_ped = float(d["meta"].get("config", {}).get("max_pedestrians", 1000.0))
    t0_list = list(range(max(1, T - horizon - 1)))

    acc = {a: {h: [] for h in range(1, horizon + 1)}
           for a in ("truth", "roll", "frozen")}
    mass_err = {h: [] for h in range(1, horizon + 1)}
    evac_pairs = {h: [] for h in range(1, horizon + 1)}   # (pred, true)

    for i0 in range(0, N, CHUNK):
        rows = list(range(i0, min(i0 + CHUNK, N)))
        area = float(view(rows[0], 0)["grid"]["cell"]) ** 2
        Z, C, HN, CTXB = {}, {}, {}, {}
        MASS_T, EVAC_T, THR_T = {}, {}, {}
        for t in range(T):
            sb, cb = build_batch([view(r, t) for r in rows],
                                 [d["actions"][r, t] for r in rows], geo=geo)
            Z[t] = wm.encode_state(sb)
            C[t], HN[t] = wm.encode_ctx(cb)
            CTXB[t] = cb
            cm = np.asarray(sb["cell_mask"], np.float32)
            dens = torch.as_tensor(sb["nodes"])[:, :, DENS_COL].numpy()
            MASS_T[t] = np.array([field_mass(dens[b][cm[b] > 0], area)
                                  for b in range(len(rows))])
            ei = np.asarray(cb["exit_idx"])
            em = np.asarray(cb["exit_mask"], np.float32)
            # 真值吞吐必须取**状态图**:ctx 图的动态列(排队/疏散/吞吐)已被清零。
            # collate 是 PyG 拼接式,节点维是全批总和,要用 exit_idx 选行。
            nodes_s = torch.as_tensor(sb["nodes"]).numpy()
            flat = nodes_s.reshape(-1, nodes_s.shape[-1])
            thr_cols = flat[:, EXIT_THR_COL]
            thr = thr_cols[ei.reshape(-1)].reshape(*ei.shape) * em
            THR_T[t] = thr.sum(1) * max_ped                        # 人/窗
        cum0 = np.cumsum(np.stack([THR_T[t] for t in range(T)], 1), 1)
        EVAC_T = cum0                                               # [B,T]

        for t0 in t0_list[::t0_stride]:
            n_eps = [_episode_n(MASS_T_list(MASS_T, b), list(EVAC_T[b]))
                     for b in range(len(rows))]
            z_roll = Z[t0]
            z_fro = Z[t0].clone()
            cum_pred = np.zeros(len(rows))
            cum_fro = np.zeros(len(rows))
            for h in range(1, horizon + 1):
                tt = t0 + h
                if tt >= T:
                    break
                # 整批一起滚/解(HN 是扁平拼接张量,必须配整批 z,不能按样本切)
                z_roll, _, _, _ = wm.step(z_roll, C[tt - 1])
                dp = wm.decode_density(z_roll, HN[tt], None).numpy()
                df = wm.decode_density(z_fro, HN[tt], None).numpy()
                ep = wm.decode_exits(z_roll, HN[tt], CTXB[tt]).numpy()
                ef = wm.decode_exits(z_fro, HN[tt], CTXB[tt]).numpy()
                em = np.asarray(CTXB[tt]["exit_mask"], np.float32)   # [B,E]
                cmask = np.asarray(CTXB[tt]["cell_mask"], np.float32)  # [B,N]
                cum_pred += (ep[..., 1] * em).sum(1) * max_ped
                cum_fro += (ef[..., 1] * em).sum(1) * max_ped
                mass_pred = (dp * cmask).sum(1) * DENSITY_NORM * area
                mass_fro = (df * cmask).sum(1) * DENSITY_NORM * area
                for b in range(len(rows)):
                    cum_true_h = float(EVAC_T[b][tt] - EVAC_T[b][t0])
                    acc["truth"][h].append(conservation_err(
                        float(MASS_T[tt][b]), cum_true_h, n_eps[b]))
                    acc["roll"][h].append(conservation_err(
                        float(mass_pred[b]), float(cum_pred[b]), n_eps[b]))
                    acc["frozen"][h].append(conservation_err(
                        float(mass_fro[b]), float(cum_fro[b]), n_eps[b]))
                    mass_err[h].append(abs(float(mass_pred[b])
                                           - float(MASS_T[tt][b])) / n_eps[b])
                    evac_pairs[h].append((float(cum_pred[b]), cum_true_h))
        del Z, C, HN, CTXB, MASS_T, EVAC_T, THR_T
        gc.collect()

    def _m(v):
        return float(np.mean(v)) if len(v) else float("nan")

    out = {"conserv": {a: {"h%d" % h: _m(acc[a][h])
                           for h in range(1, horizon + 1)}
                       for a in acc},
           "mass_err": {"h%d" % h: _m(mass_err[h])
                        for h in range(1, horizon + 1)},
           "evac_corr": {}}
    for h in range(1, horizon + 1):
        pts = evac_pairs[h]
        if len(pts) >= 3:
            p = np.array([x[0] for x in pts])
            q = np.array([x[1] for x in pts])
            if p.std() > 1e-9 and q.std() > 1e-9:
                out["evac_corr"]["h%d" % h] = float(
                    np.corrcoef(p, q)[0, 1])
    return out


def MASS_T_list(MASS_T: dict, b: int) -> list[float]:
    return [float(MASS_T[t][b]) for t in sorted(MASS_T)]


def _ctx_b(cb: dict, b: int) -> dict:
    """从批 ctx 里抽出单样本的最小 ctx(decode_exits 只用 exit_idx/nodes)。"""
    return {"exit_idx": np.asarray(cb["exit_idx"])[b:b + 1],
            "nodes": torch.as_tensor(cb["nodes"])[b:b + 1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", required=True)
    ap.add_argument("--npz", required=True, action="append", metavar="TAG=PATH")
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--t0-stride", type=int, default=3)
    ap.add_argument("--max-rows", type=int, default=0,
                    help="只取前 N 条 episode(干跑量具用;0=全部)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    wm = load_cell_wm(a.wm)
    wm.eval()
    res = {}
    for spec in a.npz:
        tag, path = spec.split("=", 1)
        print("[质量守恒] %s" % tag, flush=True)
        r = run_conservation(wm, path, a.k, a.horizon, a.t0_stride,
                             a.max_rows)
        res[tag] = r
        hs = (1, 3, 5, 9, 15)
        print("  %-6s %s" % ("h", "  ".join("%8d" % h for h in hs)))
        for arm in ("truth", "roll", "frozen"):
            print("  %-6s %s" % (arm, "  ".join(
                "%8.4f" % r["conserv"][arm].get("h%d" % h, float("nan"))
                for h in hs)), flush=True)
        print("  mass_err %s" % "  ".join(
            "%8.4f" % r["mass_err"].get("h%d" % h, float("nan")) for h in hs))
        print("  evac_corr %s" % "  ".join(
            "%8.3f" % r["evac_corr"].get("h%d" % h, float("nan")) for h in hs),
            flush=True)
    if a.out:
        json.dump({"wm": a.wm, "horizon": a.horizon, "cells": res},
                  open(a.out, "w"), indent=1, ensure_ascii=False)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
