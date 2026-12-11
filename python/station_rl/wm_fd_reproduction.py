"""WM 复现基本图探针(ch3 P4 验收项,2026-08-22)。

问题:世界模型**自己预测**的场是否满足与仿真器同一条密度–速度关系?
这是「态势规律」验收的核心 —— 仿真器的 FD 已对标 Weidmann/Zhang(handoff §1.1),
但 WM 预测场的 FD 从未测过。

口径(全部四臂一致,只做臂间比较;绝对对标在仿真器侧已完成):
- 样本 = (ρ, v) 逐格逐预测步,ρ>0.05 人/m² 的占用格(空格速度未定义)
- **必须用滚动 z**:decode 是按「当前 z→当前场」训的,拿真值 z 解码只是重建
  不是动力学 —— 那会虚高 FD 复现质量(goal 命令明文禁止 teacher forcing)
- 在线分箱(累加 count/Σρ/Σv/Σv²),内存与样本数无关
- truth/persist 臂从节点列取值,roll/frozen 从解码取值,采样格子完全相同

臂:
  truth  : t0+h 的真实节点列(目标)
  roll   : 滚动 z 解码的 (ρ, speed)
  frozen : 冻住 z0 解码
  persist: t0 的真实节点列(无模型基线)
"""
from __future__ import annotations

import argparse
import gc
import json

import numpy as np
import torch

from station_rl.cell_state import DENS_COL, KIN_COLS, _DENSITY_NORM, _SPEED_NORM
from station_rl.cell_world_model import build_batch, load_cell_wm
from station_rl.fundamental_diagram import _grid_shape, verdict, weidmann_speed
from station_rl.train_cell_wm import DEFAULT_K, _CellsView, load_cells_data

CHUNK = 32
ARMS = ("truth", "roll", "frozen", "Ok", "persist")
RHO_MIN = 0.05          # 人/m²,占用门限(归一化后 0.01)


def _edges():
    return [0.2, 0.4, 0.6, 0.9, 1.3, 1.8, 2.5, 3.5, 5.0]


class BinAcc:
    """在线分箱:count / Σρ / Σv / Σv²。"""

    def __init__(self, edges):
        self.edges = np.asarray(edges, np.float64)
        self.n = np.zeros(len(edges) - 1, np.int64)
        self.srho = np.zeros(len(self.n))
        self.sv = np.zeros(len(self.n))
        self.svv = np.zeros(len(self.n))

    def add(self, rho: np.ndarray, v: np.ndarray):
        m = rho > RHO_MIN
        if not m.any():
            return
        r, vv = rho[m].astype(np.float64), v[m].astype(np.float64)
        idx = np.digitize(r, self.edges) - 1
        ok = (idx >= 0) & (idx < len(self.n))
        idx, r, vv = idx[ok], r[ok], vv[ok]
        np.add.at(self.n, idx, 1)
        np.add.at(self.srho, idx, r)
        np.add.at(self.sv, idx, vv)
        np.add.at(self.svv, idx, vv * vv)

    def rows(self) -> list[dict]:
        out = []
        for i in range(len(self.n)):
            if self.n[i] < 20:            # 与 fundamental_diagram 同门限
                continue
            rho = self.srho[i] / self.n[i]
            v = self.sv[i] / self.n[i]
            out.append({"lo": float(self.edges[i]), "hi": float(self.edges[i + 1]),
                        "n": int(self.n[i]), "rho": float(rho), "v": float(v),
                        "v_std": float(np.sqrt(max(
                            self.svv[i] / self.n[i] - v * v, 0.0))),
                        "q": float(rho * v),
                        "v_weid": float(weidmann_speed(rho))})
        return out


class BandErr:
    """分段保真度:按**真值密度**分箱(臂间可比),累计预测误差一二阶矩。

    bin 由真值 ρ 决定 —— 四个臂用同一把尺子分箱,带内误差才可臂间比较;
    分箱若按各自预测的 ρ,坏模型的箱都不在同一地方,比较失去意义。
    """

    def __init__(self, edges):
        self.edges = np.asarray(edges, np.float64)
        nb = len(self.edges) - 1
        self.n = np.zeros(nb, np.int64)
        self.se = {"dens": np.zeros(nb), "speed": np.zeros(nb)}
        self.ts = {"dens": np.zeros(nb), "speed": np.zeros(nb)}
        self.tss = {"dens": np.zeros(nb), "speed": np.zeros(nb)}

    def add(self, rho_true, dens_true, dens_pred, v_true, v_pred):
        m = (rho_true > RHO_MIN) & np.isfinite(dens_pred) & np.isfinite(v_pred)
        if not m.any():
            return
        idx = np.digitize(rho_true[m].astype(np.float64), self.edges) - 1
        ok = (idx >= 0) & (idx < len(self.n))
        pairs = {"dens": (dens_true[m][ok], dens_pred[m][ok]),
                 "speed": (v_true[m][ok], v_pred[m][ok])}
        idx = idx[ok]
        np.add.at(self.n, idx, 1)
        for key, (t, p) in pairs.items():
            t = t.astype(np.float64)
            p = p.astype(np.float64)
            np.add.at(self.se[key], idx, (p - t) ** 2)
            np.add.at(self.ts[key], idx, t)
            np.add.at(self.tss[key], idx, t * t)

    def rows(self, global_var: dict | None = None) -> list[dict]:
        out = []
        for i in range(len(self.n)):
            if self.n[i] < 20:
                continue
            row = {"lo": float(self.edges[i]), "hi": float(self.edges[i + 1]),
                   "n": int(self.n[i])}
            for key in ("dens", "speed"):
                mse = self.se[key][i] / self.n[i]
                mu = self.ts[key][i] / self.n[i]
                var = max(self.tss[key][i] / self.n[i] - mu * mu, 1e-12)
                row["%s_nmse" % key] = float(mse / var)   # 箱内口径(遗留,
                # 分箱按真值密度切,箱内方差被抽干 -> 数值虚高,仅臂间可比)
                if global_var and key in global_var:
                    row["%s_gnmse" % key] = float(mse / global_var[key])
            out.append(row)
        return out

    def global_variance(self) -> dict:
        """全箱合并的目标方差 —— '优于猜均值'的正确分母。"""
        out = {}
        for key in ("dens", "speed"):
            n = float(self.n.sum())
            if n < 2:
                continue
            mu = self.ts[key].sum() / n
            out[key] = max(self.tss[key].sum() / n - mu * mu, 1e-12)
        return out


@torch.no_grad()
def run_fd(wm, npz_path: str, k: int, horizon: int, t0_stride: int = 3,
           max_rows: int = 0) -> dict:
    if not getattr(wm, "dens_recon", False):
        raise SystemExit("ckpt 没有 --dens-recon 头")
    if not getattr(wm, "kin_recon", False):
        raise SystemExit("ckpt 没有 --kin-recon 头(F15):FD 复现需要速度场解码")
    d = load_cells_data(npz_path, k=k)
    if max_rows > 0:
        d["sel"] = d["sel"][:max_rows]
    view = _CellsView(d)
    T, N = d["T_use"], len(d["sel"])
    geo = bool(getattr(wm, "geo_feat", False))
    t0_list = list(range(max(1, T - horizon - 1)))

    edges = _edges()
    acc = {a: BinAcc(edges) for a in ARMS}
    band = {a: BandErr(edges) for a in ("roll", "frozen", "Ok", "persist")}
    # 口径修正(2026-08-23, seed0 实测教训):必须对齐 fundamental_diagram 的采样
    # 口径 —— 排除出口邻域 6 m(排队格 = 高ρ+零速,不排除的话连 persist 臂都会
    # 被拉偏到 40%),且只取「每格 ≥ min_count 人」的占用格(按真值 ρ)。truth/
    # roll/frozen 用 t0+h 的真值掩码,persist 用 t0 的真值掩码 —— 各臂只在自己
    # 声称的时点上采样,掩码内臂间仍严格可比。
    door_exclude_m = 6.0
    min_count = 5.0

    def _far_nodes(r):
        c0 = view(r, 0)
        g = c0["grid"]
        nz, nx = _grid_shape(c0)
        ex = np.asarray(c0["exits"], np.float64)[:, :2]
        iz, ix = np.divmod(np.arange(nz * nx), nx)
        cx = g["ox"] + (ix + 0.5) * g["cell"]
        cz = g["oz"] + (iz + 0.5) * g["cell"]
        far = (np.min(np.hypot(cx[:, None] - ex[None, :, 0],
                               cz[:, None] - ex[None, :, 1]), 1)
               >= door_exclude_m if len(ex) else np.ones(nz * nx, bool))
        keep = np.asarray(c0["walkable"], np.float64).ravel() > 0.0
        area = float(g["cell"]) ** 2
        return far[keep], area

    for i0 in range(0, N, CHUNK):
        rows = list(range(i0, min(i0 + CHUNK, N)))
        far_raw = [_far_nodes(r)[0] for r in rows]
        AREA = np.array([_far_nodes(r)[1] for r in rows])       # [B]
        RHO_ABS = min_count / AREA                                # [B] 占用门限
        Z, C, HN, RHO_T, V_T, CM = {}, {}, {}, {}, {}, {}
        for t in range(T):
            sb, cb = build_batch([view(r, t) for r in rows],
                                 [d["actions"][r, t] for r in rows], geo=geo)
            Z[t] = wm.encode_state(sb)
            C[t], HN[t] = wm.encode_ctx(cb)
            nodes = torch.as_tensor(sb["nodes"]).numpy()
            RHO_T[t] = nodes[:, :, DENS_COL] * _DENSITY_NORM
            V_T[t] = nodes[:, :, KIN_COLS[0]] * _SPEED_NORM
            CM[t] = np.asarray(sb["cell_mask"], np.float32)
        # collate 把每样本节点零填充到批内最大 N —— FAR 也要同样填充,
        # 且填充位必须为 False(不是本样本的格子)。
        n_pad = CM[0].shape[1]
        FAR = np.zeros((len(rows), n_pad), bool)
        for b, fr in enumerate(far_raw):
            FAR[b, :len(fr)] = fr

        for t0 in t0_list[::t0_stride]:
            z_roll = Z[t0]
            z_fro = Z[t0].clone()
            for h in range(1, horizon + 1):
                tt = t0 + h
                if tt >= T:
                    break
                z_roll, _, _, _ = wm.step(z_roll, C[tt - 1])
                cm = CM[tt] > 0
                rho_r = wm.decode_density(z_roll, HN[tt],
                                          None).numpy() * _DENSITY_NORM
                v_r = (wm.decode_kinematics(z_roll, HN[tt],
                                            None).numpy()[..., 0]
                       * _SPEED_NORM)
                rho_f = wm.decode_density(z_fro, HN[tt],
                                          None).numpy() * _DENSITY_NORM
                v_f = (wm.decode_kinematics(z_fro, HN[tt],
                                            None).numpy()[..., 0]
                       * _SPEED_NORM)
                for b in range(len(rows)):
                    m_t = cm[b] & FAR[b] & (RHO_T[tt][b] >= RHO_ABS[b])
                    m_p = cm[b] & FAR[b] & (RHO_T[t0][b] >= RHO_ABS[b])
                    # Ok 臂:tt 的**真值 z** 直接解码 —— 解码器天花板。
                    # 归因逻辑(与 wm_dyn_probe 的 Rk/D1k/Ok 同构):
                    #   Ok 好 + roll 差  -> 瓶颈在滚动(分布错配)
                    #   Ok 也差          -> 瓶颈在解码器(F15 容量/目标)
                    rho_o = wm.decode_density(Z[tt], HN[tt],
                                              None).numpy() * _DENSITY_NORM
                    v_o = (wm.decode_kinematics(Z[tt], HN[tt],
                                                None).numpy()[..., 0]
                           * _SPEED_NORM)
                    acc["roll"].add(rho_r[b][m_t], v_r[b][m_t])
                    acc["frozen"].add(rho_f[b][m_t], v_f[b][m_t])
                    acc["Ok"].add(rho_o[b][m_t], v_o[b][m_t])
                    acc["truth"].add(RHO_T[tt][b][m_t], V_T[tt][b][m_t])
                    acc["persist"].add(RHO_T[t0][b][m_p], V_T[t0][b][m_p])
                    rt, vt = RHO_T[tt][b][m_t], V_T[tt][b][m_t]
                    band["roll"].add(rt, rt, rho_r[b][m_t], vt, v_r[b][m_t])
                    band["frozen"].add(rt, rt, rho_f[b][m_t], vt, v_f[b][m_t])
                    band["Ok"].add(rt, rt, rho_o[b][m_t], vt, v_o[b][m_t])
                    band["persist"].add(rt, rt, RHO_T[t0][b][m_t], vt,
                                        V_T[t0][b][m_t])
        del Z, C, HN, RHO_T, V_T, CM, FAR, AREA
        gc.collect()

    out = {}
    for a in ARMS:
        rws = acc[a].rows()
        v = verdict(rws, rho_hi_sampled=(max((x["hi"] for x in rws),
                                             default=None) if rws else None))
        if len(rws) >= 3:
            rr = np.array([[x["rho"], x["v"]] for x in rws])
            ra = np.argsort(np.argsort(rr[:, 0]))     # 秩变换 -> Spearman
            rb = np.argsort(np.argsort(rr[:, 1]))
            v["rho_v_rankcorr"] = float(np.corrcoef(ra, rb)[0, 1])
        else:
            v["rho_v_rankcorr"] = float("nan")
        v["mean_abs_dev_vs_weid"] = float(np.mean(
            [abs(x["v"] - x["v_weid"]) / max(x["v_weid"], 1e-6) for x in rws])
        ) if rws else float("nan")
        out[a] = {"rows": rws, "verdict": v}
    gv = band["roll"].global_variance()
    out["band_global_var"] = gv
    out["band_fidelity"] = {a: band[a].rows(gv)
                            for a in ("roll", "frozen", "Ok", "persist")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", required=True)
    ap.add_argument("--npz", required=True, action="append", metavar="TAG=PATH")
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--t0-stride", type=int, default=3)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    wm = load_cell_wm(a.wm)
    wm.eval()
    res = {}
    for spec in a.npz:
        tag, path = spec.split("=", 1)
        print("[WM 复现基本图] %s" % tag, flush=True)
        r = run_fd(wm, path, a.k, a.horizon, a.t0_stride, a.max_rows)
        res[tag] = r
        for arm in ARMS:
            rr = r[arm]["rows"]
            v = r[arm]["verdict"]
            print("  %s: %d 个箱, ρ–v 秩相关 %.3f, 与 Weidmann 平均偏差 %.1f%%"
                  % (arm, len(rr), v.get("rho_v_rankcorr", float("nan")),
                     100.0 * v.get("mean_abs_dev_vs_weid", float("nan"))),
                  flush=True)
            for x in rr:
                print("    ρ∈[%.1f,%.1f) n=%-7d ρ̄=%.2f v̄=%.2f (weid %.2f) q=%.2f"
                      % (x["lo"], x["hi"], x["n"], x["rho"], x["v"],
                         x["v_weid"], x["q"]))
        for arm in ("roll", "frozen", "Ok", "persist"):
            bb = r["band_fidelity"][arm]
            if bb:
                print("  分段保真[%s]: " % arm + "  ".join(
                    "ρ∈[%.1f,%.1f) nmse_d=%.3f nmse_v=%.3f"
                    % (x["lo"], x["hi"], x["dens_nmse"], x["speed_nmse"])
                    for x in bb), flush=True)
    if a.out:
        json.dump({"wm": a.wm, "horizon": a.horizon, "cells": res},
                  open(a.out, "w"), indent=1, ensure_ascii=False)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
