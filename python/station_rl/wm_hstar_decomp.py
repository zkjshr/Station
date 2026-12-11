#!/usr/bin/env python3
"""H* 失败模式分解探针（路线 A，2026-09-02）。

reward 通道（原 H* 测法）:
  rolled —— 闭门滚动链（cumulative_metrics 同款）
  truth  —— 每步喂**真值** encode(z_h)（奖励头的信息上界）
exit 通道（B2,2026-09-02 加）:
  同一批窗口/同一 t0 下,用 decode_exits 读逐出口吞吐,累积 = 预测累积疏散量,
  真值 = episode_exit_throughput 的窗口累计。判据与 reward 同款:
  α_h = max(0.25, 2×出口累积量噪声下界),阈值 α_h × Var(真值累积)。
  口径与 F12/F13-b 训练对齐:decode(z_t) ↔ 第 t 步的出口列。

判据忠实性回归:ra08_s0 训练格 reward rolled h=1 cum_mse 应 ≈0.00635。

用法:
  python3 -m station_rl.wm_hstar_decomp --wm runs/rooms_v1/ra08_s0/cell_wm.pt \
      --npz runs/rooms_v1/data_all.npz --out runs/rooms_v1/hstar_decomp_ra08_s0.json
"""
import argparse
import json

import numpy as np
import torch

from station_rl.cell_state import EXIT_THR_COL
from station_rl.cell_world_model import load_cell_wm
from station_rl.train_cell_wm import (_CellsView, data_noise_floor,
                                      episode_exit_throughput, load_cells_data,
                                      make_batch, noise_floor)


@torch.no_grad()
def decompose(wm, data, k, n_windows=4, seed=0):
    nf, ngroups = data_noise_floor(data, k)
    a_h = np.where(np.isfinite(nf), np.maximum(0.25, 2.0 * nf), 0.25)
    # exit 通道的噪声下界:全场吞吐累计量,同一 noise_floor 算法、同 groups。
    thr_total = None
    nf_e = np.full(k, np.nan)
    has_exit = bool(getattr(wm, "exit_head", False))
    if has_exit:
        thr_total = episode_exit_throughput(data)        # [N, T] 归一单位
        nf_e, _ = noise_floor(np.cumsum(thr_total[:, :k], axis=1),
                              data["groups"]) if "groups" in data else \
            (np.full(k, np.nan), 0)
    a_e = np.where(np.isfinite(nf_e), np.maximum(0.25, 2.0 * nf_e), 0.25)
    rng = np.random.default_rng(seed)
    view = _CellsView(data)
    N = len(data["sel"])
    conds = ("rolled", "truth")
    cum_p = {c: [[] for _ in range(k)] for c in conds}
    step_p = {c: [[] for _ in range(k)] for c in conds}
    true_cum = [[] for _ in range(k)]
    true_step = [[] for _ in range(k)]
    cum_e = {c: [[] for _ in range(k)] for c in conds} if has_exit else None
    true_cum_e = [[] for _ in range(k)] if has_exit else None
    for _ in range(n_windows):
        rows = np.arange(N)
        t0 = int(rng.integers(0, max(1, data["T_use"] - k)))
        batch = make_batch(view, data, rows, t0, k,
                           geo=getattr(wm, "geo_feat", False))
        # rolled 链:从 z_t0 闭门滚
        z = wm.encode_state(batch["steps"][0][0])
        cp_r = torch.zeros(len(rows))
        cp_e = torch.zeros(len(rows)) if has_exit else None
        for h in range(k):
            c, h_ctx = wm.encode_ctx(batch["steps"][h][1])
            z, r, _, _ = wm.step(z, c)
            cp_r = cp_r + r
            cum_p["rolled"][h].append(cp_r.clone())
            step_p["rolled"][h].append(r.clone())
            if has_exit:
                em = torch.as_tensor(batch["steps"][h][1]["exit_mask"])
                pred_e = wm.decode_exits(z, h_ctx, batch["steps"][h][1])
                thr_p = (pred_e[..., 1] * em).sum(-1)      # [B] 全场吞吐
                cp_e = cp_e + thr_p
                cum_e["rolled"][h].append(cp_e.clone())
        # truth 链:每步真值 z,奖励头的信息上界
        cp_t = torch.zeros(len(rows))
        cp_et = torch.zeros(len(rows)) if has_exit else None
        for h in range(k):
            z_t = wm.encode_state(batch["steps"][h][0])
            c, h_ctx = wm.encode_ctx(batch["steps"][h][1])
            _, r_t, _, _ = wm.step(z_t, c)
            cp_t = cp_t + r_t
            cum_p["truth"][h].append(cp_t.clone())
            step_p["truth"][h].append(r_t.clone())
            if has_exit:
                em = torch.as_tensor(batch["steps"][h][1]["exit_mask"])
                pred_e = wm.decode_exits(z_t, h_ctx, batch["steps"][h][1])
                cp_et = cp_et + (pred_e[..., 1] * em).sum(-1)
                cum_e["truth"][h].append(cp_et.clone())
        ct = torch.zeros(len(rows))
        ct_e = torch.zeros(len(rows)) if has_exit else None
        for h in range(k):
            ct = ct + batch["rewards"][:, h]
            true_cum[h].append(ct.clone())
            true_step[h].append(batch["rewards"][:, h].clone())
            if has_exit:
                # 与训练同口径:状态 t+1 对应的出口增量(全场和)
                ct_e = ct_e + torch.as_tensor(
                    thr_total[rows, t0 + h + 1], dtype=torch.float32)
                true_cum_e[h].append(ct_e.clone())
    per_h = []
    for h in range(k):
        t = torch.cat(true_cum[h])
        var = float(t.var())
        thr = float(a_h[h]) * max(var, 1e-12)
        row = {"h": h + 1, "alpha": float(a_h[h]),
               "noise_floor": float(nf[h]) if np.isfinite(nf[h]) else None,
               "cum_var": var, "threshold": thr}
        for c in conds:
            p = torch.cat(cum_p[c][h])
            mse = float(((p - t) ** 2).mean())
            sp = torch.cat(step_p[c][h])
            st = torch.cat(true_step[h])
            row[c] = {"cum_mse": mse, "ok": mse < thr,
                      "cum_r2": 1.0 - mse / max(var, 1e-12),
                      "step_mse": float(((sp - st) ** 2).mean()),
                      "step_r2": 1.0 - float(((sp - st) ** 2).mean())
                      / max(float(st.var()), 1e-12)}
        per_h.append(row)
    h_star = {}
    for c in conds:
        hs = 0
        for h in range(k):
            if per_h[h][c]["ok"] and hs == h:
                hs = h + 1
        h_star[c] = hs
    out = {"k": k, "n_windows": n_windows, "noise_groups": int(ngroups),
           "h_star": h_star, "per_h": per_h}
    if has_exit:
        lay = np.asarray([int(data["layout_idx"][int(i)])
                          for i in data["sel"]])
        lay_all = np.tile(lay, n_windows)
        out["final_pairs"] = {
            "h": k,
            "rolled": torch.cat(cum_e["rolled"][-1]).tolist(),
            "truth": torch.cat(cum_e["truth"][-1]).tolist(),
            "true": torch.cat(true_cum_e[-1]).tolist(),
            "layout": [int(x) for x in lay_all],
        }

        def _rank(x):
            r = np.empty(len(x))
            r[np.argsort(x, kind="stable")] = np.arange(len(x))
            return r

        def _spearman(p, t):
            rp, rt = _rank(np.asarray(p)), _rank(np.asarray(t))
            sp, st = rp - rp.mean(), rt - rt.mean()
            d = float((sp * st).sum())
            n = float(np.sqrt((sp ** 2).sum() * (st ** 2).sum()))
            return d / max(n, 1e-12)

        def _spearman_within(p, t):
            vals = []
            for g in np.unique(lay_all):
                m = lay_all == g
                if m.sum() >= 8:
                    vals.append(_spearman(np.asarray(p)[m],
                                          np.asarray(t)[m]))
            return float(np.mean(vals)) if vals else float("nan")

        per_h_e = []
        for h in range(k):
            t = torch.cat(true_cum_e[h])
            var = float(t.var())
            thr = float(a_e[h]) * max(var, 1e-12)
            row = {"h": h + 1, "alpha": float(a_e[h]),
                   "noise_floor": float(nf_e[h]) if np.isfinite(nf_e[h]) else None,
                   "cum_var": var, "threshold": thr}
            for c in conds:
                p = torch.cat(cum_e[c][h])
                mse = float(((p - t) ** 2).mean())
                row[c] = {"cum_mse": mse, "ok": mse < thr,
                          "cum_r2": 1.0 - mse / max(var, 1e-12),
                          "rho_all": _spearman(p.numpy(), t.numpy()),
                          "rho_layout": _spearman_within(p.numpy(),
                                                         t.numpy())}
            per_h_e.append(row)
        h_star_e = {}
        for c in conds:
            hs = 0
            for h in range(k):
                if per_h_e[h][c]["ok"] and hs == h:
                    hs = h + 1
            h_star_e[c] = hs
        out["h_star_exit"] = h_star_e
        out["per_h_exit"] = per_h_e
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--windows", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    wm = load_cell_wm(a.wm)
    data = load_cells_data(a.npz, k=a.k)
    print("episodes=%d T_use=%d cell=%s"
          % (len(data["sel"]), data["T_use"], data["cell"]))
    rep = decompose(wm, data, a.k, n_windows=a.windows, seed=a.seed)
    print("H*(reward) rolled=%d/%d  truth=%d/%d"
          % (rep["h_star"]["rolled"], a.k, rep["h_star"]["truth"], a.k))
    print(" h | α·Var(阈) | rolled cum_mse R² ok | truth cum_mse R² ok | 复利占比")
    for row in rep["per_h"]:
        r, t = row["rolled"], row["truth"]
        comp = ((r["cum_mse"] - t["cum_mse"]) / max(r["cum_mse"], 1e-12))
        print(" %2d | %.5f | %.5f %+.2f %s | %.5f %+.2f %s | %+.0f%%"
              % (row["h"], row["threshold"], r["cum_mse"], r["cum_r2"],
                 "ok" if r["ok"] else "FAIL", t["cum_mse"], t["cum_r2"],
                 "ok" if t["ok"] else "FAIL", 100.0 * comp))
    if "h_star_exit" in rep:
        print("H*(exit)   rolled=%d/%d  truth=%d/%d"
              % (rep["h_star_exit"]["rolled"], a.k,
                 rep["h_star_exit"]["truth"], a.k))
        print(" h | α_e·Var(阈) nf_e | rolled cum_mse R² ρ全/ρ布局 ok | truth cum_mse R² ρ全/ρ布局 ok")
        for row in rep["per_h_exit"]:
            r, t = row["rolled"], row["truth"]
            nf_e = row["noise_floor"]
            print(" %2d | %.4f %s | %.4f %+.2f %.2f/%.2f %s | %.4f %+.2f %.2f/%.2f %s"
                  % (row["h"], row["threshold"],
                     "%.3f" % nf_e if nf_e is not None else "n/a",
                     r["cum_mse"], r["cum_r2"], r["rho_all"], r["rho_layout"],
                     "ok" if r["ok"] else "FAIL",
                     t["cum_mse"], t["cum_r2"], t["rho_all"], t["rho_layout"],
                     "ok" if t["ok"] else "FAIL"))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1)
        print("写入 %s" % a.out)


if __name__ == "__main__":
    main()
