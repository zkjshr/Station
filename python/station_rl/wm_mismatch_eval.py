#!/usr/bin/env python3
"""C19:条件错配消融(零重训,2026-09-24)。

目的:直接检验"布局图条件在模型内做功"——把状态与条件错配
(z 来自布局 A 的 t0 真值编码,ctx 链完全来自布局 B 的 episode),
开环滚 9 步,对 A 的真值疏散排序。若模型真在读图,错配后排序塌向随机;
若只是记住训练族,错配应无影响。

协议与 wm_evac_ranking_audit 同式(wm_compliance_eval --max-steps 9),
唯一差别:ctx 链换供体 episode(轮转指定异布局供体)。
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from station_rl.cell_world_model import build_batch, load_cell_wm
from station_rl.train_cell_wm import (DEFAULT_K, _CellsView, _spearman,
                                      _spearman_within, load_cells_data)
from station_rl.wm_compliance_eval import truth_evac


@torch.no_grad()
def evac_pred_mismatch(wm, view, data, r: int, donor: int, T: int,
                       max_ped: float) -> float:
    """z 来自 episode r,ctx 链完全来自 donor 的 cells0+动作。"""
    cells_z = view(r, 0)
    cells_ctx = view(donor, 0)
    sb, _ = build_batch([cells_z], [data["actions"][r, 0]])
    z = wm.encode_state(sb)
    cum = 0.0
    for t in range(T):
        sb_t, cb_t = build_batch([cells_ctx], [data["actions"][donor, t]])
        c, h = wm.encode_ctx(cb_t)
        z, _, _, _ = wm.step(z, c)
        ep = wm.decode_exits(z, h, cb_t)
        em = np.asarray(cb_t["exit_mask"], np.float32)
        cum += float((ep[..., 1].detach().numpy() * em).sum()) * max_ped
    return cum


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ckpts = dict(kv.split("=", 1) for kv in a.ckpts.split(","))
    t0 = time.time()
    data = load_cells_data(a.npz, k=DEFAULT_K)
    view = _CellsView(data)
    max_ped = float(data["meta"].get("config", {}).get("max_pedestrians", 1000.0))
    n = len(data["sel"])
    lay = np.array([int(data["layout_idx"][data["sel"][r]]) for r in range(n)])
    # 供体:轮转指向下一个不同布局的首 episode
    first_of = {}
    for r in range(n):
        first_of.setdefault(int(lay[r]), r)
    lays_sorted = sorted(first_of)
    donor_of = {}
    for i, L in enumerate(lays_sorted):
        donor_of[L] = first_of[lays_sorted[(i + 1) % len(lays_sorted)]]

    truths = np.array([truth_evac(view, r, 9, max_ped) for r in range(n)])
    rng = np.random.default_rng(0)

    def _perm(pred, truth, rho):
        cnt = 0
        for _ in range(a.n_perm):
            tt = rng.permutation(truth)
            rp = np.argsort(np.argsort(pred))
            rt = np.argsort(np.argsort(tt))
            r2 = np.corrcoef(rp, rt)[0, 1]
            if abs(r2) >= abs(rho):
                cnt += 1
        return (cnt + 1) / (a.n_perm + 1)

    seeds = {}
    for name, path in ckpts.items():
        wm = load_cell_wm(path)
        preds = np.array([evac_pred_mismatch(wm, view, data, r,
                                             donor_of[int(lay[r])], 9, max_ped)
                          for r in range(n)])
        rp = np.argsort(np.argsort(preds))
        rt = np.argsort(np.argsort(truths))
        rho = float(np.corrcoef(rp, rt)[0, 1])
        rho_lay = _spearman_within(preds, truths, lay)
        bias = float((preds.mean() - truths.mean()) / max(truths.mean(), 1e-9) * 100)
        seeds[name] = {"rho_all": rho, "rho_p_perm": _perm(preds, truths, rho),
                       "rho_layout": rho_lay, "bias_pct": bias,
                       "pred_mean": float(preds.mean()),
                       "truth_mean": float(truths.mean())}
        print(f"[{name}] mismatch rho_all={rho:.3f} (p={seeds[name]['rho_p_perm']:.3f}) "
              f"bias={bias:+.1f}%", flush=True)
        del wm
    out = {"date": "2026-09-24", "todo": "C19 条件错配消融",
           "design": "z 来自布局 A 的 t0 编码,ctx 链(布局+动作)完全来自异布局供体"
                     "(轮转首 episode);滚动 9 步;对 A 的真值疏散排序。"
                     "读图则塌向随机;记训练族则无影响。",
           "baseline_matched": "rho_all 0.616-0.723(rho_lgeom_audit_2026-09-21.json)",
           "seeds": seeds, "runtime_s": time.time() - t0}
    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(f"[done] -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
