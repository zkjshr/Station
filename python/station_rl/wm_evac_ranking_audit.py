#!/usr/bin/env python3
"""C13 审计:L_geom 疏散排序 Spearman ρ 重算与落盘(2026-09-21)。

起因:大纲待办 C13 —— v4final 带宽表"疏散排序 ρ 0.63-0.73"无产物 json
(make_figures.py:289 为硬编码人工值);WM 代码并存 rho_all(160 条全混合)
与 rho_layout(布局内宏平均)两口径,粒度未落盘。SFPE 侧 ρ=0.008 为 160 条
episode 全混合(sfpe_baseline.py,archive v3cal/eval/sfpe_h9.json "n":160)。
两侧口径必须对齐才可比。

协议(与原数字产出方逐式一致):wm_compliance_eval.py --max-steps 9 同式 ——
  逐 episode 从 t=0 真值编码,ctx 固定 cells0 + 逐步真实动作,滚 9 步;
  预测 = 逐步出口头吞吐累计 × max_ped;真值 = 真值吞吐列前 9 步求和 × max_ped。
  h9 = 9 宏步 × 6 s = 54 s。原带宽数字即此协议产物(paper-readiness:64-72)。

注意(2026-09-21 审计发现):wm_field_evolution.layout_metrics 的疏散真值用
evac_frac 累计列,与本协议的吞吐求和口径不同(逐布局均值差约 14%),两套数字
不可混用。本审计锚定原带宽的产出协议。

每个种子输出:rho_all(160 条全混合,与 SFPE 对齐)+ rho_layout(布局内
宏平均,逐布局 n=32)+ 置换检验 p + pooled 均值偏差,并与已发表带宽
(+5.2/+195.6/+83.0/+23.8/+47.9;0.63/0.73/0.68/0.69/0.72)并列做复现校验。

用法(须在 a90b47a 工作树的 python/ 下运行;现行代码特征维度 28 与该 ckpt
的 17 不兼容——2026-09-16 加了 compliance 列且 MAX_EXITS 6→16):
  python3 -m station_rl.wm_evac_ranking_audit \
      --ckpts s0=...pt,s1=...pt,s2=...pt,s3=...pt,s4=...pt \
      --npz <data_L_geom.npz> --out <rho_lgeom_audit.json>
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from station_rl.cell_world_model import load_cell_wm
from station_rl.train_cell_wm import (DEFAULT_K, _CellsView, _spearman,
                                      _spearman_within, load_cells_data)
from station_rl.wm_compliance_eval import evac_pred, truth_evac

# 已发表带宽(paper-readiness 64-72 行 / 里程碑 README),用于复现校验
PUBLISHED_BIAS = {"s0": 5.2, "s1": 195.6, "s2": 83.0, "s3": 23.8, "s4": 47.9}
PUBLISHED_RHO = {"s0": 0.63, "s1": 0.73, "s2": 0.68, "s3": 0.69, "s4": 0.72}

H9_STEPS = 9  # 9 宏步 × 6 s = 54 s


def _perm_pvalue(pred: np.ndarray, truth: np.ndarray, rho: float,
                 n_perm: int = 10000, seed: int = 0) -> float:
    """双侧置换检验:打乱 truth 标签后的 |ρ| 超过实测值的比例。"""
    rng = np.random.default_rng(seed)
    n = len(truth)
    rp = np.empty(n)
    rp[np.argsort(pred, kind="stable")] = np.arange(n)
    rp = rp - rp.mean()
    denom_p = float(np.sqrt((rp ** 2).sum()))
    cnt = 0
    for _ in range(n_perm):
        tt = rng.permutation(truth)
        rt = np.empty(n)
        rt[np.argsort(tt, kind="stable")] = np.arange(n)
        rt = rt - rt.mean()
        r = float((rp * rt).sum()
                  / max(denom_p * float(np.sqrt((rt ** 2).sum())), 1e-12))
        if abs(r) >= abs(rho):
            cnt += 1
    return (cnt + 1) / (n_perm + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True,
                    help="逗号分隔 name=path,如 s0=...pt,s1=...pt")
    ap.add_argument("--npz", required=True)
    ap.add_argument("--steps", type=int, default=H9_STEPS,
                    help="滚动宏步数(=wm_compliance_eval --max-steps),默认 9")
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ckpts = dict(kv.split("=", 1) for kv in a.ckpts.split(","))
    t0 = time.time()
    data = load_cells_data(a.npz, k=DEFAULT_K)
    view = _CellsView(data)
    max_ped = float(data["meta"].get("config", {}).get("max_pedestrians",
                                                       1000.0))
    n_ep = len(data["sel"])
    lay = np.array([int(data["layout_idx"][data["sel"][r]])
                    for r in range(n_ep)])
    print(f"[data] {n_ep} episodes, T_use={data['T_use']}, "
          f"layouts={sorted(set(lay.tolist()))}, max_ped={max_ped}",
          flush=True)

    # 真值与 ckpt 无关,只算一次
    truths = np.array([truth_evac(view, r, a.steps, max_ped)
                       for r in range(n_ep)])
    print(f"[truth] mean={truths.mean():.1f} (published 66)", flush=True)

    seeds_out = {}
    for name, path in ckpts.items():
        sidx = int(name.lstrip("s")) if name.lstrip("s").isdigit() else 0
        wm = load_cell_wm(path)
        preds = np.array([evac_pred(wm, view, data, r, a.steps, max_ped)
                          for r in range(n_ep)])
        rho_all = _spearman(preds, truths)
        rho_layout = _spearman_within(preds, truths, lay)
        per_layout = {}
        for li in sorted(set(lay.tolist())):
            m = lay == li
            rho_l = _spearman(preds[m], truths[m])
            per_layout[f"layout_idx_{li}"] = {
                "n": int(m.sum()),
                "rho": rho_l,
                "p_perm": _perm_pvalue(preds[m], truths[m], rho_l,
                                       a.n_perm, seed=1000 * sidx + li),
                "pred_mean": float(preds[m].mean()),
                "truth_mean": float(truths[m].mean()),
            }
        bias = float((preds.mean() - truths.mean())
                     / max(truths.mean(), 1e-9) * 100)
        seeds_out[name] = {
            "n_episodes": int(n_ep),
            "rho_all_160mixed": rho_all,
            "rho_all_p_perm": _perm_pvalue(preds, truths, rho_all,
                                           a.n_perm, seed=1000 * sidx + 99),
            "rho_layout_macroavg": rho_layout,
            "per_layout": per_layout,
            "bias_pct_mean_pooled": bias,
            "pred_mean": float(preds.mean()),
            "truth_mean": float(truths.mean()),
            "published_bias_pct": PUBLISHED_BIAS.get(name),
            "published_rho": PUBLISHED_RHO.get(name),
            "repro_check": {
                "bias_pp_err": (abs(bias - PUBLISHED_BIAS[name])
                                if name in PUBLISHED_BIAS else None),
                "rho_err": (abs(rho_all - PUBLISHED_RHO[name])
                            if name in PUBLISHED_RHO else None),
            },
        }
        print(f"[{name}] rho_all={rho_all:.3f} rho_layout={rho_layout:.3f} "
              f"bias={bias:+.1f}% pred={preds.mean():.1f} "
              f"(published rho {PUBLISHED_RHO.get(name)}, "
              f"bias {PUBLISHED_BIAS.get(name)}%)", flush=True)
        del wm

    rhos_all = [seeds_out[s]["rho_all_160mixed"] for s in sorted(seeds_out)]
    rhos_lay = [seeds_out[s]["rho_layout_macroavg"] for s in sorted(seeds_out)]
    out = {
        "date": "2026-09-21",
        "todo": "C13",
        "npz": a.npz,
        "steps": a.steps,
        "seconds": a.steps * 6,
        "protocol": "wm_compliance_eval --max-steps 9 同式:t=0 真值编码,"
                    "ctx 固定 cells0 + 逐步真实动作;预测=出口头吞吐逐步累计"
                    "×max_ped;真值=吞吐列前 9 步求和×max_ped。h9=54 s。",
        "granularity": {
            "rho_all_160mixed": "160 条 episode 全混合排序(跨布局混排,"
                                "与 SFPE 侧 sfpe_baseline.py 口径一致)",
            "rho_layout_macroavg": "布局内 Spearman(逐布局 n=32)的 5 布局宏平均,"
                                   "同 train_cell_wm._spearman_within",
        },
        "caliber_warning": "wm_field_evolution.layout_metrics 的疏散真值用 "
                           "evac_frac 累计列,与本协议吞吐求和口径不同"
                           "(逐布局均值差约 14%),不可混用",
        "published_band_source": "make_figures.py:289 硬编码 / paper-readiness 表"
                                 "(本无产物 json,本次落盘即为补洞)",
        "seeds": seeds_out,
        "band": {
            "rho_all_160mixed": {"min": float(np.min(rhos_all)),
                                 "median": float(np.median(rhos_all)),
                                 "max": float(np.max(rhos_all)),
                                 "all_positive": bool(np.all(np.array(rhos_all) > 0))},
            "rho_layout_macroavg": {"min": float(np.min(rhos_lay)),
                                    "median": float(np.median(rhos_lay)),
                                    "max": float(np.max(rhos_lay)),
                                    "all_positive": bool(np.all(np.array(rhos_lay) > 0))},
        },
        "runtime_s": time.time() - t0,
    }
    with open(a.out, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"[done] -> {a.out}  ({time.time()-t0:.0f}s)", flush=True)
    print(f"[band] rho_all {min(rhos_all):.3f}-{max(rhos_all):.3f} "
          f"median {np.median(rhos_all):.3f}; rho_layout {min(rhos_lay):.3f}-"
          f"{max(rhos_lay):.3f} median {np.median(rhos_lay):.3f}", flush=True)


if __name__ == "__main__":
    main()
