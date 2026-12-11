# python/station_rl/wm_flow_head_arms.py
"""spec 2026-08-15-wm-exit-flow-decoder §11.7:解码头的线性 / 非线性对照。

为什么值得单独跑一轮
------------------
§11.3 的 MLP 头早停总停在 it≈100 / 3000 —— 验证 R² 还没升到位就开始掉,说明它其实
工作在接近岭回归的区域。若非线性赢不过线性,第三章就该直接声明"冻结编码器 +
**线性**解码头足够":更强的主张、更好复现,也不留未经证实的复杂度。

判读阈值在 §11.7 写死,本脚本只负责算,不负责解释:
  最好的非线性臂 相对 H-lin 的**归一**成对差 > max(W_norm, 0.05) 且 CI 不含 0
    -> 保留 MLP
  否则 -> 判定头等价于线性,撤掉 MLP

关键实现约束:各臂必须在**同一批预测**上做成对比较(同 seed、同验证划分),否则
比出来的差异里混着划分噪声。所以这里按 seed 循环、臂在内层,共用同一个 seed。
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

np.seterr(all="ignore")

from station_rl.cell_world_model import load_cell_wm
from station_rl.train_cell_wm import DEFAULT_K
from station_rl.wm_flow_head import (calibrated_persistence, featurize,
                                     paired_bootstrap, predict, r2_rel,
                                     train_head)

#: (名字, hidden, weight_decay)。hidden=0 即单层 Linear。
ARMS = [("H-lin", 0, 1e-4), ("H-mlp", 64, 1e-4),
        ("H-reg", 64, 1e-2), ("H-wide", 128, 1e-2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", required=True)
    ap.add_argument("--train-npz", required=True)
    ap.add_argument("--eval-npz", required=True, metavar="TAG=PATH",
                    help="主门那一格,通常 L_geom=...")
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--z-dim", type=int, default=64)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    tag, path = a.eval_npz.split("=", 1)
    wm = load_cell_wm(a.wm, z_dim=a.z_dim)
    wm.eval()

    def cache_of(t):
        return (os.path.join(a.cache_dir, f"flowfeat_{t}_h{a.horizon}.npz")
                if a.cache_dir else "")

    tr = featurize(wm, a.train_npz, a.k, a.horizon, cache_of("train"))
    ev = featurize(wm, path, a.k, a.horizon, cache_of(tag))
    base = calibrated_persistence(tr, ev)
    var_y = float(np.var(ev["Y"]))
    print("留出集 %s:样本 %d  布局 %d  Var(Y)=%.4f  标定持续性 R²=%.3f"
          % (tag, len(ev["Y"]), len(set(ev["LF"].tolist())), var_y,
             r2_rel(base, ev["Y"])[0]))

    preds = {n: [] for n, _, _ in ARMS}
    rows = {n: [] for n, _, _ in ARMS}
    for s in range(a.seeds):
        print("\n[seed %d]" % s)
        for name, hid, wd in ARMS:
            head, norm = train_head(tr, s, steps=a.steps, hidden=hid,
                                    weight_decay=wd, log_every=0)
            p = predict(head, norm, ev)
            preds[name].append(p)
            r2, rel = r2_rel(p, ev["Y"])
            d, lo, hi = paired_bootstrap(p, base, ev["Y"], ev["LF"], seed=s)
            rows[name].append({"r2": r2, "vs_base_norm": d / var_y})
            print("  %-7s (h=%3d wd=%.0e)  R²=%7.3f  vs 基线归一 %+.3f"
                  % (name, hid, wd, r2, d / var_y))

    print("\n=== 汇总(%s,分配比例 @h=%d) ===" % (tag, a.horizon))
    summ = {}
    for name, hid, wd in ARMS:
        r2s = np.array([r["r2"] for r in rows[name]])
        vb = np.array([r["vs_base_norm"] for r in rows[name]])
        summ[name] = {"hidden": hid, "wd": wd, "r2_mean": float(r2s.mean()),
                      "r2_seeds": r2s.tolist(), "W": float(r2s.max() - r2s.min()),
                      "vs_base_norm_mean": float(vb.mean())}
        print("  %-7s R²=%.3f (W=%.3f)  相对基线归一 %+.3f"
              % (name, r2s.mean(), summ[name]["W"], vb.mean()))

    # --- 非线性 vs 线性:同 seed 成对比较 ---------------------------------
    W_norm = float(np.std([r["vs_base_norm"] for r in rows["H-lin"]]) * 0 +
                   (max(r["vs_base_norm"] for r in rows["H-lin"])
                    - min(r["vs_base_norm"] for r in rows["H-lin"])))
    thr = max(W_norm, 0.05)
    print("\n非线性 vs 线性(同 seed 成对,门槛 max(W_norm=%.3f, 0.05)=%.3f):"
          % (W_norm, thr))
    best, verdicts = None, {}
    for name, _, _ in ARMS:
        if name == "H-lin":
            continue
        ds, cis = [], []
        for s in range(a.seeds):
            d, lo, hi = paired_bootstrap(preds[name][s], preds["H-lin"][s],
                                         ev["Y"], ev["LF"], seed=s)
            ds.append(d / var_y); cis.append([lo / var_y, hi / var_y])
        m = float(np.mean(ds))
        ci_ok = all(lo > 0 for lo, _ in cis)
        verdicts[name] = {"paired_norm_mean": m, "ci_all_positive": bool(ci_ok),
                          "ci": cis}
        print("  %-7s 归一成对差 %+.3f  CI 全部 >0: %-5s  %s"
              % (name, m, ci_ok, "超过门槛" if (m > thr and ci_ok) else "未超"))
        if best is None or m > best[1]:
            best = (name, m, ci_ok)

    keep_mlp = bool(best and best[1] > thr and best[2])
    print("\n最好的非线性臂:%s(%+.3f)  ->  %s"
          % (best[0], best[1],
             "保留 MLP,第三章报非线性头" if keep_mlp else
             "**判定头等价于线性**,第三章改报「冻结编码器 + 线性解码头即可」"))

    # 护栏:任何臂低于 H-lin 减 W_norm 即记为有害
    lin_r2 = summ["H-lin"]["r2_mean"]
    harmful = [n for n in summ if n != "H-lin"
               and summ[n]["r2_mean"] < lin_r2 - W_norm]
    print("护栏:比线性差过 W_norm 的臂 = %s" % (harmful or "无"))

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump({"eval": tag, "var_y": var_y, "arms": summ,
                   "vs_linear": verdicts, "W_norm": W_norm, "threshold": thr,
                   "keep_mlp": keep_mlp, "harmful": harmful},
                  open(a.out, "w"), indent=2, ensure_ascii=False)
        print("->", a.out)


if __name__ == "__main__":
    main()
