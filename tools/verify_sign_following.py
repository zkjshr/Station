#!/usr/bin/env python3
"""ch3 采集数据机制验证:agent 是否真的跟随标志牌。

判据(全部从 npz 直接可算,不依赖仿真器):
1. 牌→出口指派占比 w_e 与实际出口 evac 占比 s_e 的逐出口相关性 —— 跟随则正相关
2. 臂对比:conc@(集中指派) vs random(均匀) —— 同布局配对,top 出口实际份额应显著更高
3. episode 完整性:Σthroughput ≈ 该布局人数预算(没人凭空消失)
4. compgrid 服从率梯度:c0.4/c0.6/c0.8/c1.0 的疏散总量/时长应单调(低服从→更差)
"""
import numpy as np
import json, sys

THR_COL = 5  # cells_exits: [x, z, width, queue_frac, evac_frac, throughput]

def load(p):
    return np.load(p, allow_pickle=True)

def episode_stats(d, ep):
    T = int(d["length"][ep])
    a = d["actions"][ep, :T, :]           # (T, 12) int
    ex = d["cells_exits"][ep, :T]         # (T, 16, 6)
    thr = ex[:, :, THR_COL].astype(np.float64)   # (T, 16)
    valid_exit = ex[0, :, 2] > 0          # width>0
    ne = int(valid_exit.sum())
    a_valid = a[:, :][(a >= 0) & (a < ne)]
    w = np.bincount(a_valid, minlength=ne).astype(np.float64)
    w /= max(w.sum(), 1.0)
    s = thr[:, :ne].sum(axis=0)
    s /= max(s.sum(), 1e-9)
    # 相关性(对全零或单元素防御)
    corr = float(np.corrcoef(w, s)[0, 1]) if ne >= 2 and w.sum() > 0 and s.sum() > 0 else float("nan")
    top_s = float(s.max())
    total = float(thr[:, :ne].sum())
    return dict(T=T, ne=ne, corr=corr, top_s=top_s, total=total, s=s, w=w)

def main():
    print("=" * 70)
    print("[1] wm_grid/data_train.npz —— 跟随相关性 + 臂对比")
    print("=" * 70)
    d = load("runs/ch3_current/wm_grid/data_train.npz")
    arms = d["arm_per_episode"]; layouts = d["layout_file_per_episode"]
    n = len(d["length"])
    by_arm = {}
    for ep in range(n):
        st = episode_stats(d, ep)
        by_arm.setdefault(arms[ep], []).append((layouts[ep], st))
    print(f"episodes={n}")
    for arm, rows in sorted(by_arm.items()):
        corrs = [r[1]["corr"] for r in rows]
        tops = [r[1]["top_s"] for r in rows]
        tots = [r[1]["total"] for r in rows]
        print(f"{arm:16s} n={len(rows):4d}  corr(w,s)={np.nanmean(corrs):+.3f}  "
              f"top_exit_share={np.mean(tops):.3f}  evac_total={np.mean(tots):7.1f}")

    # 配对:conc@ vs random 同布局
    print("\n-- 同布局配对 conc vs random(top_exit_share) --")
    rnd = {l: s["top_s"] for l, s in by_arm.get("random", [])}
    for arm in ("conc@4", "conc@6", "conc@8", "conc@2"):
        rows = by_arm.get(arm, [])
        pairs = [(s["top_s"], rnd[l]) for l, s in rows if l in rnd]
        if pairs:
            c = np.mean([p[0] for p in pairs]); r = np.mean([p[1] for p in pairs])
            print(f"{arm:8s} 配对 {len(pairs):3d} 组: {arm}={c:.3f} vs random={r:.3f}  Δ={c-r:+.3f}")

    print("\n" + "=" * 70)
    print("[2] compgrid 四率档 —— 服从率梯度有效性")
    print("=" * 70)
    agg = {}
    for rate in ("c0.4", "c0.6", "c0.8", "c1.0"):
        d2 = load(f"runs/ch3_current/compgrid/{rate}/data_eval_only.npz")
        arms2 = d2["arm_per_episode"]; comp = d2["compliance_per_episode"]
        rg = d2["replica_group_per_episode"]
        res = {}
        for ep in range(len(d2["length"])):
            st = episode_stats(d2, ep)
            res.setdefault(arms2[ep], []).append(st)
        print(f"{rate}: compliance 列值={np.unique(comp)} episodes={len(d2['length'])}")
        for arm, rows in sorted(res.items()):
            print(f"   {arm:14s} n={len(rows):3d}  T={np.mean([r['T'] for r in rows]):6.1f}  "
                  f"evac={np.mean([r['total'] for r in rows]):7.1f}  "
                  f"corr={np.nanmean([r['corr'] for r in rows]):+.3f}")
        agg[rate] = {a: dict(T=np.mean([r["T"] for r in rs]),
                             evac=np.mean([r["total"] for r in rs]))
                     for a, rs in res.items()}
    print("\n-- 梯度(c0.4 -> c1.0 应单调改善 sign 依赖臂的疏散) --")
    for arm in agg["c1.0"]:
        line = f"{arm:14s}"
        for rate in ("c0.4", "c0.6", "c0.8", "c1.0"):
            v = agg[rate].get(arm)
            line += f"  {rate}: T={v['T']:6.1f} evac={v['evac']:7.1f}" if v else f"  {rate}: -"
        print(line)

if __name__ == "__main__":
    main()
