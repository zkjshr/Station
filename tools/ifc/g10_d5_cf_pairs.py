#!/usr/bin/env python3
"""G10 D5: 反事实配对审计(零重训),为 cf-rank 有效性判断提供证据。

1. R06 重建训练集:同 (布局,e,副本) 不同臂的配对,复核 t0 栅格逐位一致;
2. 配对内真实累计吞吐差 |Δthr| 分布 —— 多少对接近 0(无信息对);
3. hub 10 候选两两真实吞吐差异,与训练配对差异分布比较 —— hub 差异在
   训练分布内还是外推区。
纯读数,不重训、不启动 Godot。
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))
from station_rl.train_cell_wm import (load_cells_data, build_cf_groups,  # noqa: E402
                                      episode_exit_throughput)
from station_rl.bim_wm_case_eval import DEFAULT_CANDIDATES  # noqa: E402


def pairwise_diffs(vals):
    vals = np.asarray(vals, float)
    out = []
    for i in range(len(vals)):
        for j in range(i + 1, len(vals)):
            out.append(abs(vals[i] - vals[j]))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-npz", required=True)
    ap.add_argument("--hub-micro", required=True,
                    help="90-episode 微观真值 npz(eval_only, 10 臂 x9)")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--reward-scale", type=float, default=9.163860321044922)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    data = load_cells_data(a.train_npz, k=a.k, reward_scale=a.reward_scale)
    groups = build_cf_groups(data)
    ep_thr = episode_exit_throughput(data)     # [N_sel, T] 每宏步全场吞吐
    sel = np.asarray(data["sel"], np.int64)
    raster = data["npz"]["cells_raster"]

    n_groups = len(groups)
    pair_diffs = []
    t0_mismatch = 0
    t0_checked = 0
    per_group = []
    for g in groups:
        diffs_g = []
        for ii in range(len(g)):
            for jj in range(ii + 1, len(g)):
                ra, rb = g[ii], g[jj]
                d = float(ep_thr[ra, :a.k].sum() - ep_thr[rb, :a.k].sum())
                pair_diffs.append(abs(d))
                diffs_g.append(abs(d))
        # t0 一致性(同组前两条 episode 的 t=0 栅格)
        if len(g) >= 2:
            ga, gb = sel[g[0]], sel[g[1]]
            t0_checked += 1
            if not np.allclose(raster[ga, 0], raster[gb, 0], atol=1e-6):
                t0_mismatch += 1
        per_group.append({"size": len(g), "mean_abs_diff": float(np.mean(diffs_g)) if diffs_g else 0.0})
    pair_diffs = np.asarray(pair_diffs)

    # hub 候选吞吐差异(微观真值,每候选 9 ep 均值)
    dh = np.load(a.hub_micro)
    meta = json.load(open(Path(a.hub_micro).with_suffix(".meta.json")))
    maxped = float(meta["config"]["max_pedestrians"])
    arm2id = {"fixed@" + "+".join(str(int(x)) for x in act): cid for cid, act in DEFAULT_CANDIDATES}
    Lh = dh["length"]
    cand_thr = {}
    for i in range(len(Lh)):
        L = int(Lh[i])
        arm = str(dh["arm_per_episode"][i])
        cid = arm2id.get(arm)
        if cid is None:
            continue
        # 前 k 宏步累计全场吞吐(cells_exits 第 5 列 throughput,与训练配对同口径:
        # cf-rank 与 what-if 都用 k=10 宏步=60s,不能用全 episode)
        hk = min(a.k, L)
        thr = float(dh["cells_exits"][i, :hk, :, 5].sum())
        cand_thr.setdefault(cid, []).append(thr)
    cand_mean = {c: float(np.mean(v)) for c, v in cand_thr.items()}
    hub_diffs = pairwise_diffs([cand_mean[c] for c in cand_mean])

    def pct(x):
        return {"median": float(np.median(x)), "mean": float(np.mean(x)),
                "p10": float(np.percentile(x, 10)), "p90": float(np.percentile(x, 90)),
                "max": float(np.max(x)), "n": int(len(x))}

    near_zero = float((pair_diffs < 0.05).mean())
    out = {
        "train_npz": os.path.abspath(a.train_npz),
        "hub_micro": os.path.abspath(a.hub_micro),
        "n_cf_groups": n_groups,
        "t0_checked_groups": t0_checked,
        "t0_mismatch_groups": t0_mismatch,
        "train_pair_abs_thr_diff": pct(pair_diffs),
        "frac_near_zero_pairs_lt0.05": near_zero,
        "hub_pair_abs_thr_diff": pct(hub_diffs),
        "hub_per_candidate_thr": {c: cand_mean[c] for c in sorted(cand_mean, key=lambda c: -cand_mean[c])},
        "hub_over_train_median_ratio": float(np.median(hub_diffs) / max(np.median(pair_diffs), 1e-9)),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)

    print(f"训练 cf 配对: {n_groups} 组, t0 不一致 {t0_mismatch}/{t0_checked}")
    print(f"训练配对 |Δthr|: 中位 {np.median(pair_diffs):.3f} 均值 {np.mean(pair_diffs):.3f} "
          f"p90 {np.percentile(pair_diffs,90):.3f} max {np.max(pair_diffs):.3f}; "
          f"|Δ|<0.05 占比 {near_zero:.2%}")
    print(f"hub 候选 |Δthr|: 中位 {np.median(hub_diffs):.3f} 均值 {np.mean(hub_diffs):.3f} "
          f"p90 {np.percentile(hub_diffs,90):.3f} max {np.max(hub_diffs):.3f}")
    print(f"hub/训练 中位差异比 = {out['hub_over_train_median_ratio']:.1f}x")
    print("hub 候选吞吐排序:", list(out["hub_per_candidate_thr"].keys()))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
