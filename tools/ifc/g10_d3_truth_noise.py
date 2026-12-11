#!/usr/bin/env python3
"""G10 D3: 90-episode 微观真值的排名噪声带宽(bootstrap)。

每候选 9 episode,有放回重采样 >=1000 次,得:
- 每候选 120s reward / 疏散人数均值的 95% CI;
- 真值排名分布(每候选 rank 的 95% 区间、进 Top-3 频率、rank-1 频率);
- Top-3 集合稳定性(最常见集合及频率)。
用于校准 overlap 判据:若第 3-5 名 CI 互相重叠,后续改用"CI 重叠区内视为正确"的宽松口径。
纯 numpy 读 npz,不重训、不启动 Godot。
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
from collections import Counter
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))
from station_rl.bim_wm_case_eval import DEFAULT_CANDIDATES  # noqa: E402


def load_episode_values(micro_npz):
    d = np.load(micro_npz)
    meta = json.load(open(Path(micro_npz).with_suffix(".meta.json")))
    maxped = float(meta["config"]["max_pedestrians"])
    arm2id = {"fixed@" + "+".join(str(int(x)) for x in a): cid for cid, a in DEFAULT_CANDIDATES}
    eps = {}
    for i in range(len(d["length"])):
        L = int(d["length"][i])
        arm = str(d["arm_per_episode"][i])
        cid = arm2id.get(arm)
        if cid is None:
            continue
        r120 = float(d["rewards"][i, :L].sum())
        evac = float(d["cells_exits"][i, L - 1, :3, 4].sum() * maxped)
        eps.setdefault(cid, []).append((r120, evac))
    out = {}
    for cid, vals in eps.items():
        v = np.array(vals)
        out[cid] = {"r120": v[:, 0], "evac": v[:, 1], "n": len(vals)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--micro", required=True)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    eps = load_episode_values(a.micro)
    cids = [cid for cid, _ in DEFAULT_CANDIDATES if cid in eps]
    rng = np.random.default_rng(a.seed)
    B = a.boot

    result = {"n_bootstrap": B, "n_ep_per_candidate": {c: int(eps[c]["n"]) for c in cids},
              "point_estimate": {}, "bootstrap": {}}

    for metric in ["r120", "evac"]:
        samples = {c: eps[c][metric] for c in cids}
        # point estimate
        pe = {c: float(np.mean(samples[c])) for c in cids}
        # bootstrap
        means = np.zeros((B, len(cids)))
        ranks = np.zeros((B, len(cids)), dtype=int)
        top3_sets = []
        rank1_count = Counter()
        top3_count = Counter()
        for b in range(B):
            m = np.array([np.mean(rng.choice(samples[c], size=len(samples[c]), replace=True))
                          for c in cids])
            means[b] = m
            order = np.argsort(-m, kind="mergesort")  # 降序,0=最好
            rk = np.empty(len(cids), dtype=int)
            rk[order] = np.arange(1, len(cids) + 1)
            ranks[b] = rk
            top3 = tuple(sorted(cids[j] for j in order[:3]))
            top3_sets.append(top3)
            rank1_count[cids[order[0]]] += 1
            for j in order[:3]:
                top3_count[cids[j]] += 1
        boot = {}
        for i, c in enumerate(cids):
            boot[c] = {
                "mean": float(np.mean(means[:, i])),
                "ci95_lo": float(np.percentile(means[:, i], 2.5)),
                "ci95_hi": float(np.percentile(means[:, i], 97.5)),
                "rank_p50": float(np.percentile(ranks[:, i], 50)),
                "rank_ci95": [int(np.percentile(ranks[:, i], 2.5)),
                              int(np.percentile(ranks[:, i], 97.5))],
                "prob_rank1": float(rank1_count[c] / B),
                "prob_top3": float(top3_count[c] / B),
            }
        set_freq = [{"top3": list(s), "freq": float(n / B)} for s, n in
                    Counter(top3_sets).most_common(5)]
        result["point_estimate"][metric] = pe
        result["bootstrap"][metric] = {"per_candidate": boot, "top3_sets": set_freq}

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(a.out, "w"), indent=1, ensure_ascii=False)

    # 打印
    for metric in ["r120", "evac"]:
        print(f"\n=== {metric} 真值排名 (point est + bootstrap rank CI) ===")
        pe = result["point_estimate"][metric]
        boot = result["bootstrap"][metric]["per_candidate"]
        for c in sorted(cids, key=lambda x: -pe[x]):
            b = boot[c]
            print(f"  {c:22s} mean={pe[c]:7.1f} CI[{b['ci95_lo']:6.1f},{b['ci95_hi']:6.1f}] "
                  f"rank={b['rank_p50']:.0f}[{b['rank_ci95'][0]},{b['rank_ci95'][1]}] "
                  f"P(rank1)={b['prob_rank1']:.2f} P(top3)={b['prob_top3']:.2f}")
        print("  Top-3 集合频率:")
        for s in result["bootstrap"][metric]["top3_sets"][:4]:
            print(f"    {s['freq']:.3f}  {s['top3']}")
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
