#!/usr/bin/env python3
"""G10 D1 聚合 + D2 集成:读 d1_physical_rerank.json,按实验组给 5-seed 带宽、
物理 vs value 配对 CI,以及 rank-average / score-average 集成排序指标。

只读 + 纯计算,不重训、不启动 Godot。
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import numpy as np

SCORES = ["value", "roll", "thr", "queue", "combo"]
TRUTHS = ["reward120", "evac"]


def avg_ranks(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(-x, kind="mergesort")
    ranks = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return ranks


def rank_metrics(score_by_id, truth_by_id, k=3):
    ids = sorted(score_by_id)
    ra = avg_ranks([score_by_id[i] for i in ids])
    rb = avg_ranks([truth_by_id[i] for i in ids])
    sp = float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 0 and rb.std() > 0 else float("nan")
    pred = [i for _, i in sorted(zip([score_by_id[i] for i in ids], ids), reverse=True)[:k]]
    true = [i for _, i in sorted(zip([truth_by_id[i] for i in ids], ids), reverse=True)[:k]]
    # 稳定排序取 topk
    pred = [ids[j] for j in np.argsort(-np.array([score_by_id[i] for i in ids]), kind="mergesort")[:k]]
    true = [ids[j] for j in np.argsort(-np.array([truth_by_id[i] for i in ids]), kind="mergesort")[:k]]
    return {"spearman": sp, "rank1": pred[0] == true[0], "overlap": len(set(pred) & set(true)) / k,
            "pred_topk": pred, "true_topk": true}


def zscore(x):
    x = np.asarray(x, float)
    sd = x.std(ddof=0)
    return (x - x.mean()) / sd if sd > 1e-12 else np.zeros_like(x)


def paired_ci(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    m = float(d.mean())
    if n < 2:
        return {"diff_mean": m, "ci_lo": None, "ci_hi": None, "n": n}
    se = float(d.std(ddof=1) / np.sqrt(n))
    tcrit = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}[n]
    return {"diff_mean": m, "ci_lo": m - tcrit * se, "ci_hi": m + tcrit * se, "se": se, "n": n}


def group_of(tag):
    if tag.startswith("r04_steps1000"):
        return "r04_steps1000"
    if tag.startswith("r04_steps4000"):
        return "r04_steps4000"
    if tag.startswith("r05_div14"):
        return "r05_div14"
    if tag.startswith("r06_cf0"):
        return "r06_cf0"
    if tag.startswith("r06_cf1"):
        return "r06_cf1"
    return "other"


def score_field(score):
    return {"value": "score_value", "roll": "score_roll", "thr": "score_thr",
            "queue": "score_queue", "combo": "score_combo"}[score]


def truth_field(t):
    return "r120" if t == "reward120" else "evac"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d1", required=True)
    ap.add_argument("--out-d1", required=True)
    ap.add_argument("--out-d2", required=True)
    a = ap.parse_args()
    d = json.load(open(a.d1))
    truth = d["truth"]
    per = d["per_ckpt"]

    groups = {}
    for tag, rec in per.items():
        if "error" in rec:
            continue
        groups.setdefault(group_of(tag), []).append(tag)

    # ---- D1: 逐 ckpt 指标 + 组内 5-seed 带宽 + 物理 vs value 配对 CI ----
    d1 = {"groups": {}, "truth_rank1": {t: max(truth, key=lambda i: truth[i][truth_field(t)])
                                        for t in TRUTHS}}
    for g, tags in sorted(groups.items()):
        gres = {"n_seeds": len(tags), "tags": tags, "per_score": {}}
        for s in SCORES:
            gres["per_score"][s] = {t: {"spearman": [], "overlap": [], "rank1": []} for t in TRUTHS}
        for tag in tags:
            cand = per[tag]["candidates"]
            for s in SCORES:
                sc = {c["id"]: c[score_field(s)] for c in cand}
                for t in TRUTHS:
                    tv = {i: truth[i][truth_field(t)] for i in sc}
                    m = rank_metrics(sc, tv)
                    gres["per_score"][s][t]["spearman"].append(m["spearman"])
                    gres["per_score"][s][t]["overlap"].append(m["overlap"])
                    gres["per_score"][s][t]["rank1"].append(bool(m["rank1"]))
        # 汇总带宽 + 配对 CI(物理分数 overlap/spearman vs value)
        for s in SCORES:
            for t in TRUTHS:
                b = gres["per_score"][s][t]
                b["spearman_mean"] = float(np.nanmean(b["spearman"]))
                b["spearman_sd"] = float(np.nanstd(b["spearman"], ddof=1)) if len(b["spearman"]) > 1 else 0.0
                b["overlap_mean"] = float(np.mean(b["overlap"]))
                b["overlap_sd"] = float(np.std(b["overlap"], ddof=1)) if len(b["overlap"]) > 1 else 0.0
                b["rank1_frac"] = float(np.mean(b["rank1"]))
        # 配对 CI: 每个物理分数 vs value(同 seed 同真值)
        gres["paired_vs_value"] = {}
        for s in ["roll", "thr", "queue", "combo"]:
            gres["paired_vs_value"][s] = {}
            for t in TRUTHS:
                gres["paired_vs_value"][s][t] = {
                    "overlap_diff": paired_ci(gres["per_score"][s][t]["overlap"],
                                              gres["per_score"]["value"][t]["overlap"]),
                    "spearman_diff": paired_ci(gres["per_score"][s][t]["spearman"],
                                               gres["per_score"]["value"][t]["spearman"])}
        d1["groups"][g] = gres
    Path(a.out_d1).parent.mkdir(parents=True, exist_ok=True)
    json.dump(d1, open(a.out_d1, "w"), indent=1, ensure_ascii=False)

    # ---- D2: 集成(rank-average / score-average) ----
    d2 = {"groups": {}}
    for g, tags in sorted(groups.items()):
        cand_ids = [c["id"] for c in per[tags[0]]["candidates"]]
        ens = {"n_seeds": len(tags), "tags": tags, "methods": {}}
        for s in SCORES:
            # 每 seed 每候选的 rank 与 z 分数
            rank_mat = np.zeros((len(tags), len(cand_ids)))
            z_mat = np.zeros((len(tags), len(cand_ids)))
            for ri, tag in enumerate(tags):
                cand = per[tag]["candidates"]
                vals = np.array([next(c[score_field(s)] for c in cand if c["id"] == cid)
                                 for cid in cand_ids])
                rank_mat[ri] = avg_ranks(vals)            # 1=最好
                z_mat[ri] = zscore(vals)
            for method, combined in [("rank_avg", rank_mat.mean(0)),   # 越小越好
                                     ("score_avg", z_mat.mean(0))]:    # 越大越好
                sc = {cid: (-combined[ci] if method == "rank_avg" else combined[ci])
                      for ci, cid in enumerate(cand_ids)}
                key = f"{s}__{method}"
                ens["methods"][key] = {t: rank_metrics(sc, {i: truth[i][truth_field(t)] for i in sc})
                                       for t in TRUTHS}
        d2["groups"][g] = ens
    Path(a.out_d2).parent.mkdir(parents=True, exist_ok=True)
    json.dump(d2, open(a.out_d2, "w"), indent=1, ensure_ascii=False)

    # ---- 打印摘要 ----
    print("=== D1 5-seed 均值 (vs reward120): overlap_mean / spearman_mean / rank1_frac ===")
    for g, gres in sorted(d1["groups"].items()):
        print(f"\n[{g}] n={gres['n_seeds']}  true rank1(reward)={d1['truth_rank1']['reward120']}")
        for s in SCORES:
            b = gres["per_score"][s]["reward120"]
            print(f"  {s:6s} ov={b['overlap_mean']:.2f}±{b['overlap_sd']:.2f} "
                  f"sp={b['spearman_mean']:.2f}±{b['spearman_sd']:.2f} r1={b['rank1_frac']:.2f}")
        print("  配对差(物理-value) overlap CI / spearman CI:")
        for s in ["thr", "queue", "combo", "roll"]:
            pv = gres["paired_vs_value"][s]["reward120"]
            od, sd_ = pv["overlap_diff"], pv["spearman_diff"]
            print(f"  {s:6s} ov Δ={od['diff_mean']:+.2f}[{od['ci_lo']:+.2f},{od['ci_hi']:+.2f}] "
                  f"sp Δ={sd_['diff_mean']:+.2f}[{sd_['ci_lo']:+.2f},{sd_['ci_hi']:+.2f}]")

    print("\n=== D2 集成 (vs reward120): overlap / spearman / rank1 ===")
    for g, ens in sorted(d2["groups"].items()):
        print(f"\n[{g}] n={ens['n_seeds']}")
        for key in ["value__rank_avg", "value__score_avg", "thr__rank_avg", "thr__score_avg",
                    "combo__rank_avg", "combo__score_avg", "queue__score_avg", "roll__score_avg"]:
            m = ens["methods"][key]["reward120"]
            print(f"  {key:18s} ov={m['overlap']:.2f} sp={m['spearman']:.2f} r1={m['rank1']} "
                  f"top3={[x[:5] for x in m['pred_topk']]}")


if __name__ == "__main__":
    main()
