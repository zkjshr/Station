#!/usr/bin/env python3
"""G11 D0: 筛查口径裁决(零重训)——四种分数 x {shaped reward, pure evac} 组合表。

只重聚合 G10 已落盘的 d1/d2/d3 JSON(含三个实验组的 d1),不新增任何评估运行、
不启动 Godot。产出:
- 逐 (组, 分数, 口径) 的 Spearman/overlap/rank1 均值表(个体 ckpt);
- 统一从 candidates 数组重算的 rank/score-average 种子集成(方法与
  g10_exp_aggregate 完全一致,并在 G9 五组上与 d2_ensemble.json 对账);
- 每种口径的可辩护上限(个体/集成的最高 overlap 及其归属)、D3 自助法分档带;
- 裁决判据 (a)(b)(c) 的量化字段 + mix 构造口径参考行。

用法(python/ 下):
  python3 ../tools/ifc/g11_d0_metric_referendum.py --out ../iterations/g11/d0_metric_referendum.json
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import numpy as np

SCORES = ["value", "roll", "thr", "queue", "combo"]
SCORE_FIELD = {"value": "score_value", "roll": "score_roll", "thr": "score_thr",
               "queue": "score_queue", "combo": "score_combo"}
CALIBERS = ["reward120", "evac"]

GROUP_PATTERNS = [
    ("r04_steps1000", r"^r04_steps1000_seed"),
    ("r04_steps4000", r"^r04_steps4000_seed"),
    ("r05_div", r"^(?:r05_)?div"),
    ("r06_cf0", r"^cf0_seed"),
    ("r06_cf1", r"^cf1_seed"),
    ("ecap", r"^ecap_seed"),
    ("cfr", r"^cfr_seed"),
    ("cfv", r"^cfv_seed"),
]


def avg_ranks(x):
    """降序名次(1=最大),并列取平均 —— 与 g10_exp_aggregate/rerank 同口径。"""
    x = np.asarray(x, float)
    order = np.argsort(-x, kind="mergesort")
    r = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


def rank_metrics(score_by_id, truth, k=3, zone=None):
    ids = sorted(score_by_id)
    sv = [score_by_id[i] for i in ids]
    tv = [truth[i] for i in ids]
    ra, rb = avg_ranks(sv), avg_ranks(tv)
    sp = (float(np.corrcoef(ra, rb)[0, 1])
          if ra.std() > 0 and rb.std() > 0 else float("nan"))
    pred = [ids[j] for j in np.argsort(-np.asarray(sv), kind="mergesort")[:k]]
    true = [ids[j] for j in np.argsort(-np.asarray(tv), kind="mergesort")[:k]]
    ranks = dict(zip(ids, ra))
    n = len(ids)
    out = {"spearman": sp,
           "overlap": len(set(pred) & set(true)) / k,
           "rank1": bool(pred[0] == true[0]),
           "pred_topk": pred, "true_topk": true, "pred_rank1": pred[0],
           # 差方案(cross_detour/all_north)是否被压进末 3(G10 官方守护)
           "bad_in_bottom3": int(sum(1 for b in ("cross_detour", "all_north")
                                     if ranks.get(b, 0) >= n - 2))}
    if zone:
        out["lenient_overlap"] = len([c for c in pred if c in zone]) / k
    return out


def group_of(tag: str):
    for name, pat in GROUP_PATTERNS:
        if re.match(pat, tag):
            return name
    return None


def collect(d1_paths):
    """同一 (group, tag) 只保留首次出现(G10 各文件的重复评估是同一 ckpt 的
    同一读数,混进种子集成会三倍加权)。"""
    records, truth, seen = {}, None, set()
    for label, path in d1_paths:
        d = json.load(open(path))
        truth = truth or d.get("truth")
        for tag, rec in d["per_ckpt"].items():
            if "error" in rec or "smoke" in tag or not group_of(tag):
                continue
            key = f"{group_of(tag)}/{tag}"
            if key in seen:
                continue
            seen.add(key)
            records[key] = {"group": group_of(tag), "src": path,
                            "metrics": rec["metrics"],
                            "candidates": rec["candidates"]}
    return records, truth


def seed_ensemble(records_by_tag):
    """同组内对每 seed 的候选分数做 rank_avg / score_avg 集成。

    与 g10_exp_aggregate.main 的集成段逐位一致(rank_avg 用 -mean_rank)。"""
    cand_ids = [c["id"] for c in next(iter(records_by_tag.values()))["candidates"]]
    combos = {}
    for score in SCORES:
        sf = SCORE_FIELD[score]
        rmat, zmat = [], []
        for tag in sorted(records_by_tag):
            vals = np.array([next(c[sf] for c in records_by_tag[tag]["candidates"]
                                  if c["id"] == cid) for cid in cand_ids])
            sd = vals.std(ddof=0)
            rmat.append(avg_ranks(vals))
            zmat.append((vals - vals.mean()) / sd if sd > 1e-9 else np.zeros_like(vals))
        rmat, zmat = np.array(rmat), np.array(zmat)
        combos[score] = {"rank_avg": {cid: float(-m) for cid, m in zip(cand_ids, rmat.mean(0))},
                         "score_avg": {cid: float(m) for cid, m in zip(cand_ids, zmat.mean(0))}}
    return combos


def caliber_zones(d3, point_est):
    """每口径的分档带与真值结构(自助法 rank_ci95 重叠 [2,4] 视为并列带成员)。"""
    zones, info = {}, {}
    boot = d3["bootstrap"]
    for cal in ("r120", "evac"):
        band_members, top_stable = [], []
        for cid, b in boot[cal]["per_candidate"].items():
            lo, hi = b["rank_ci95"]
            if hi >= 2 and lo <= 4 and b["rank_p50"] <= 4:
                band_members.append(cid)
        zones[cal] = set(band_members)
        info[cal] = {
            "tie_band_ranks_2_4": sorted(band_members),
            "true_top3_point": [c for c, _ in
                                sorted(point_est[cal].items(), key=lambda kv: -kv[1])[:3]],
            "true_bottom3_point": [c for c, _ in
                                   sorted(point_est[cal].items(), key=lambda kv: kv[1])[:3]],
            "top1_confidence": max(b["prob_rank1"] for b in boot[cal]["per_candidate"].values()),
        }
    return zones, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = Path(a.repo_root)

    srcs = [
        ("g9main", R / "iterations/g10/d1_physical_rerank.json"),
        ("exitcap", R / "iterations/g10/exp_exitcap/d1_exitcap.json"),
        ("cf0ctl", R / "iterations/g10/exp_exitcap/d1_control_cf0.json"),
        ("cftarget", R / "iterations/g10/exp_cftarget/d1_cftarget.json"),
        ("cftarget_cf0", R / "iterations/g10/exp_cftarget/d1_cf0_5.json"),
        ("cftarget_cf1", R / "iterations/g10/exp_cftarget/d1_cf1_5.json"),
        ("cfvalue", R / "iterations/g10/exp_cfvalue/d1_cfvalue.json"),
    ]
    missing = [str(p) for _, p in srcs if not p.exists()]
    records, truth = collect(srcs)
    t_reward = {k: v["r120"] for k, v in truth.items()}
    t_evac = {k: v["evac"] for k, v in truth.items()}
    truths = {"reward120": t_reward, "evac": t_evac}

    d3 = json.load(open(R / "iterations/g10/d3_truth_noise.json"))
    zones, zone_info = caliber_zones(d3, {"r120": t_reward, "evac": t_evac})

    groups = {}
    for key, rec in records.items():
        groups.setdefault(rec["group"], {})[key.split("/", 1)[1]] = rec

    # --- 表 1: 个体 ckpt ---
    indiv = {}
    for g, tags in sorted(groups.items()):
        by_score_cal = {(s, cal): [] for s in SCORES for cal in CALIBERS}
        for rec in tags.values():
            for s in SCORES:
                for cal in CALIBERS:
                    m = rec["metrics"][s][f"vs_{cal}"]
                    by_score_cal[(s, cal)].append(
                        (m["spearman"], m["topk_overlap"], m["rank1_correct"]))
        indiv[g] = {"n_seeds": len(tags)}
        for (s, cal), rows in by_score_cal.items():
            arr = np.array(rows, dtype=float)
            indiv[g][f"{s}__{cal}"] = {
                "spearman_mean": float(np.nanmean(arr[:, 0])),
                "overlap_mean": float(np.nanmean(arr[:, 1])),
                "rank1_rate": float(np.nanmean(arr[:, 2]))}

    # --- 表 2: 种子集成(重算)+ 与 d2 对账 ---
    # 对账只在"我的种子集合与 d2 记录完全一致"的组上进行(cf1_seed2 权重在 G10
    # 已丢,d2 是 4-seed 集成而重评是 5-seed,种子集合不同则可比性不成立)。
    D2_ALIAS = {"r05_div": "r05_div14"}
    d2 = json.load(open(R / "iterations/g10/d2_ensemble.json"))["groups"]
    ens_rows, d2_check = [], {"max_absdiff": 0.0, "n_cells_compared": 0,
                              "n_groups_skipped": []}
    for g, tags in sorted(groups.items()):
        combos = seed_ensemble(tags)
        dg = d2.get(D2_ALIAS.get(g, g))
        # 组名前缀在两处文件不同(cf0_seedX vs r06_cf0_seedX),按尾部 seedN 对齐
        seed_tok = lambda tt: sorted(re.sub(r".*(seed\d+)$", r"\1", t)
                                     for t in tt)
        comparable = (dg is not None
                      and seed_tok(dg["tags"]) == seed_tok(tags))
        if not comparable:
            d2_check["n_groups_skipped"].append(g)
        for s in SCORES:
            for method, sc in combos[s].items():
                row = {"group": g, "score": s, "method": method}
                for cal in CALIBERS:
                    zkey = "r120" if cal == "reward120" else "evac"
                    rm = rank_metrics(sc, truths[cal], zone=zones[zkey])
                    row[cal] = {kk: rm[kk] for kk in
                                ("spearman", "overlap", "rank1",
                                 "lenient_overlap", "bad_in_bottom3",
                                 "pred_rank1")}
                    mkey = f"{s}__{method}"
                    if comparable and mkey in dg["methods"]:
                        ref = dg["methods"][mkey][cal]
                        d2_check["n_cells_compared"] += 1
                        d2_check["max_absdiff"] = max(
                            d2_check["max_absdiff"],
                            abs(ref["overlap"] - rm["overlap"]),
                            abs(ref["spearman"] - rm["spearman"]))
                ens_rows.append(row)
    # D3 lenient(G10 锁定定义,r120): top1=east 且其余两个落在 zone
    def d3_lenient(pred_top3, cal):
        z = zones["r120" if cal == "reward120" else "evac"]
        return len([c for c in pred_top3 if c in z]) / 3.0

    # --- 判据汇总: 每口径可辩护上限 ---
    verdict = {}
    pooled_all = {}
    for cal, key in (("reward120", "vs_reward120"), ("evac", "vs_evac")):
        flat_indiv, flat_ens = [], []
        for g, tags in groups.items():
            for tag, rec in tags.items():
                for s in SCORES:
                    m = rec["metrics"][s][key]
                    flat_indiv.append({"config": f"{g}/{tag}:{s}",
                                       **{kk: m[kk] for kk in
                                          ("spearman", "topk_overlap",
                                           "rank1_correct")}})
        for row in ens_rows:
            flat_ens.append({"config": f"{row['group']}:{row['score']}_{row['method']}",
                             "spearman": row[cal]["spearman"],
                             "overlap": row[cal]["overlap"],
                             "rank1_correct": row[cal]["rank1"],
                             "lenient_overlap": row[cal]["lenient_overlap"]})
        best_i = max(flat_indiv, key=lambda x: (x["topk_overlap"], x["spearman"]))
        best_e = max(flat_ens, key=lambda x: (x["overlap"], x["spearman"]))
        # 稳健性: 均值层面达到 0.67 的分数-组组合数(个体均值)
        n_groups_at = []
        for g in groups:
            for s in SCORES:
                cell = indiv[g].get(f"{s}__{cal}")
                if cell and cell["overlap_mean"] >= 0.67 - 1e-9:
                    n_groups_at.append(f"{g}/{s}")
        ensembles_at_or_over = [e["config"] for e in flat_ens
                                if e["overlap"] >= 0.67 - 1e-9]
        rank1_of_best = [e for e in flat_ens if e["overlap"] >= 0.67 - 1e-9
                         and e["rank1_correct"]]
        pooled_all[cal] = {
            "n_individual_ckpts": len({e["config"].split("/")[1] for e in flat_indiv}),
            "best_individual": best_i, "best_ensemble": best_e,
            "n_group_score_cells_ov>=0.67": len(n_groups_at),
            "cells_ov>=0.67": sorted(n_groups_at),
            "n_ensembles_ov>=0.67": len(ensembles_at_or_over),
            "ensembles_ov>=0.67_with_rank1": len(rank1_of_best),
            "max_lenient_overlap_among_ov>=0.67":
                max([e["lenient_overlap"] for e in flat_ens
                     if e["overlap"] >= 0.67 - 1e-9], default=None),
        }

    # --- 口径间矛盾证据(判据 c 的量化面) ---
    ra = avg_ranks(list(t_evac.values()))
    rb = avg_ranks(list(t_reward.values()))
    cross_spearman = float(np.corrcoef(ra, rb)[0, 1])
    conflicts = {
        "spearman_evac_vs_r120_ranking": cross_spearman,
        "examples": {
            "all_west": {"evac": t_evac["all_west"], "r120": t_reward["all_west"]},
            "all_north": {"evac": t_evac["all_north"], "r120": t_reward["all_north"]},
            "east_bias": {"evac": t_evac["east_bias"], "r120": t_reward["east_bias"]},
            "cross_detour": {"evac": t_evac["cross_detour"], "r120": t_reward["cross_detour"]}},
        "reward_formula": "R'=1.0*(dEvac-avail)-1.0*CV(util_e); evac 口径无均衡项",
    }

    out = {
        "date": "2026-08-27",
        "scope": "零重训重聚合: G10 d1_physical_rerank(22 ckpt) + exp_{exitcap,cftarget,cfvalue}/d1*.json(15 ckpt) "
                 "+ d2_ensemble 对账 + d3_truth_noise 分档带; 未新增任何评估运行。",
        "sources": [{"label": lb, "path": str(p)} for lb, p in srcs],
        "missing_sources": missing,
        "n_records": len(records),
        "groups": {g: sorted(t.keys()) for g, t in groups.items()},
        "truth": truth,
        "zone_info": zone_info,
        "individual_table": indiv,
        "ensemble_table": ens_rows,
        "d2_reproduction": d2_check,
        "criteria_summary": pooled_all,
        "truth_caliber_conflict": conflicts,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)

    # ---- 控制台摘要 ----
    print(f"records={len(records)} across {len(groups)} groups; "
          f"d2 对账={json.dumps(d2_check)}")
    print("\n== 个体(组均值) overlap / spearman ==")
    hdr = "".join(f"{g:>16s}" for g in sorted(groups))
    for s in SCORES:
        line = f"{s:6s}"
        for g in sorted(groups):
            c = indiv[g][f"{s}__reward120"]
            line += f"  {c['overlap_mean']:.2f}/{c['spearman_mean']:+.2f}"
        print(line + "   (ov/sp vs reward120)")
    for cal in CALIBERS:
        cs = pooled_all[cal]
        print(f"\n== [{cal}] 可辩护上限 ==")
        print(" best individual:", json.dumps(cs["best_individual"]))
        print(" best ensemble:", json.dumps(cs["best_ensemble"]))
        print(" ov>=0.67 cells:", cs["n_group_score_cells_ov>=0.67"],
              cs["cells_ov>=0.67"])
        print(" ov>=0.67 ensembles:", cs["n_ensembles_ov>=0.67"],
              " with rank1:", cs["ensembles_ov>=0.67_with_rank1"])
        for e in sorted([x for x in ens_rows if x[cal]["overlap"] >= 0.67 - 1e-9],
                        key=lambda r: -r[cal]["spearman"])[:6]:
            print(f"   ens {e['group']:14s} {e['score']:5s}_{e['method']:9s} "
                  f"ov={e[cal]['overlap']:.2f} sp={e[cal]['spearman']:+.2f} "
                  f"r1={int(e[cal]['rank1'])} lenient={e[cal]['lenient_overlap']:.2f} "
                  f"top1={e[cal]['pred_rank1']}")
    print("\ntie bands:", json.dumps(zone_info))
    print("\n-> ", a.out)


if __name__ == "__main__":
    main()
