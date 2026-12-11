#!/usr/bin/env python3
"""G10 阶段1 单因素实验配对聚合:处理臂 vs 对照臂(cf0)。

汇总三类证据(同 seed 配对,5 seeds,t 分布 95% CI):
- D4 通道诊断: hub 上 exit_thr/exit_queue/reward 的 teacher/closed R²(h=1 与 h1-10 均值);
- heldout 机制指标: Hub H*/inv_acc/action_sensitivity/value_mse;
- what-if 物理分数排序: value/roll/thr/queue/combo 的 Spearman/overlap/rank1 vs reward&evac;
  + rank/score-average 集成; + 差方案(cross_detour/all_north)是否在末 3、east_bias 是否第1。
纯读 JSON 聚合,不重训。
"""
from __future__ import annotations
import argparse, json, glob, os
from pathlib import Path
import numpy as np

SCORES = ["value", "roll", "thr", "queue", "combo"]
BAD = ["cross_detour", "all_north"]
GOOD1 = "east_bias"


def avg_ranks(x):
    x = np.asarray(x, float); order = np.argsort(-x, kind="mergesort"); r = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j+1]] == x[order[i]]: j += 1
        r[order[i:j+1]] = (i+j)/2.0+1; i = j+1
    return r


def rmetrics(score_by_id, truth, k=3):
    ids = sorted(score_by_id)
    ra, rb = avg_ranks([score_by_id[i] for i in ids]), avg_ranks([truth[i] for i in ids])
    sp = float(np.corrcoef(ra, rb)[0,1]) if ra.std() > 0 and rb.std() > 0 else float("nan")
    pred = [ids[j] for j in np.argsort(-np.array([score_by_id[i] for i in ids]), kind="mergesort")[:k]]
    true = [ids[j] for j in np.argsort(-np.array([truth[i] for i in ids]), kind="mergesort")[:k]]
    ranks = {cid: rk for cid, rk in zip(ids, avg_ranks([score_by_id[i] for i in ids]))}
    n = len(ids)
    return {"spearman": sp, "overlap": len(set(pred)&set(true))/k, "rank1": pred[0]==true[0],
            "pred_topk": pred, "pred_rank1": pred[0],
            "bad_in_bottom3": sum(1 for b in BAD if ranks.get(b, 0) >= n-2),
            "good1_rank": ranks.get(GOOD1)}


def paired_ci(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b; n = len(d); m = float(d.mean())
    if n < 2: return {"diff_mean": m, "ci_lo": None, "ci_hi": None, "n": n}
    se = float(d.std(ddof=1)/np.sqrt(n)); tcrit = {2:4.303,3:3.182,4:2.776,5:2.571}[n]
    return {"diff_mean": m, "ci_lo": m-tcrit*se, "ci_hi": m+tcrit*se, "se": se, "n": n}


def band(v):
    v = np.asarray(v, float)
    return {"mean": float(np.nanmean(v)), "sd": float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0,
            "values": [float(x) for x in v]}


def load_d1(path, tag_prefix):
    d = json.load(open(path)); out = {}
    for tag, rec in d["per_ckpt"].items():
        if "error" in rec or not tag.startswith(tag_prefix): continue
        out[tag] = rec
    return out, d["truth"]


def seed_index(tags):
    """从 tag 提取 seed 号,返回 {seed: tag}。"""
    out = {}
    for t in tags:
        s = int(t.rsplit("seed",1)[1])
        out[s] = t
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d1-treat", required=True)
    ap.add_argument("--d1-control", required=True)
    ap.add_argument("--treat-prefix", default="ecap_seed")
    ap.add_argument("--control-prefix", default="cf0_seed")
    ap.add_argument("--d4", required=True)
    ap.add_argument("--heldout-treat-dir", default="")
    ap.add_argument("--heldout-control-dir", default="")
    ap.add_argument("--treat-name", default="ecap")
    ap.add_argument("--control-name", default="cf0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    treat, truth = load_d1(a.d1_treat, a.treat_prefix)
    ctrl, _ = load_d1(a.d1_control, a.control_prefix)
    ts, cs = seed_index(treat), seed_index(ctrl)
    seeds = sorted(set(ts) & set(cs))
    t_reward = {k: v["r120"] for k, v in truth.items()}
    t_evac = {k: v["evac"] for k, v in truth.items()}

    res = {"treat": a.treat_name, "control": a.control_name, "seeds": seeds,
           "whatif": {}, "heldout": {}, "d4": {}, "ensemble": {}}

    # --- whatif 物理分数(配对) ---
    for s in SCORES:
        sf = {"value":"score_value","roll":"score_roll","thr":"score_thr",
              "queue":"score_queue","combo":"score_combo"}[s]
        row = {}
        for tk in ("reward120","evac"):
            tv = t_reward if tk=="reward120" else t_evac
            tm, cm = [], []
            for sd in seeds:
                def get(rec):
                    sc = {c["id"]: c[sf] for c in rec["candidates"]}
                    return rmetrics(sc, tv)
                tm.append(get(treat[ts[sd]])); cm.append(get(ctrl[cs[sd]]))
            for metric in ("spearman","overlap","rank1","bad_in_bottom3"):
                tvals = [x[metric] for x in tm]; cvals = [x[metric] for x in cm]
                row[f"{tk}_{metric}"] = {"treat": band(tvals), "control": band(cvals),
                                          "paired_ci": paired_ci(tvals, cvals)}
            # east_bias rank1 命中率单独
            row[f"{tk}_good1_rank1_frac"] = {
                "treat": float(np.mean([x["pred_rank1"]==GOOD1 for x in tm])),
                "control": float(np.mean([x["pred_rank1"]==GOOD1 for x in cm]))}
        res["whatif"][s] = row

    # --- 集成(rank/score average) ---
    cand_ids = [c["id"] for c in next(iter(treat.values()))["candidates"]]
    tagmap = {a.treat_name: ts, a.control_name: cs}
    datamap = {a.treat_name: treat, a.control_name: ctrl}
    for sc_name in SCORES:
        sf = {"value":"score_value","roll":"score_roll","thr":"score_thr",
              "queue":"score_queue","combo":"score_combo"}[sc_name]
        for arm in (a.treat_name, a.control_name):
            data, tmap = datamap[arm], tagmap[arm]
            rmat, zmat = [], []
            for sd in seeds:
                rec = data[tmap[sd]]
                vals = np.array([next(c[sf] for c in rec["candidates"] if c["id"]==cid) for cid in cand_ids])
                sd_ = vals.std(ddof=0)
                rmat.append(avg_ranks(vals)); zmat.append((vals-vals.mean())/sd_ if sd_>1e-9 else np.zeros_like(vals))
            rmat, zmat = np.array(rmat), np.array(zmat)
            for method, comb, sign in (("rank_avg", rmat.mean(0), -1.0), ("score_avg", zmat.mean(0), 1.0)):
                sc = {cid: sign*comb[i] for i, cid in enumerate(cand_ids)}
                res["ensemble"].setdefault(sc_name, {})[f"{arm}_{method}"] = {
                    tk: rmetrics(sc, tv) for tk, tv in (("reward120", t_reward), ("evac", t_evac))}

    # --- heldout 机制指标 ---
    def load_hub(d, tag):
        p = os.path.join(d, f"{tag}_hub.json")
        if not os.path.exists(p): return None
        j = json.load(open(p)); r = j.get("report", {})
        return {"h_star": r.get("h_star"), "inv_acc": r.get("inv_acc"),
                "action_sensitivity": r.get("action_sensitivity"), "value_mse": r.get("value_mse")}
    if a.heldout_treat_dir and a.heldout_control_dir:
        for metric in ("h_star","inv_acc","action_sensitivity","value_mse"):
            tv, cv = [], []
            for sd in seeds:
                ht, hc = load_hub(a.heldout_treat_dir, ts[sd]), load_hub(a.heldout_control_dir, cs[sd])
                if ht and hc and ht[metric] is not None:
                    tv.append(ht[metric]); cv.append(hc[metric])
            if tv:
                res["heldout"][metric] = {"treat": band(tv), "control": band(cv),
                                          "paired_ci": paired_ci(tv, cv)}

    # --- D4 通道 R²(hub) ---
    d4 = json.load(open(a.d4))["per_ckpt"]
    chs = ["reward","density","kin","exit_queue","exit_thr"]
    for ch in chs:
        for tmode in ("teacher_R2","closed_R2"):
            for stat in ("h1","h1_10"):
                tv, cv = [], []
                for sd in seeds:
                    def val(tag):
                        perh = d4.get(tag, {}).get("hub")
                        if not perh: return None
                        xs = [row[ch][tmode] for row in perh if ch in row and tmode in row[ch]]
                        if not xs: return None
                        return xs[0] if stat == "h1" else float(np.mean(xs))
                    vt, vc = val(ts[sd]), val(cs[sd])
                    if vt is not None and vc is not None: tv.append(vt); cv.append(vc)
                if tv:
                    res["d4"][f"{ch}_{tmode}_{stat}"] = {"treat": band(tv), "control": band(cv),
                                                          "paired_ci": paired_ci(tv, cv)}

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out,"w"), indent=1, ensure_ascii=False)

    # ---- 打印 ----
    print(f"\n=== 配对 {a.treat_name}(处理) vs {a.control_name}(对照), seeds={seeds} ===")
    print("\n[D4 hub 通道 R²]  (处理 vs 对照, mean; 配对差 CI)")
    for ch in ["exit_thr","exit_queue","reward","density","kin"]:
        for tmode in ["teacher_R2","closed_R2"]:
            k = f"{ch}_{tmode}_h1"
            if k in res["d4"]:
                r = res["d4"][k]
                ci = r["paired_ci"]
                print(f"  {ch:10s} {tmode:11s} h1: {r['treat']['mean']:+.2f} vs {r['control']['mean']:+.2f}  "
                      f"Δ{ci['diff_mean']:+.2f}[{ci['ci_lo']:+.2f},{ci['ci_hi']:+.2f}]")
    print("\n[heldout 机制指标]")
    for m in ["h_star","inv_acc","action_sensitivity","value_mse"]:
        if m in res["heldout"]:
            r = res["heldout"][m]; ci = r["paired_ci"]
            print(f"  {m:18s} {r['treat']['mean']:.3f} vs {r['control']['mean']:.3f}  "
                  f"Δ{ci['diff_mean']:+.3f}[{ci['ci_lo']:+.3f},{ci['ci_hi']:+.3f}]")
    print("\n[whatif vs reward120] Spearman/overlap/rank1 (treat mean vs ctrl mean)")
    for s in SCORES:
        r = res["whatif"][s]
        sp=r["reward120_spearman"]; ov=r["reward120_overlap"]; r1=r["reward120_rank1"]
        print(f"  {s:6s} sp {sp['treat']['mean']:.2f}/{sp['control']['mean']:.2f} (Δ{sp['paired_ci']['diff_mean']:+.2f} "
              f"[{sp['paired_ci']['ci_lo']:+.2f},{sp['paired_ci']['ci_hi']:+.2f}])  "
              f"ov {ov['treat']['mean']:.2f}/{ov['control']['mean']:.2f}  "
              f"r1 {r1['treat']['mean']:.2f}/{r1['control']['mean']:.2f}  "
              f"badInBot3 {r['reward120_bad_in_bottom3']['treat']['mean']:.2f}/{r['reward120_bad_in_bottom3']['control']['mean']:.2f}")
    print("\n[集成 vs reward120]")
    for s in ["thr","combo","value"]:
        for arm in [a.treat_name, a.control_name]:
            for method in ["rank_avg","score_avg"]:
                key=f"{arm}_{method}"
                if key in res["ensemble"].get(s,{}):
                    m=res["ensemble"][s][key]["reward120"]
                    print(f"  {s:6s} {key:16s} ov={m['overlap']:.2f} sp={m['spearman']:.2f} r1={m['rank1']} badBot3={m['bad_in_bottom3']} top3={[x[:5] for x in m['pred_topk']]}")
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
