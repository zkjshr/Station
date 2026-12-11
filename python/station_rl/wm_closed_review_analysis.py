"""封闭布局复核分析:模型内全枚举搜索的微观裁决(2026-09-26)。

三问(每起点 = 封闭布局 x e):
  1. 模型 top-1 接管 vs 静态接管(static_nearest)vs 不接管(延续 rule)
     —— 调度增益与"超过静态"裁决(接管窗 [t0,21) 吞吐增量,主读数);
  2. 全枚举 top-10 集内模型分 vs 微观真值的 pairwise 一致性 —— 细粒度
     配置空间上重训模型的判别力(开放布局曾为 0.5 随机);
  3. 集内微观最优 vs 静态 —— 宽集召回。

对齐:搜索/判别/复核三份 npz 同 seed(260928)同封闭布局同前缀(rule 至
t0=8);热点出生按布局 hotspot 规格自动生效。

用法(主仓 python/ 下):
  python3 -m station_rl.wm_closed_review_analysis \
      --search-json <signage_search_closed json> \
      --discrim-npz runs/ch4_closed/discrim/data_eval_only.npz \
      --review-glob 'runs/ch4_closed/review/*/data_eval_only.npz' \
      --t0 8 --out <json>
"""
from __future__ import annotations

import argparse
import glob
import json

import numpy as np

from station_rl.wm_review_analysis import takeover_readings, pairwise_acc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--search-json", required=True)
    ap.add_argument("--discrim-npz", required=True)
    ap.add_argument("--review-glob", required=True)
    ap.add_argument("--t0", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    search = json.load(open(a.search_json))
    dz = np.load(a.discrim_npz, allow_pickle=True)
    rev = {}
    for p in glob.glob(a.review_glob):
        z = np.load(p, allow_pickle=True)
        rev[str(z["layout_file_per_episode"][0])] = z

    def find(zp, want_arm, e):
        arm = zp["arm_per_episode"].astype(str)
        rg = zp["replica_group_per_episode"].astype(str)
        for i in range(len(arm)):
            if arm[i] == want_arm and rg[i].split("|")[2] == e:
                return i
        return None

    rows = []
    consist = []
    for key, entry in search["starts"].items():
        lay, e = key.split("|")
        e = e.lstrip("e")
        top = entry.get("enumerate", {}).get("top10", [])
        if not top:
            continue
        rz = rev[lay]
        rec = {"start": key, "model_top1_cfg": top[0]["cfg"],
               "model_top1_score": top[0]["score"]}
        # 静态接管
        r = find(rz, "fork@rule>static_nearest>8", e)
        rec["static_takeover"] = (takeover_readings(rz, r, a.t0) if r is not None
                                  else None)
        # 模型 top-10 已复核的(前 5 个通常全在采集集)
        cands = []
        for t in top[:5]:
            cfg_str = ",".join(map(str, t["cfg"]))
            r = find(rz, f"fork@rule>fixed@{cfg_str}>8", e)
            if r is None:
                continue
            micro = takeover_readings(rz, r, a.t0)["takeover"]
            cands.append({"cfg": t["cfg"], "model": t["score"],
                          "micro": micro})
            if t is top[0]:
                rec["model_top1"] = takeover_readings(rz, r, a.t0)
        rec["cands"] = cands
        # 不接管:判别批(臂名与采集同用 > 分隔)
        r = find(dz, f"fork@rule>rule>{a.t0}", e)
        rec["no_takeover"] = (takeover_readings(dz, r, a.t0) if r is not None
                              else None)
        # 集内一致性(全复核的候选)
        if len(cands) >= 3:
            pred = {tuple(c["cfg"]): c["model"] for c in cands}
            truth = {tuple(c["cfg"]): c["micro"] for c in cands}
            rec["intra_pairwise"] = pairwise_acc(pred, truth, list(pred))
            consist.append(rec["intra_pairwise"])
        rows.append(rec)

    def med(name):
        vals = [r[name]["takeover"] for r in rows if r.get(name)]
        return {"median": float(np.median(vals)), "n": len(vals),
                "per_start": [round(v, 1) for v in vals]}

    best_in = [max((c["micro"] for c in r["cands"]), default=None)
               for r in rows]
    static_med = med("static_takeover")["median"]
    summary = {
        "model_top1": med("model_top1"),
        "static_takeover": med("static_takeover"),
        "no_takeover": med("no_takeover"),
        "gain_model_vs_no_takeover_pct": float(
            (med("model_top1")["median"] / med("no_takeover")["median"] - 1)
            * 100),
        "gain_model_vs_static_pct": float(
            (med("model_top1")["median"] / static_med - 1) * 100),
        "best_in_top5_median": float(np.median([b for b in best_in if b])),
        "gain_best_in_top5_vs_static_pct": float(
            (float(np.median([b for b in best_in if b])) / static_med - 1)
            * 100),
        "intra_top5_pairwise_median": float(np.nanmedian(consist)),
        "n_starts": len(rows),
    }
    out = {"t0": a.t0, "summary": summary, "rows": rows}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
