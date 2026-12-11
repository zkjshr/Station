"""阶段 2 补充:模型 top-5 入围集的微观复核分析(2026-09-26)。

问题:模型 top-1 不敌静态接管(−10.1%),但筛查工作流的定位是"模型入围、
微观复核"——若模型 top-5 入围集内存在微观上超过静态接管的配置,搜索的
价值定位为"入围器(召回)",与筛查叙事自洽;若入围集也不含,边界闭合。

对齐:搜索 json 的 top_evaluated(排除基线配置)为模型入围集;两份复核
npz(review + review_top5)提供微观 takeover 真值([t0,21) 吞吐增量)。

用法(主仓 python/ 下):
  python3 -m station_rl.wm_review5_analysis \
      --search-json <...> --review-glob 'runs/ch4_review/layout_v*/...' \
      --top5-glob 'runs/ch4_review_top5/layout_v*/...' --t0 8 --out <json>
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
    ap.add_argument("--review-glob", required=True)
    ap.add_argument("--top5-glob", required=True)
    ap.add_argument("--t0", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    search = json.load(open(a.search_json))
    rev = {}
    for p in glob.glob(a.review_glob) + glob.glob(a.top5_glob):
        z = np.load(p, allow_pickle=True)
        lay = str(z["layout_file_per_episode"][0])
        prev = rev.get(lay)
        if prev is None:
            rev[lay] = z
        else:
            # 同布局两份:拼臂表(简单做法:保留行索引与来源)
            rev[lay] = None      # 标记多份,后面逐份扫
            rev.setdefault(lay + "#files", []).extend([prev, z])
    # 重组:lay -> [npz, ...]
    lay_files = {}
    for p in glob.glob(a.review_glob) + glob.glob(a.top5_glob):
        z = np.load(p, allow_pickle=True)
        lay_files.setdefault(str(z["layout_file_per_episode"][0]), []).append(z)

    def find_all(zps, want_arm, e):
        rows = []
        for zp in zps:
            arm = zp["arm_per_episode"].astype(str)
            rg = zp["replica_group_per_episode"].astype(str)
            for i in range(len(arm)):
                if arm[i] == want_arm and rg[i].split("|")[2] == e:
                    rows.append((zp, i))
        return rows

    rows_out = []
    wins = ties = losses = 0
    consist = []
    for key, entry in search["starts"].items():
        lay, e = key.split("|")
        e = e.lstrip("e")
        ns, ne = entry["n_signs"], entry["n_exits"]
        baselines = {tuple(["0"] * ns), tuple(i % ne for i in range(ns)),
                     tuple([ne - 1] * ns)}
        zps = lay_files[lay]
        static_r = find_all(zps, "fork@rule>static_nearest>8", e)
        if not static_r:
            continue
        static_v = takeover_readings(static_r[0][0], static_r[0][1],
                                     a.t0)["takeover"]

        cand = []       # (cfg, model_score, micro_takeover)
        for t in entry["top_evaluated"]:
            c = tuple(t["cfg"])
            if c in baselines:
                continue
            armname = f"fork@rule>fixed@{','.join(map(str, t['cfg']))}>8"
            rs = find_all(zps, armname, e)
            if not rs:
                continue
            micro = takeover_readings(rs[0][0], rs[0][1], a.t0)["takeover"]
            cand.append({"cfg": list(c), "model": t["score"],
                         "micro": micro})
        if len(cand) < 2:
            continue
        best = max(cand, key=lambda d: d["micro"])
        rec = {"start": key, "static": static_v, "n_top5_reviewed": len(cand),
               "best_in_top5": best, "cands": cand,
               "beats_static": bool(best["micro"] > static_v)}
        wins += int(best["micro"] > static_v)
        ties += int(best["micro"] == static_v)
        losses += int(best["micro"] < static_v)
        # 集内模型-微观一致性
        pred = {tuple(d["cfg"]): d["model"] for d in cand}
        truth = {tuple(d["cfg"]): d["micro"] for d in cand}
        consist.append(pairwise_acc(pred, truth, list(pred)))
        rows_out.append(rec)

    beats = [r["best_in_top5"]["micro"] for r in rows_out if r["beats_static"]]
    out = {
        "t0": a.t0,
        "n_starts": len(rows_out),
        "wins_ties_losses": [wins, ties, losses],
        "static_median": float(np.median([r["static"] for r in rows_out])),
        "best_in_top5_median": float(np.median(
            [r["best_in_top5"]["micro"] for r in rows_out])),
        "gain_best_in_top5_vs_static_pct": float(
            (np.median([r["best_in_top5"]["micro"] for r in rows_out])
             / np.median([r["static"] for r in rows_out]) - 1) * 100)
            if rows_out else None,
        "intra_top5_pairwise_median": float(np.nanmedian(consist)),
        "beating_starts": [r["start"] for r in rows_out if r["beats_static"]],
        "rows": rows_out,
    }
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in
                      ("n_starts", "wins_ties_losses", "static_median",
                       "best_in_top5_median", "gain_best_in_top5_vs_static_pct",
                       "intra_top5_pairwise_median", "beating_starts")},
                     indent=1, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
