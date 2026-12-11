"""稳健配置选择分析:全程工程口径下能否稳定超过静态接管(2026-09-26)。

背景:接管窗(78 s)口径系统性不利于模型配置(远门引导收益滞后兑现);
全程口径下封闭布局 5/6 起点模型 top-1 赢,但单个激进失误起点(v57 e0
−191 人)拖垮中位。本分析检验:用五种子分数的稳健规则(悲观/中位名次/
maximin)做单复核预算选择,能否消除失误起点、在全程口径稳定超过静态。

规则(均在模型 top-5 已复核集内做单选,输入 = 逐种子分数):
  R1 mean        集成均分 argmax(现状)
  R2 pessimistic mean − std argmax
  R4 median_rank 各种子排名的中位名次最小者
  R5 maximin     min_seed 最大者
对照:静态接管全程;集内最优(top-5 真值最优,复核预算 5 的上限)。

用法(主仓 python/ 下):
  python3 -m station_rl.wm_robust_selection_analysis \
      --search-json <closed 或 open 搜索 json> \
      --review-glob 'runs/.../data_eval_only.npz' \
      --t0 8 --label closed --out <json>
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
    ap.add_argument("--t0", type=int, default=8)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    search = json.load(open(a.search_json))
    rev = {}
    for p in glob.glob(a.review_glob):
        z = np.load(p, allow_pickle=True)
        rev.setdefault(str(z["layout_file_per_episode"][0]), []).append(z)

    def find(zps, want_arm, e):
        for zp in zps:
            arm = zp["arm_per_episode"].astype(str)
            rg = zp["replica_group_per_episode"].astype(str)
            for i in range(len(arm)):
                if arm[i] == want_arm and rg[i].split("|")[2] == e:
                    return zp, i
        return None, None

    RULES = ("R1_mean", "R2_pessimistic", "R4_median_rank", "R5_maximin")
    rows = []
    for key, entry in search["starts"].items():
        lay, e = key.split("|")
        e = e.lstrip("e")
        top = entry.get("enumerate", {}).get("top10", [])
        if not top:
            continue
        zps = rev[lay]
        ns, ne = entry["n_signs"], entry["n_exits"]
        baselines = {tuple(["0"] * ns), tuple(i % ne for i in range(ns)),
                     tuple([ne - 1] * ns)}
        # 已复核的 top-5(排除基线),带逐种子分
        cands = []
        for t in top[:5]:
            c = tuple(t["cfg"])
            if c in baselines or "per_seed" not in t:
                continue
            cfg_str = ",".join(map(str, t["cfg"]))
            zp, r = find(zps, f"fork@rule>fixed@{cfg_str}>8", e)
            if r is None:
                continue
            rd = takeover_readings(zp, r, a.t0)
            cands.append({"cfg": list(c), "per_seed": np.array(t["per_seed"]),
                          "full": rd["full"], "takeover": rd["takeover"]})
        if len(cands) < 2:
            continue
        zp, r = find(zps, "fork@rule>static_nearest>8", e)
        static = takeover_readings(zp, r, a.t0)
        rec = {"start": key, "static_full": static["full"],
               "static_takeover": static["takeover"],
               "n_cands": len(cands),
               "best_full": max(c["full"] for c in cands),
               "rules": {}}
        P = np.array([c["per_seed"] for c in cands])   # (n_cfg, n_seeds)
        ranks = np.argsort(np.argsort(-P, axis=0), axis=0)  # 每种子内降序名次
        sel = {
            "R1_mean": int(np.argmax(P.mean(1))),
            "R2_pessimistic": int(np.argmax(P.mean(1) - P.std(1))),
            "R4_median_rank": int(np.argmin(np.median(ranks, axis=1))),
            "R5_maximin": int(np.argmax(P.min(1))),
        }
        for name, k in sel.items():
            rec["rules"][name] = {"cfg": cands[k]["cfg"],
                                  "full": cands[k]["full"],
                                  "takeover": cands[k]["takeover"]}
        rows.append(rec)

    summary = {"label": a.label, "n_starts": len(rows),
               "static_full_median": float(np.median(
                   [r["static_full"] for r in rows])),
               "best_in_top5_full_median": float(np.median(
                   [r["best_full"] for r in rows])),
               "rules": {}}
    for name in RULES:
        fulls = [r["rules"][name]["full"] for r in rows]
        tk = [r["rules"][name]["takeover"] for r in rows]
        st = [r["static_full"] for r in rows]
        d = np.array(fulls) - np.array(st)
        summary["rules"][name] = {
            "full_median": float(np.median(fulls)),
            "full_mean_diff": float(d.mean()),
            "win_loss": [int((d > 0).sum()), int((d == 0).sum()),
                         int((d < 0).sum())],
            "takeover_median": float(np.median(tk)),
            "min_full": float(min(fulls)),
        }
    summary["best_vs_static_pct"] = float(
        (summary["best_in_top5_full_median"]
         / summary["static_full_median"] - 1) * 100)
    out = {"rows": rows, "summary": summary}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
