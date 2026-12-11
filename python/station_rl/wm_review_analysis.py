"""阶段 2 复核分析:模型内搜索的调度增益与模型-微观一致性(2026-09-26)。

对齐:搜索/评测/复核三份数据同 seed(260925)同布局同前缀(rule 至 t0=8),
t0 状态近似复现(统计复现,前缀差异 ~0.02 人级,branch_prefix_check 口径)。

读数:
  takeover 窗口 = [t0, 21) 吞吐求和 x max_ped(与模型评分同窗,主读数);
  full = [0, length) 全程(工程参考;分支 episode 长 35-42 宏步)。
对照臂:不接管(评测 npz 的 fork@rule+rule+8)/ 静态接管(static_nearest)/
  模型 top-1 接管 / 基线接管(all_zero、round_robin)。
一致性:每起点内各后缀的模型分(搜索 json)与微观 takeover 真值的 pairwise
  一致率(model exploitation 检查)。

用法(主仓 python/ 下):
  python3 -m station_rl.wm_review_analysis \
      --search-json <signage_search json> --eval-npz <评测分支 npz> \
      --review-glob 'runs/ch4_review/layout_v*/data_eval_only.npz' \
      --t0 8 --out <json>
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict

import numpy as np

THR_COL = 5
WIDTH_COL = 2
MAX_PED = 1000.0


def takeover_readings(z, r: int, t0: int, max_ped: float = MAX_PED) -> dict:
    ex = np.asarray(z["cells_exits"][r], np.float64)
    ln = int(z["length"][r])
    live = ex[0, :, WIDTH_COL] > 0
    step = ex[:ln][:, live, THR_COL].sum(1) * max_ped
    return {"takeover": float(step[t0:21].sum()), "full": float(step.sum()),
            "length": ln}


def pairwise_acc(pred: dict, truth: dict, keys) -> float:
    wins = tot = 0
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            if truth[a] == truth[b]:
                continue
            tot += 1
            wins += int((pred[a] > pred[b]) == (truth[a] > truth[b]))
    return wins / tot if tot else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--search-json", required=True)
    ap.add_argument("--eval-npz", required=True)
    ap.add_argument("--review-glob", required=True)
    ap.add_argument("--t0", type=int, default=8)
    ap.add_argument("--prefix-arm", default="rule")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    search = json.load(open(a.search_json))
    ev = np.load(a.eval_npz, allow_pickle=True)
    ev_arm = ev["arm_per_episode"].astype(str)
    ev_lay = ev["layout_file_per_episode"].astype(str)
    ev_rg = ev["replica_group_per_episode"].astype(str)

    # 复核 npz:每布局一份
    rev = {}
    for p in glob.glob(a.review_glob):
        z = np.load(p, allow_pickle=True)
        lay = z["layout_file_per_episode"].astype(str)[0]
        rev[lay] = z
    print(f"[data] review files: {sorted(rev)}", flush=True)

    rows = []
    for key, entry in search["starts"].items():
        lay, e = key.split("|")
        e = e.lstrip("e")          # 搜索键 "…|e0" -> npz replica_group "…|0"
        cfg = entry["best"]["cfg"]
        ns = entry["n_signs"]
        cfg_str = ",".join(map(str, cfg))

        def find(zp, want_arm):
            for i in range(len(zp["arm_per_episode"])):
                if (str(zp["arm_per_episode"][i]) == want_arm
                        and str(zp["replica_group_per_episode"][i]).split("|")[2] == e):
                    return i
            return None

        rz = rev[lay]
        rr = ",".join(str(i % entry["n_exits"]) for i in range(ns))
        az = ",".join(["0"] * ns)
        arms = {
            "model_top1": f"fork@rule>fixed@{cfg_str}>8",
            "static_takeover": "fork@rule>static_nearest>8",
            "baseline_allzero": f"fork@rule>fixed@{az}>8",
            "baseline_roundrobin": f"fork@rule>fixed@{rr}>8",
        }
        rec = {"start": key, "cfg": cfg,
               "model_score": entry["best"]["score"],
               "baseline_model_scores": entry["baseline_scores"]}
        for name, armname in arms.items():
            r = find(rz, armname)
            if r is None:
                rec[name] = None
                continue
            rec[name] = takeover_readings(rz, r, a.t0)
        # 不接管:评测 npz 的 fork@rule+rule+8
        r = None
        for i in range(len(ev_arm)):
            if (ev_arm[i] == f"fork@{a.prefix_arm}+rule+{a.t0}"
                    and ev_lay[i] == lay
                    and ev_rg[i].split("|")[2] == e):
                r = i
                break
        rec["no_takeover"] = (takeover_readings(ev, r, a.t0) if r is not None
                              else None)
        rows.append(rec)

    # 汇总
    def agg(name, field):
        vals = [r[name][field] for r in rows if r.get(name)]
        return {"median": float(np.median(vals)), "mean": float(np.mean(vals)),
                "min": float(np.min(vals)), "max": float(np.max(vals)),
                "n": len(vals)}

    summary = {f"{n}_{f}": agg(n, f) for n in
               ("model_top1", "static_takeover", "baseline_allzero",
                "baseline_roundrobin", "no_takeover")
               for f in ("takeover", "full")}

    # 一致性:模型分 vs 微观 takeover(每起点,可用臂)
    consist = []
    for r in rows:
        arms = ["model_top1", "static_takeover", "baseline_allzero",
                "baseline_roundrobin"]
        pred = {"model_top1": r["model_score"],
                "static_takeover": None,   # 搜索器未评臂策略分,三臂一致性
                "baseline_allzero": r["baseline_model_scores"].get("all_zero"),
                "baseline_roundrobin": r["baseline_model_scores"].get(
                    "round_robin")}
        truth = {n: (r[n] or {}).get("takeover") for n in arms}
        ok = [n for n in arms if pred[n] is not None and truth[n] is not None]
        if len(ok) >= 3:
            consist.append(pairwise_acc(pred, truth, ok))
    summary["model_vs_micro_pairwise"] = {
        "median": float(np.nanmedian(consist)), "n_starts": len(consist)}

    # 增益
    med = lambda n: summary[f"{n}_takeover"]["median"]
    summary["gain_vs_no_takeover_pct"] = float(
        (med("model_top1") / med("no_takeover") - 1) * 100)
    summary["gain_vs_static_takeover_pct"] = float(
        (med("model_top1") / med("static_takeover") - 1) * 100)

    out = {"t0": a.t0, "rows": rows, "summary": summary}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
