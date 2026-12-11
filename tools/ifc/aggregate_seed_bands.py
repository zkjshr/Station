#!/usr/bin/env python3
"""Round04+: 聚合多 seed 的 heldout/whatif 评估, 给出逐 seed 值与配置间带宽。

只读: 读取 <eval-dir>/<tag>_hub.json, <tag>_whatif.json 和共享微观真值 npz;
输出 per-seed 表 + 两配置(steps1000/steps4000)的均值/标准差/配对差值 95% CI。
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import numpy as np

ARM2ID = None  # 从 whatif 动态构建


def avg_ranks(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(-x, kind="mergesort")
    ranks = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return ranks


def spearman(a, b):
    keys = sorted(set(a) & set(b))
    ra = avg_ranks([a[k] for k in keys])
    rb = avg_ranks([b[k] for k in keys])
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def load_micro(micro_npz):
    d = np.load(micro_npz)
    meta = json.load(open(Path(micro_npz).with_suffix(".meta.json")))
    maxped = float(meta["config"]["max_pedestrians"])
    recs = {}
    for i in range(len(d["length"])):
        L = int(d["length"][i])
        arm = str(d["arm_per_episode"][i])
        rw = d["rewards"][i, :L]
        recs.setdefault(arm, []).append(
            {
                "r60": float(rw[:10].sum()),
                "r120": float(rw.sum()),
                "evac": float(d["cells_exits"][i, L - 1, :3, 4].sum() * maxped),
            }
        )
    micro = {}
    for arm, vals in recs.items():
        micro[arm] = {
            "r60": float(np.mean([v["r60"] for v in vals])),
            "r120": float(np.mean([v["r120"] for v in vals])),
            "evac": float(np.mean([v["evac"] for v in vals])),
            "r60_sd": float(np.std([v["r60"] for v in vals], ddof=1)),
            "r120_sd": float(np.std([v["r120"] for v in vals], ddof=1)),
            "n": len(vals),
        }
    return micro


def whatif_metrics(whatif_path, micro):
    w = json.load(open(whatif_path))
    id_by_arm = {
        "fixed@" + "+".join(str(int(x)) for x in c["actions"]): c["id"] for c in w["candidates"]
    }
    wm_value = {id_by_arm[a]: c["wm_value_mean"] for a, c in zip(id_by_arm, w["candidates"])}
    wm_roll = {c["id"]: c["wm_roll_reward_mean"] for c in w["candidates"]}
    m60 = {id_by_arm[a]: v["r60"] for a, v in micro.items()}
    m120 = {id_by_arm[a]: v["r120"] for a, v in micro.items()}
    mevac = {id_by_arm[a]: v["evac"] for a, v in micro.items()}
    wm_top3 = [c["id"] for c in sorted(w["candidates"], key=lambda x: x["wm_rank_by_value"])[:3]]
    top3_120 = [k for k, _ in sorted(m120.items(), key=lambda x: -x[1])[:3]]
    top3_60 = [k for k, _ in sorted(m60.items(), key=lambda x: -x[1])[:3]]
    return {
        "wm_top3": wm_top3,
        "micro_top3_120": top3_120,
        "overlap_120": len(set(wm_top3) & set(top3_120)) / 3.0,
        "overlap_60": len(set(wm_top3) & set(top3_60)) / 3.0,
        "spearman_value_120": spearman(wm_value, m120),
        "spearman_value_60": spearman(wm_value, m60),
        "spearman_value_evac": spearman(wm_value, mevac),
        "spearman_roll_120": spearman(wm_roll, m120),
        "candidate_ms_mean": w["candidate_ms_mean"],
        "wm_rank1_correct": wm_top3[0] == top3_120[0],
    }


def band(values):
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "values": [float(x) for x in v]}


def paired_ci(a, b):
    """a,b: 同 seed 配对的值列表; 返回 mean(a-b), 95% CI(用 t 分布, df=n-1)。"""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    m = float(d.mean())
    if n < 2:
        return {"diff_mean": m, "ci_lo": None, "ci_hi": None}
    se = float(d.std(ddof=1) / np.sqrt(n))
    tcrit = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447}[n - 1]
    return {"diff_mean": m, "ci_lo": m - tcrit * se, "ci_hi": m + tcrit * se, "se": se}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--micro", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    micro = load_micro(a.micro)
    rows = []
    for hp in sorted(Path(a.eval_dir).glob("*_hub.json")):
        tag = hp.name.replace("_hub.json", "")
        m = re.match(r"(steps|div|cf)(\d+)_seed(\d+)", tag)
        if not m:
            continue
        cfg_name = f"{m.group(1)}{m.group(2)}"  # steps1000/steps4000/div14
        seed = int(m.group(3))
        hub = json.load(open(hp))
        wf = Path(a.eval_dir) / f"{tag}_whatif.json"
        wm = whatif_metrics(wf, micro) if wf.exists() else {}
        rows.append(
            {
                "tag": tag,
                "config": cfg_name,
                "seed": seed,
                "hub_h_star": hub["report"]["h_star"],
                "hub_inv_acc": hub["report"]["inv_acc"],
                "hub_act_sens": hub["report"]["action_sensitivity"],
                "hub_value_mse": hub["report"]["value_mse"],
                "hub_reward_mse": hub["stage0"]["reward_mse"],
                **{f"whatif_{k}": v for k, v in wm.items()},
            }
        )

    configs = {}
    for cfg_name in sorted({r["config"] for r in rows}):
        grp = [r for r in rows if r["config"] == cfg_name]
        cfg = {"n_seeds": len(grp)}
        for key in ["hub_inv_acc", "hub_act_sens", "hub_value_mse", "hub_reward_mse",
                    "whatif_spearman_value_120", "whatif_spearman_value_60",
                    "whatif_overlap_120", "whatif_overlap_60"]:
            vals = [r[key] for r in grp if key in r]
            if vals:
                cfg[key] = band(vals)
        cfg["h_star_counts"] = {int(s): sum(1 for r in grp if r["hub_h_star"] == s) for s in
                                sorted({r["hub_h_star"] for r in grp})}
        cfg["rank1_correct_frac"] = float(np.mean([r["whatif_wm_rank1_correct"] for r in grp if "whatif_wm_rank1_correct" in r]))
        configs[cfg_name] = cfg

    # 配对差值: 任意两个配置按 seed 对齐(配置数 >=2 时全部两两配对)
    diffs = {}
    by_seed = {}
    for r in rows:
        by_seed.setdefault(r["seed"], {})[r["config"]] = r
    names = sorted({r["config"] for r in rows})
    for key in ["hub_inv_acc", "hub_act_sens", "hub_value_mse",
                "whatif_spearman_value_120", "whatif_spearman_value_60",
                "whatif_overlap_120", "whatif_overlap_60"]:
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                na, nb = names[j], names[i]  # 后者减前者(名字序)
                aa, ab = [], []
                for sd, dd in by_seed.items():
                    if na in dd and nb in dd and key in dd[na] and key in dd[nb]:
                        aa.append(dd[na][key]); ab.append(dd[nb][key])
                if aa:
                    diffs[f"{na}_minus_{nb}_{key}"] = paired_ci(aa, ab)

    out = {"micro_truth": {a: v for a, v in micro.items()},
           "per_seed": rows, "configs": configs, "paired_diffs": diffs}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2, ensure_ascii=False)

    # 控制台简报
    print(f"{'tag':18s} {'H*':>3s} {'inv_acc':>7s} {'actSens':>8s} {'vmse':>6s} {'sp120':>6s} {'ov120':>6s} {'rank1ok':>7s}")
    for r in sorted(rows, key=lambda x: (x["config"], x["seed"])):
        print(f"{r['tag']:18s} {r['hub_h_star']:>3d} {r['hub_inv_acc']:>7.3f} {r['hub_act_sens']:>8.3f} "
              f"{r['hub_value_mse']:>6.3f} {r.get('whatif_spearman_value_120', float('nan')):>6.2f} "
              f"{r.get('whatif_overlap_120', float('nan')):>6.2f} {str(r.get('whatif_wm_rank1_correct')):>7s}")
    print("\n配对差值 (4000-1000), 95% CI:")
    for k, v in diffs.items():
        ci = f"[{v['ci_lo']:+.3f}, {v['ci_hi']:+.3f}]" if v["ci_lo"] is not None else "n/a"
        print(f"  {k:38s} mean {v['diff_mean']:+.3f}  CI {ci}")


if __name__ == "__main__":
    raise SystemExit(main())
