"""R3 筛查证据补充:recall@K、随机锚、break-even 成本模型(2026-09-24)。

回答评审 R3-W1 / DA-C2:筛查工作流的价值与召回后果在已有 10 候选 × 9 ep
演示数据上可以零成本量化,无需新采集。

数据源:
  真值锚点 = results_bim_wm_case.md §11.2 表(R04 采集,120 s 累计,
  逐候选 9 episode;reward120 均值±sd 与 evac120 人数两个真值口径并列);
  模型侧 = iterations/round_06/raw_eval/cf0_seed{0..4}_whatif.json
  (r06_cf0 组,即论文 §6.2 的 5 种子配置,逐候选 wm_value_mean)。

产出:
  逐种子与 rank-平均集成的 recall@K(K=1/3/5)、Spearman、Top-3 overlap、
  随机锚(解析值)、真值 bootstrap 稳定性引用、以及显式 break-even 模型
  N*(固定成本 / 每候选节省,三档复用次数)。

用法:
  python3 -m station_rl.screening_recall_breakeven --out <json>
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np

ROOT = Path("/Volumes/MacSSD/Library/Unreal Projects/Godot_HelloWord")
RAW = ROOT / "archive/2026-09-10/iterations/round_06/raw_eval"

# 真值锚点(§11.2 表逐字转录;reward 为主口径,evac120 为敏感性口径)
TRUTH_REWARD = {
    "east_bias": 46.1, "west_bias": 35.0, "north_outer_split": 34.8,
    "all_east": 34.7, "balanced_three_exits": 17.4, "all_west": 13.9,
    "static_nearest": 9.4, "avoid_north": 8.2, "cross_detour": 0.0,
    "all_north": -8.3,
}
TRUTH_EVAC = {
    "east_bias": 78.9, "west_bias": 73.6, "north_outer_split": 47.4,
    "all_east": 105.9, "balanced_three_exits": 27.9, "all_west": 106.0,
    "static_nearest": 14.0, "avoid_north": 12.4, "cross_detour": 0.0,
    "all_north": 106.1,
}
TRUTH_SD = {  # reward120 逐候选 sd(bootstrap 重采样用)
    "east_bias": 8.7, "west_bias": 5.9, "north_outer_split": 6.2,
    "all_east": 12.7, "balanced_three_exits": 5.0, "all_west": 8.8,
    "static_nearest": 2.8, "avoid_north": 1.9, "cross_detour": 0.0,
    "all_north": 1.8,
}
# D3 宽松口径:真值 bootstrap 排名 95% 重叠带(g10 final_report §12.1)
LOOSE_TOP = {"east_bias", "west_bias", "north_outer_split", "all_east"}


def ranks_desc(scores: dict) -> list:
    return [k for k, _ in sorted(scores.items(), key=lambda kv: -kv[1])]


def recall_at_k(pred_rank: list, truth_rank: list, k: int) -> float:
    top_t = set(truth_rank[:k])
    top_p = set(pred_rank[:k])
    return len(top_t & top_p) / k


def spearman(scores: dict, truth: dict) -> float:
    keys = sorted(truth)
    a = np.array([ranks_desc(scores).index(k) for k in keys], float)
    b = np.array([ranks_desc(truth).index(k) for k in keys], float)
    return float(np.corrcoef(a, b)[0, 1])


def top3_overlap(pred_rank: list, truth_rank: list) -> float:
    return len(set(pred_rank[:3]) & set(truth_rank[:3])) / 3.0


def bootstrap_rank1_prob(n=10000, seed=0) -> float:
    """真值锚点自身的 P(east_bias 为 rank-1):逐候选正态重采样。"""
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n):
        s = {k: TRUTH_REWARD[k] + rng.normal(0, TRUTH_SD[k])
             for k in TRUTH_REWARD}
        if ranks_desc(s)[0] == "east_bias":
            cnt += 1
    return cnt / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    seeds = {}
    for f in sorted(RAW.glob("cf0_seed*_whatif.json")):
        m = re.match(r"cf0_seed(\d)_whatif", f.name)
        d = json.load(open(f))
        scores = {c["id"]: float(c["wm_value_mean"]) for c in d["candidates"]}
        seeds[f"s{m.group(1)}"] = scores
    assert len(seeds) == 5, seeds.keys()

    truth_rank_r = ranks_desc(TRUTH_REWARD)
    truth_rank_e = ranks_desc(TRUTH_EVAC)

    per_seed = {}
    for name, scores in sorted(seeds.items()):
        pr = ranks_desc(scores)
        per_seed[name] = {
            "spearman_vs_reward": spearman(scores, TRUTH_REWARD),
            "spearman_vs_evac": spearman(scores, TRUTH_EVAC),
            "top3_overlap_reward": top3_overlap(pr, truth_rank_r),
            "top3_overlap_evac": top3_overlap(pr, truth_rank_e),
            "recall": {
                f"K{k}": {
                    "reward": recall_at_k(pr, truth_rank_r, k),
                    "evac": recall_at_k(pr, truth_rank_e, k),
                    "loose_band": len(set(pr[:k]) & LOOSE_TOP)
                    / min(k, len(LOOSE_TOP)) if k <= len(LOOSE_TOP) else
                    len(set(pr[:k]) & LOOSE_TOP) / len(LOOSE_TOP),
                } for k in (1, 3, 5)
            },
            "pred_top3": pr[:3],
            "rank1_correct_reward": pr[0] == truth_rank_r[0],
        }

    # rank-平均集成(d2_ensemble value__rank_avg 同式;rank 数升序=最优)
    names = sorted(seeds["s0"])
    avg_rank = {}
    for n in names:
        avg_rank[n] = np.mean([ranks_desc(s).index(n) + 1 for s in
                               seeds.values()])
    ens_rank = sorted(avg_rank, key=avg_rank.get)
    ens = {
        "pred_rank": ens_rank,
        "spearman_vs_reward": spearman({k: -v for k, v in avg_rank.items()},
                                       TRUTH_REWARD),
        "top3_overlap_reward": top3_overlap(ens_rank, truth_rank_r),
        "recall": {f"K{k}": {
            "reward": recall_at_k(ens_rank, truth_rank_r, k),
            "evac": recall_at_k(ens_rank, truth_rank_e, k),
        } for k in (1, 3, 5)},
        "d2_crosscheck_pred_top3": json.load(
            open(ROOT / "archive/2026-09-10/iterations/g10/d2_ensemble.json")
        )["groups"]["r06_cf0"]["methods"]["value__rank_avg"]["reward120"][
            "pred_topk"],
    }

    # 随机锚:10 选 K 的期望重合率(解析)
    def rand_anchor(k):
        return k * k / 10 / k  # E|A∩B|/k = k/10

    # break-even:固定成本(单建筑族一次) vs 每候选节省(筛查任务实测)
    truth_s_per_ep = 233 / 90            # R04 战役 2.59 s/ep
    per_cand_truth_s = 9 * truth_s_per_ep  # 9 ep/候选 = 23.3 s
    fixed_h = {"family_collection": 1.5, "wm_training_5seed": 13.0}
    fixed_s = sum(fixed_h.values()) * 3600

    def breakeven(reuse: int, k_shortlist: int = 3) -> float:
        save_s = per_cand_truth_s - 0.0075  # 每候选净节省(保守取 7.5 ms)
        return fixed_s / reuse / save_s + k_shortlist

    out = {
        "date": "2026-09-24",
        "todo": "R3(评审 R3-W1/DA-C2):recall@K + 随机锚 + break-even",
        "truth_calibers": {
            "reward120_primary": "120 s 累计 shaped reward 均值(§11.2 表,"
                                 "WM value 头同目标)",
            "evac120_sensitivity": "120 s 疏散人数(shaped reward 含出口"
                                   "均衡罚项,与 evac 口径排序不同,如实并列)",
        },
        "random_anchor": {f"K{k}": rand_anchor(k) for k in (1, 3, 5)},
        "truth_bootstrap": {
            "d3_reported_episode_bootstrap_p_rank1": 0.992,
            "normal_resample_approx_not_used": bootstrap_rank1_prob(),
            "loose_95pct_band": sorted(LOOSE_TOP),
        },
        "per_seed": per_seed,
        "ensemble_rank_avg": ens,
        "breakeven_model": {
            "measured": {
                "truth_campaign": "90 ep / 233 s = %.2f s/ep(hub,180 人,"
                                  "120 s)" % truth_s_per_ep,
                "per_candidate_truth_s": round(per_cand_truth_s, 1),
                "wm_ms_per_candidate": "6.5-7.6(whatif json 实测)",
                "fixed_cost_h": fixed_h,
            },
            "N_star_one_off_K3": round(breakeven(1), 0),
            "N_star_reuse10_K3": round(breakeven(10), 0),
            "N_star_reuse100_K3": round(breakeven(100), 0),
            "formula": "N* = 固定成本/(复用次数 × 每候选节省) + 入围集 K",
        },
    }
    with open(a.out, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in
                      ("random_anchor", "breakeven_model")},
                     ensure_ascii=False, indent=1))
    print("per-seed recall@3 (reward):",
          {s: v["recall"]["K3"]["reward"] for s, v in per_seed.items()})
    print("wrote", a.out)


if __name__ == "__main__":
    main()
