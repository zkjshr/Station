#!/usr/bin/env python3
"""What-if 候选的 WM 排序 vs 微观真值排序(只读评估, G9 Round03+ 通用)。

与 summarize_bim_case.py 的区别:
- 候选集合不再硬编码 3 个, 候选 id 与 fixed@ 臂的映射直接从 whatif.json
  的 candidates[].id / actions 推出(臂序按 stress-arms 顺序, 与采集 meta 同源)。
- Top-3 overlap 不再硬编码 1.0, 而是用全部候选的微观真值排序计算。
- Spearman 同时给"全部候选"和"WM Top-3 内部"两种口径, 并列 60s/120s/疏散 三个真值指标。
- 不写任何训练/仿真文件, 只读取 npz/meta/whatif.json, 输出一个 summary json。
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np


def avg_ranks(x):
    """平均秩(ties get average rank), 最大值得 rank 1(降序)。"""
    x = np.asarray(x, dtype=float)
    order = np.argsort(-x, kind="mergesort")
    ranks = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        ranks[order[i : j + 1]] = avg
        i = j + 1
    return ranks


def spearman(a, b):
    """a, b: dict key->value(值越大越好的原始指标)。返回带 tie 校正的 Spearman rho。"""
    keys = sorted(set(a) & set(b))
    ra = avg_ranks([a[k] for k in keys])
    rb = avg_ranks([b[k] for k in keys])
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def overlap_topn(a_best, b_best, n=3):
    sa, sb = set(a_best[:n]), set(b_best[:n])
    return len(sa & sb) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--micro", required=True, help="micro npz 路径(eval_only 采集)")
    ap.add_argument("--whatif", required=True, help="bim_wm_case_eval.py whatif 输出 json")
    ap.add_argument("--micro-wall-s", type=float, required=True, help="微观采集总墙钟秒(用于耗时比)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    micro_path = Path(a.micro)
    what_path = Path(a.whatif)
    d = np.load(micro_path)
    meta = json.load(open(micro_path.with_suffix(".meta.json")))
    maxped = float(meta["config"]["max_pedestrians"])
    wm = json.load(open(what_path))

    # whatif.json: candidate id -> actions(list[int]); 推出 fixed@ 臂名
    id_by_arm = {}
    actions_by_id = {}
    for c in wm["candidates"]:
        arm = "fixed@" + "+".join(str(int(x)) for x in c["actions"])
        id_by_arm[arm] = c["id"]
        actions_by_id[c["id"]] = [int(x) for x in c["actions"]]

    records = []
    for i in range(len(d["length"])):
        L = int(d["length"][i])
        arm = str(d["arm_per_episode"][i])
        if arm not in id_by_arm:
            raise ValueError(f"臂 {arm} 不在 whatif 候选集中")
        rw = d["rewards"][i, :L]
        records.append(
            {
                "candidate_id": id_by_arm[arm],
                "fixed_spec": arm,
                "episode_seed_index": int(i),
                "length_macro": L,
                "cum_reward_10_macro": float(rw[:10].sum()),
                "cum_reward_120s": float(rw.sum()),
                # cells_exits 列4 = 累计吸收人数比例, 乘 max_pedestrians 还原人数
                "evacuated_120s": float(d["cells_exits"][i, L - 1, :3, 4].sum() * maxped),
            }
        )

    cids = [c["id"] for c in wm["candidates"]]
    summary = []
    for cid in cids:
        vals = [r for r in records if r["candidate_id"] == cid]
        if not vals:
            raise ValueError(f"候选 {cid} 没有微观 episode")
        summary.append(
            {
                "candidate_id": cid,
                "actions": actions_by_id[cid],
                "n": len(vals),
                "cum_reward_10_macro_mean": float(np.mean([v["cum_reward_10_macro"] for v in vals])),
                "cum_reward_10_macro_sd": float(np.std([v["cum_reward_10_macro"] for v in vals], ddof=1)) if len(vals) > 1 else 0.0,
                "cum_reward_120s_mean": float(np.mean([v["cum_reward_120s"] for v in vals])),
                "cum_reward_120s_sd": float(np.std([v["cum_reward_120s"] for v in vals], ddof=1)) if len(vals) > 1 else 0.0,
                "evacuated_120s_mean": float(np.mean([v["evacuated_120s"] for v in vals])),
                "evacuated_120s_sd": float(np.std([v["evacuated_120s"] for v in vals], ddof=1)) if len(vals) > 1 else 0.0,
            }
        )

    micro_keys = {
        "60s_reward": "cum_reward_10_macro_mean",
        "120s_reward": "cum_reward_120s_mean",
        "evac": "evacuated_120s_mean",
    }
    for mkey, field in micro_keys.items():
        ordered = sorted(summary, key=lambda x: x[field], reverse=True)
        for rank, row in enumerate(ordered, 1):
            row[f"micro_rank_by_{mkey}"] = rank

    wm_by_id = {c["id"]: c for c in wm["candidates"]}
    for row in summary:
        row["wm_value_mean"] = wm_by_id[row["candidate_id"]]["wm_value_mean"]
        row["wm_roll_reward_mean"] = wm_by_id[row["candidate_id"]]["wm_roll_reward_mean"]
        row["wm_rank_by_value"] = wm_by_id[row["candidate_id"]]["wm_rank_by_value"]
        row["wm_rank_by_roll_reward"] = wm_by_id[row["candidate_id"]]["wm_rank_by_roll_reward"]

    wm_value = {r["candidate_id"]: r["wm_value_mean"] for r in summary}
    wm_roll = {r["candidate_id"]: r["wm_roll_reward_mean"] for r in summary}
    micro = {
        mkey: {r["candidate_id"]: r[field] for r in summary}
        for mkey, field in micro_keys.items()
    }

    wm_top3 = sorted(summary, key=lambda x: x["wm_rank_by_value"])[:3]
    wm_top3_ids = [r["candidate_id"] for r in wm_top3]

    metrics = {}
    for mkey in micro_keys:
        micro_ordered = sorted(summary, key=lambda x: x[f"micro_rank_by_{mkey}"])
        micro_top3_ids = [r["candidate_id"] for r in micro_ordered[:3]]
        metrics[f"top3_overlap_value_vs_{mkey}"] = overlap_topn(wm_top3_ids, micro_top3_ids, 3)
        metrics[f"micro_top3_by_{mkey}"] = micro_top3_ids
        metrics[f"spearman_value_vs_{mkey}_all"] = spearman(wm_value, micro[mkey])
        metrics[f"spearman_roll_vs_{mkey}_all"] = spearman(wm_roll, micro[mkey])
        # WM top-3 内部口径(与 G7 旧脚本可比)
        sub = set(wm_top3_ids)
        metrics[f"spearman_value_vs_{mkey}_wm_top3"] = spearman(
            {k: v for k, v in wm_value.items() if k in sub},
            {k: v for k, v in micro[mkey].items() if k in sub},
        )

    n_cand = len(summary)
    n_eps = len(records)
    wm_total_ms = wm["ctx_encode_total_ms"] + wm["rollout_total_ms"]
    micro_per_candidate_s = a.micro_wall_s / n_cand
    wm_per_candidate_s = (wm_total_ms / 1000.0) / n_cand
    out = {
        "source_npz": str(micro_path.resolve()),
        "source_whatif": str(what_path.resolve()),
        "checkpoint": wm.get("checkpoint"),
        "max_pedestrians": maxped,
        "candidate_count": n_cand,
        "micro_episode_count": n_eps,
        "micro_wall_time_s": a.micro_wall_s,
        "wm_candidate_total_ms": wm_total_ms,
        "wm_candidate_ms_mean": wm["candidate_ms_mean"],
        "speedup_micro_vs_wm_per_candidate": micro_per_candidate_s / wm_per_candidate_s if wm_per_candidate_s > 0 else None,
        "wm_top3_by_value": wm_top3_ids,
        "metrics": metrics,
        "records": records,
        "summary": summary,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2, ensure_ascii=False)
    print(a.out)
    print(json.dumps({k: v for k, v in metrics.items() if "overlap" in k or "spearman" in k}, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
