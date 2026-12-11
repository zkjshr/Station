import math
import statistics

T_CRITICAL_DF4 = 2.7764451051977987
REQUIRED_SEEDS = frozenset({0, 5, 17, 42, 888})
REQUIRED_PROTOCOL = {"alpha": 0.25, "k": 10, "n_windows": 4,
                     "n_rows": 0, "seed": 0}


def summarize_evaluations(evaluations):
    if not evaluations:
        raise ValueError("至少需要一个评估 JSON")
    if len(evaluations) != 5:
        raise ValueError("成功门汇总严格要求五个种子")
    if set(evaluations) != REQUIRED_SEEDS:
        raise ValueError("成功门要求训练种子 0/5/17/42/888")
    seed_order = list(evaluations)
    protocols = {tuple(doc["protocol"].get(field) for field in REQUIRED_PROTOCOL)
                 for doc in evaluations.values()}
    if len(protocols) != 1:
        raise ValueError("评估协议不一致，禁止混合汇总")
    protocol = protocols.pop()
    if protocol != tuple(REQUIRED_PROTOCOL.values()):
        raise ValueError("成功门协议要求 alpha=0.25、k=10、n_windows=4、"
                         "n_rows=0、seed=0")
    alpha, k, n_windows, n_rows, evaluation_seed = protocol
    first = next(iter(evaluations.values()))
    tiers = list(first["tiers"])
    if any(set(doc["tiers"]) != set(tiers) for doc in evaluations.values()):
        raise ValueError("各评估 JSON 的档位集合不一致")

    out = {}
    for tier in tiers:
        docs = [evaluations[seed]["tiers"][tier] for seed in seed_order]
        h_values = [int(doc["exit_H"]) for doc in docs]
        h1_values = [float(doc["exit_h1_rel"]) for doc in docs]
        row = {
            "exit_H_per_seed": h_values,
            "exit_H_median": statistics.median(h_values),
            "exit_H_mean": statistics.mean(h_values),
            "h1_rel_per_seed": h1_values,
            "h1_rel_median": statistics.median(h1_values),
            "h1_rel_mean": statistics.mean(h1_values),
        }
        n = len(h_values)
        for prefix, values in (("exit_H", h_values), ("h1_rel", h1_values)):
            mean = statistics.mean(values)
            half_width = (T_CRITICAL_DF4 * statistics.stdev(values) / math.sqrt(n)
                          if n > 1 else 0.0)
            row[f"{prefix}_ci95"] = [mean - half_width, mean + half_width]
        row["gate_pass"] = (row["exit_H_median"] >= 5
                            and row["exit_H_ci95"][0] > 0)
        out[tier] = row

    out["_meta"] = {
        "seed_order": seed_order,
        "n_seeds": len(seed_order),
        "alpha": alpha,
        "k": k,
        "n_windows": n_windows,
        "n_rows": n_rows,
        "evaluation_seed": evaluation_seed,
        "df": len(seed_order) - 1,
        "t_critical": T_CRITICAL_DF4,
        "ci95": "mean +/- t_critical * sample_sd / sqrt(n_seeds)",
    }
    return out
