import numpy as np

from station_rl.train_cell_wm import _spearman


def fit_slopes(pred_tiers, true_tiers):
    if not pred_tiers or len(pred_tiers) != len(true_tiers):
        raise ValueError("校准预测与真值的档位必须非空且数量一致")
    slopes = []
    for h in range(len(pred_tiers[0])):
        pred = np.concatenate([tier[h] for tier in pred_tiers])
        true = np.concatenate([tier[h] for tier in true_tiers])
        denom = float(np.dot(pred, pred))
        slopes.append(float(np.dot(pred, true) / denom) if denom > 1e-12 else 1.0)
    return slopes


def scaled_metrics(pred, true, slopes, alpha=0.25):
    per_h, h_star = [], 0
    for h, (p, t, slope) in enumerate(zip(pred, true, slopes), start=1):
        p = np.asarray(p) * slope
        t = np.asarray(t)
        mse = float(np.mean((p - t) ** 2))
        var = float(np.var(t, ddof=1))
        ok = mse < alpha * max(var, 1e-12)
        per_h.append({
            "h": h, "cum_mse": mse, "cum_var": var,
            "cum_bias": float(np.mean(p - t)), "ok": ok,
            "alpha": float(alpha), "cum_r2": 1.0 - mse / max(var, 1e-12),
            "rho_all": _spearman(p, t), "slope": float(slope),
        })
        if ok and h_star == h - 1:
            h_star = h
    return {"h_star": h_star, "per_h": per_h}
