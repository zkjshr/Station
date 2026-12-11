import numpy as np
import torch

from station_rl.cell_world_model import wm_step
from station_rl.train_cell_wm import (DEFAULT_K, _CellsView, _spearman,
                                      _spearman_within, episode_exit_throughput,
                                      make_batch, noise_floor)


@torch.no_grad()
def cumulative_exit_ensemble_metrics(wms, data, k=DEFAULT_K, n_rows=0, seed=0,
                                     n_windows=4, alpha=None,
                                     graph_cache: bool = False,
                                     return_predictions: bool = False):
    if not wms:
        raise ValueError("集成评估至少需要一个模型")
    if any(not getattr(wm, "exit_head", False) for wm in wms):
        raise ValueError("集成评估要求所有模型开启 exit_head")
    if any(getattr(wm, "exit_arrivals", False) for wm in wms):
        raise ValueError("暂不支持 exit_arrivals 集成")
    if data.get("noise_protocol", "legacy_coarse") != "legacy_coarse":
        raise ValueError("集成评估暂不支持严格副本噪声协议")

    thr_total = episode_exit_throughput(data)
    if "groups" in data:
        nf_e, _ = noise_floor(np.cumsum(thr_total[:, :k], axis=1), data["groups"])
    else:
        nf_e = np.full(k, np.nan)
    if alpha is None:
        a_e = np.where(np.isfinite(nf_e), np.maximum(0.25, 2.0 * nf_e), 0.25)
    else:
        a_e = np.full(k, float(alpha)) if np.isscalar(alpha) else np.asarray(alpha)

    geo = getattr(wms[0], "geo_feat", False)
    if any(bool(getattr(wm, "geo_feat", False)) != bool(geo) for wm in wms):
        raise ValueError("集成模型的 geo_feat 配置必须一致")
    view = _CellsView(data, graph_cache=graph_cache, geo=geo)
    N = len(data["sel"])
    lay_row = np.asarray([int(data["layout_idx"][int(i)]) for i in data["sel"]])
    pred_cum = [[[] for _ in wms] for _ in range(k)]
    true_cum = [[] for _ in range(k)]
    lay_seen = []
    rng = np.random.default_rng(seed)

    for _ in range(n_windows):
        rows = (np.arange(N) if not n_rows
                else rng.choice(N, size=min(n_rows, N), replace=False))
        t0 = int(rng.integers(0, max(1, data["T_use"] - k)))
        lay_seen.append(lay_row[rows])
        batch = make_batch(view, data, rows, t0, k, geo=geo,
                           graph_cache=graph_cache)
        cum_t = torch.zeros(len(rows))
        for h in range(k):
            cum_t = cum_t + torch.as_tensor(
                thr_total[rows, t0 + h + 1], dtype=torch.float32)
            true_cum[h].append(cum_t.clone())

        batch_scale = batch.get("scale")
        for mi, wm in enumerate(wms):
            z = wm.encode_state(batch["steps"][0][0])
            cum_p = torch.zeros(len(rows))
            for h in range(k):
                c, hctx = wm.encode_ctx(batch["steps"][h][1])
                z, _, _, _ = wm_step(wm, z, c, hctx, batch["steps"][h][1],
                                     batch_scale)
                pred_e = wm.decode_exits(z, hctx, batch["steps"][h][1])
                em = torch.as_tensor(batch["steps"][h][1]["exit_mask"])
                cum_p = cum_p + (pred_e[..., 1] * em).sum(-1)
                pred_cum[h][mi].append(cum_p.clone())

    per_h, h_star = [], 0
    pred_mean = []
    lay_all = np.concatenate(lay_seen)
    for h in range(k):
        p = torch.stack([torch.cat(model_pred) for model_pred in pred_cum[h]]).mean(0)
        t = torch.cat(true_cum[h])
        pred_mean.append(p)
        mse, var = float(((p - t) ** 2).mean()), float(t.var())
        ok = mse < float(a_e[h]) * max(var, 1e-12)
        per_h.append({
            "h": h + 1, "cum_mse": mse, "cum_var": var,
            "cum_bias": float((p - t).mean()), "ok": ok,
            "alpha": float(a_e[h]),
            "noise_floor": float(nf_e[h]) if np.isfinite(nf_e[h]) else None,
            "cum_r2": 1.0 - mse / max(var, 1e-12),
            "rho_all": _spearman(p.detach().cpu().numpy(), t.cpu().numpy()),
            "rho_layout": _spearman_within(p.detach().cpu().numpy(), t.cpu().numpy(),
                                           lay_all)})
        if ok and h_star == h:
            h_star = h + 1
    out = {"h_star": h_star, "per_h": per_h,
           "alpha": [float(x) for x in a_e], "n_models": len(wms)}
    if return_predictions:
        out["pred_cum"] = [p.detach().cpu().numpy() for p in pred_mean]
        out["true_cum"] = [torch.cat(true_cum[h]).detach().cpu().numpy()
                           for h in range(k)]
    return out
