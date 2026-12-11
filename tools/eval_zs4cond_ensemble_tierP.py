"""zs4cond 五检查点集成:逐 h 平均出口预测后再计算累计吞吐 H*。"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from station_rl.cell_state import EXIT_QUEUE_NPZ_COL, EXIT_THR_NPZ_COL
from station_rl.cell_world_model import load_cell_wm
from station_rl.train_cell_wm import load_cells_data
from station_rl.wm_ensemble import cumulative_exit_ensemble_metrics

BASE = ROOT / "runs" / "collection_v2"
SEEDS = [42, 0, 5, 17, 888]
MODELS = [BASE / f"models_zs4cond_s{seed}" / "cell_wm.pt" for seed in SEEDS]
TIERS = [("p500", 500), ("p1000", 1000), ("p2000", 2000),
         ("p3000", 3000), ("p5000", 5000)]
OUT = BASE / "zs4cond_5seed_ensemble_eval_20261112.json"

wms = [load_cell_wm(str(path)) for path in MODELS]
out = {
    "model": "zs4cond_5seed_ensemble",
    "seed_order": SEEDS,
    "models": [str(path.relative_to(ROOT)) for path in MODELS],
    "protocol": {
        "k": 10, "n_windows": 4, "n_rows": 0, "seed": 0,
        "alpha": 0.25, "graph_cache": True,
        "aggregation": "mean exit throughput across models at each rollout step before cumulative H*",
        "exit_unit": "P-grid queue/throughput channels multiplied by max_ped",
    },
    "tiers": {},
}

for tag, mp in TIERS:
    t0 = time.time()
    data = load_cells_data(str(BASE / f"{tag}_P" / "data_P.npz"), k=10)
    unit_scale = np.ones(data["npz"]["cells_exits"].shape[-1], np.float64)
    unit_scale[[EXIT_QUEUE_NPZ_COL, EXIT_THR_NPZ_COL]] = mp
    data["npz"]["cells_exits"] = (
        data["npz"]["cells_exits"].astype(np.float64) * unit_scale
    ).astype(np.float32)
    data["cell"] = tag
    ex = cumulative_exit_ensemble_metrics(
        wms, data, k=10, n_rows=0, seed=0, alpha=0.25, graph_cache=True)
    h1 = ex["per_h"][0]["cum_mse"] / max(ex["per_h"][0]["cum_var"], 1e-12)
    out["tiers"][tag] = {
        "exit_H": ex["h_star"],
        "exit_h1_rel": h1,
        "exit_h9_rho": ex["per_h"][-1]["rho_all"],
        "exit_per_h": ex["per_h"],
    }
    print(f"{tag}: exit_H*={ex['h_star']} h1_rel={h1:.3f} "
          f"h9_rho={ex['per_h'][-1]['rho_all']:.3f} "
          f"seconds={time.time() - t0:.1f}", flush=True)

out["date"] = "2026-11-12"
OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(f"EVAL_DONE {OUT.relative_to(ROOT)}")
