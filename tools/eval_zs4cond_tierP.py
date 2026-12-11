"""按统一绝对人数口径评估一个 checkpoint 的指定 P 格档位。"""
import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from station_rl.cell_state import EXIT_QUEUE_NPZ_COL, EXIT_THR_NPZ_COL
from station_rl.cell_world_model import load_cell_wm
from station_rl.train_cell_wm import cumulative_metrics, load_cells_data

BASE = ROOT / "runs" / "collection_v2"
TIER_CHOICES = ["p500", "p1000", "p2000", "p3000", "p5000"]
TIER_PEDS = {f"p{ped}": ped for ped in (500, 1000, 2000, 3000, 5000)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", default="")
    parser.add_argument("--tiers", nargs="+", choices=TIER_CHOICES,
                        default=TIER_CHOICES)
    parser.add_argument("--alpha", type=float, default=0.25)
    args = parser.parse_args()
    model = args.model.resolve()
    output = args.output.resolve()
    wm = load_cell_wm(str(model))
    wm.eval()
    out = {
        "model": str(model),
        "label": args.label or model.parent.name,
        "protocol": {"k": 10, "n_windows": 4, "n_rows": 0, "seed": 0,
                     "alpha": args.alpha, "graph_cache": True,
                     "exit_unit": "P-grid queue/throughput multiplied by max_ped"},
        "tiers": {},
    }

    for tag in args.tiers:
        mp = TIER_PEDS[tag]
        data = load_cells_data(str(BASE / f"{tag}_P" / "data_P.npz"), k=10)
        unit_scale = np.ones(data["npz"]["cells_exits"].shape[-1], np.float64)
        unit_scale[[EXIT_QUEUE_NPZ_COL, EXIT_THR_NPZ_COL]] = mp
        data["npz"]["cells_exits"] = (
            data["npz"]["cells_exits"].astype(np.float64) * unit_scale
        ).astype(np.float32)
        data["cell"] = tag
        cum = cumulative_metrics(wm, data, k=10, n_rows=0, seed=0,
                                 alpha=args.alpha, graph_cache=True)
        ex = cum.get("exit", {})
        h1 = (ex["per_h"][0]["cum_mse"] / max(ex["per_h"][0]["cum_var"], 1e-12)
              if ex.get("per_h") else None)
        h9rho = ex["per_h"][-1].get("rho_all") if ex.get("per_h") else None
        out["tiers"][tag] = {
            "reward_H": cum["h_star"], "exit_H": ex.get("h_star"),
            "exit_h1_rel": h1, "exit_h9_rho": h9rho,
            "reward_per_h": cum["per_h"], "exit_per_h": ex.get("per_h"),
        }
        print(f"{tag}: reward_H*={cum['h_star']} exit_H*={ex.get('h_star')} "
              f"h1_rel={h1 if h1 is None else round(h1, 3)} "
              f"h9_rho={h9rho if h9rho is None else round(h9rho, 3)}",
              flush=True)

    out["date"] = datetime.date.today().isoformat()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"EVAL_DONE {output}")


if __name__ == "__main__":
    main()
