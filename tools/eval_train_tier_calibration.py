"""仅用训练人数档逐 h 拟合出口吞吐斜率，并评估未见目标档。"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from station_rl.cell_state import EXIT_QUEUE_NPZ_COL, EXIT_THR_NPZ_COL
from station_rl.cell_world_model import load_cell_wm
from station_rl.tierp_calibration import fit_slopes, scaled_metrics
from station_rl.train_cell_wm import load_cells_data
from station_rl.wm_ensemble import cumulative_exit_ensemble_metrics

BASE = ROOT / "runs" / "collection_v2"
PEDS = {"p500": 500, "p1000": 1000, "p2000": 2000,
        "p3000": 3000, "p4000": 4000, "p5000": 5000}


def predict(wm, tag):
    data = load_cells_data(str(BASE / f"{tag}_P" / "data_P.npz"), k=10)
    scale = np.ones(data["npz"]["cells_exits"].shape[-1], np.float64)
    scale[[EXIT_QUEUE_NPZ_COL, EXIT_THR_NPZ_COL]] = PEDS[tag]
    data["npz"]["cells_exits"] = (
        data["npz"]["cells_exits"].astype(np.float64) * scale).astype(np.float32)
    data["cell"] = tag
    return cumulative_exit_ensemble_metrics(
        [wm], data, k=10, n_rows=0, seed=0, alpha=0.25,
        graph_cache=True, return_predictions=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", default="")
    parser.add_argument("--calibration-tiers", nargs="+",
                        default=["p1000", "p2000", "p3000", "p4000"],
                        choices=list(PEDS))
    parser.add_argument("--target-tier", default="p5000", choices=list(PEDS))
    args = parser.parse_args()
    if args.target_tier in args.calibration_tiers:
        raise ValueError("目标档不得参与校准，避免测试信息泄漏")

    wm = load_cell_wm(str(args.model.resolve()))
    calibration = {tag: predict(wm, tag) for tag in args.calibration_tiers}
    target = predict(wm, args.target_tier)
    slopes = fit_slopes([calibration[tag]["pred_cum"] for tag in args.calibration_tiers],
                        [calibration[tag]["true_cum"] for tag in args.calibration_tiers])
    calibrated = scaled_metrics(target["pred_cum"], target["true_cum"], slopes,
                                alpha=0.25)
    raw_h1 = target["per_h"][0]["cum_mse"] / max(target["per_h"][0]["cum_var"], 1e-12)
    cal_h1 = calibrated["per_h"][0]["cum_mse"] / max(
        calibrated["per_h"][0]["cum_var"], 1e-12)
    out = {
        "model": str(args.model.resolve()),
        "label": args.label or args.model.resolve().parent.name,
        "calibration_tiers": args.calibration_tiers,
        "target_tier": args.target_tier,
        "protocol": {"alpha": 0.25, "k": 10, "n_windows": 4, "n_rows": 0,
                     "seed": 0, "slope": "per-h least squares through origin"},
        "slopes": slopes,
        "raw": {"exit_H": target["h_star"], "exit_h1_rel": raw_h1,
                "exit_h9_rho": target["per_h"][-1]["rho_all"],
                "per_h": target["per_h"]},
        "calibrated": {"exit_H": calibrated["h_star"], "exit_h1_rel": cal_h1,
                       "exit_h9_rho": calibrated["per_h"][-1]["rho_all"],
                       "per_h": calibrated["per_h"]},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"slopes={[round(x, 4) for x in slopes]}")
    print(f"raw_H={target['h_star']} calibrated_H={calibrated['h_star']} "
          f"raw_h1={raw_h1:.3f} calibrated_h1={cal_h1:.3f}")
    print(f"CALIBRATION_DONE {args.output.resolve()}")


if __name__ == "__main__":
    main()
