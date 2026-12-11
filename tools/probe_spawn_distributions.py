"""只reset/observe，验证出生分布机制后才允许策略对照。"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

from station_rl.cell_state import cells_to_raster
from station_rl.spawn_distribution import SCENARIOS, initial_distribution_metrics
from station_rl.vec_env import VecEnv

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LAYOUTS = ROOT / "runs/spawn_distribution_comparison/layouts"
DEFAULT_OUT = ROOT / "runs/spawn_distribution_comparison/probes"
SCENE = "stages/station/station_train.tscn"


def mechanism_gate(scenario, records):
    errors = []
    if not records:
        return ["empty mechanism records"]
    for row in records:
        seed = row.get("seed", "?")
        metrics = row["metrics"] if "metrics" in row else row
        values = [metrics[key] for key in ("total_people", "peak_density", "top10_share")]
        if not all(math.isfinite(float(value)) for value in values):
            errors.append(f"seed{seed} nonfinite metrics")
            continue
        if abs(metrics["total_people"] - 500.0) > 0.01:
            errors.append(f"seed{seed} total={metrics['total_people']}")
        if scenario != "uniform":
            if metrics["peak_density"] < 1.0:
                errors.append(f"seed{seed} peak={metrics['peak_density']}")
            if metrics["top10_share"] < 0.55:
                errors.append(f"seed{seed} top10={metrics['top10_share']}")
    return errors


def spatial_gate(scenario, seeds, records):
    if records is None:
        return ["missing spatial gate"]
    by_seed = {}
    for record in records:
        seed = int(record["seed"])
        if seed in by_seed:
            return [f"duplicate spatial seed{seed}"]
        by_seed[seed] = record
    errors = []
    for seed in seeds:
        if seed not in by_seed:
            errors.append(f"missing spatial seed{seed}")
            continue
        record = by_seed[seed]
        first = float(record["first_share"])
        second = float(record["second_share"])
        if int(record["total"]) != 500 or not all(math.isfinite(v) for v in (first, second)):
            errors.append(f"spatial seed{seed} invalid population/share")
            continue
        if scenario == "single_peak":
            if first < 0.70 or first - second < 0.45:
                errors.append(f"spatial seed{seed} single={first}/{second}")
        elif scenario == "dual_peak":
            if first < 0.50 or second < 0.25:
                errors.append(f"spatial seed{seed} dual={first}/{second}")
        elif scenario == "uniform":
            if first >= 0.15 or second >= 0.15 or abs(first - second) >= 0.10:
                errors.append(f"spatial seed{seed} uniform={first}/{second}")
    return errors


def _observe(layout_path, seed, port, venv_factory):
    venv = venv_factory(n_instances=1, base_port=port, layout_path=layout_path,
                        scene_path=SCENE, time_scale=4.0, max_episode_time=900.0)
    try:
        venv.envs[0].reset(seed=seed, options={"max_pedestrians": 500})
        cells = venv.envs[0].observe_cells()
        return cells_to_raster(cells)["raster"]
    finally:
        venv.close()


def probe_layout(layout_path, scenario, seeds, venv_factory=VecEnv,
                 base_port=12100, repeat=True, spatial_records=None):
    layout_path = os.path.abspath(os.fspath(layout_path))
    records = []
    first_raster = None
    for index, seed in enumerate(seeds):
        raster = _observe(layout_path, seed, base_port + index, venv_factory)
        if index == 0:
            first_raster = raster.copy()
        records.append({"seed": int(seed),
                        "metrics": initial_distribution_metrics(raster)})
    repeat_exact = None
    if repeat and seeds:
        repeated = _observe(layout_path, seeds[0], base_port + len(seeds), venv_factory)
        repeat_exact = bool((repeated == first_raster).all())
    errors = mechanism_gate(scenario, records)
    errors.extend(spatial_gate(scenario, seeds, spatial_records))
    if repeat_exact is not True:
        errors.append("repeat initial raster required and must match")
    return {
        "scenario": scenario,
        "layout": layout_path,
        "layout_sha256": hashlib.sha256(Path(layout_path).read_bytes()).hexdigest(),
        "protocol": {"seeds": list(seeds), "max_pedestrians": 500,
                     "time_scale": 4.0, "max_episode_time": 900.0,
                     "reset_only": True},
        "records": records,
        "spatial_records": spatial_records,
        "repeat_exact": repeat_exact,
        "gate_pass": not errors,
        "gate_errors": errors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layouts-dir", default=str(DEFAULT_LAYOUTS))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--spatial-dir", default=str(DEFAULT_OUT / "spatial"))
    parser.add_argument("--seeds", default="0,5,17,42,888")
    parser.add_argument("--scenarios", default=",".join(SCENARIOS))
    parser.add_argument("--base-port", type=int, default=12100)
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    scenarios = [value for value in args.scenarios.split(",") if value.strip()]
    if not seeds or not scenarios:
        raise SystemExit("seeds/scenarios 不能为空")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    failed = []
    for index, scenario in enumerate(scenarios):
        spatial_records = []
        for seed in seeds:
            path = Path(args.spatial_dir) / f"{scenario}_s{seed}.json"
            spatial_records.append(json.loads(path.read_text()))
        report = probe_layout(Path(args.layouts_dir) / f"{scenario}.json",
                              scenario, seeds, base_port=args.base_port + 20 * index,
                              spatial_records=spatial_records)
        path = out / f"{scenario}.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=1,
                                   allow_nan=False))
        for row in report["records"]:
            metrics = row["metrics"]
            print("SPAWN_PROBE", scenario, row["seed"],
                  "N", round(metrics["total_people"], 3),
                  "peak", round(metrics["peak_density"], 3),
                  "top10", round(metrics["top10_share"], 4), flush=True)
        print("SPAWN_GATE", scenario, report["gate_pass"],
              report["gate_errors"], "repeat", report["repeat_exact"], flush=True)
        if not report["gate_pass"]:
            failed.append(scenario)
    if failed:
        raise SystemExit("出生分布机制门失败: " + ",".join(failed))


if __name__ == "__main__":
    main()
