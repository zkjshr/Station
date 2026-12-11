import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
from station_rl.sign_response import (
    _pair_errors,
    action_protocol_matches,
    assert_valid_pair,
    build_mechanism_report,
    destination_latencies,
    load_rows,
    paired_prefix_equal,
    persistence_errors,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=REPO / "runs/sign_response_pilot_20261130")
    parser.add_argument("--horizons", default="0.5,1,2,4,6")
    args = parser.parse_args()
    root = args.root.resolve()
    config = json.loads((root / "config.json").read_text())
    flip_t = float(config["flip_t"])
    sample_s = float(config["sample_seconds"])
    horizons = [float(value) for value in args.horizons.split(",")]
    per_seed = []
    source_files = []
    for seed in config["seeds"]:
        arm_data = {}
        for arm in ("static", "flip"):
            paths = sorted((root / arm).glob(f"seed{seed}_rep*_t{config['seconds']:g}.jsonl"))
            if len(paths) != int(config["reps"]):
                raise RuntimeError(f"{arm} seed {seed}: expected {config['reps']} files, got {len(paths)}")
            raw = [path.read_bytes() for path in paths]
            rows = load_rows(paths[0])
            arm_data[arm] = {"paths": paths, "raw": raw, "rows": rows}
            source_files.extend(str(path.relative_to(REPO)) for path in paths)
        repro = all(raw == arm_data[arm]["raw"][0] for arm in ("static", "flip") for raw in arm_data[arm]["raw"])
        static_rows = arm_data["static"]["rows"]
        flip_rows = arm_data["flip"]["rows"]
        prefix_equal = paired_prefix_equal(static_rows, flip_rows, flip_t)
        assert_valid_pair(repro, prefix_equal, seed)
        static_npz = [path.with_suffix(".npz") for path in arm_data["static"]["paths"]]
        flip_npz = [path.with_suffix(".npz") for path in arm_data["flip"]["paths"]]
        if not all(action_protocol_matches(a, b) for a, b in zip(static_npz, flip_npz)):
            raise RuntimeError(f"seed {seed}: invalid static/flip action protocol")
        if len(static_rows) != len(flip_rows):
            raise RuntimeError(f"seed {seed}: static/flip row counts differ")
        series = []
        for older, newer in zip(static_rows, flip_rows):
            if float(older["t"]) < flip_t:
                continue
            if older["t"] != newer["t"]:
                raise RuntimeError(f"seed {seed}: static/flip timestamps differ")
            series.append({"t": float(older["t"]), **_pair_errors(older, newer)})
        intent_onset = next((row["t"] for row in series if row["intent_tv"] > 0.0), None)
        motion_onset = next((row["t"] for row in series if any(row[key] > 0.0 for key in ("speed_mae", "vx_mae", "vz_mae", "density_mae"))), None)
        post_static = [row for row in static_rows if float(row["t"]) >= flip_t]
        post_flip = [row for row in flip_rows if float(row["t"]) >= flip_t]
        per_seed.append({
            "seed": int(seed),
            "responders": len(destination_latencies(flip_rows, flip_t, "exit_s0", "exit_e1")),
            "latencies_s": destination_latencies(flip_rows, flip_t, "exit_s0", "exit_e1"),
            "repro_identical": repro,
            "prefix_equal": prefix_equal,
            "intent_onset_s": intent_onset,
            "motion_onset_s": motion_onset,
            "series": series,
            "persistence": {
                "static": persistence_errors(post_static, horizons),
                "flip": persistence_errors(post_flip, horizons),
            },
        })
    report = build_mechanism_report(per_seed, source_files, sample_s, horizons, flip_t)
    (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    _plot(report, root / "report.png")
    lines = [
        f"mechanism_pass={report['mechanism_pass']}",
        f"改向人数（8种子均值）={report['responder_mean']:.2f}",
        f"改向延迟均值={report['latency_mean_s']:.3f}s",
        "种子,改向人数,目的地首个差异s,运动首个差异s,前缀一致,复现一致",
    ]
    for seed in per_seed:
        lines.append(f"{seed['seed']},{seed['responders']},{seed['intent_onset_s']},{seed['motion_onset_s']},{seed['prefix_equal']},{seed['repro_identical']}")
    for horizon in horizons:
        static_intent = np.mean([seed["persistence"]["static"][horizon]["intent_tv"] for seed in per_seed])
        flip_intent = np.mean([seed["persistence"]["flip"][horizon]["intent_tv"] for seed in per_seed])
        static_speed = np.mean([seed["persistence"]["static"][horizon]["speed_mae"] for seed in per_seed])
        flip_speed = np.mean([seed["persistence"]["flip"][horizon]["speed_mae"] for seed in per_seed])
        lines.append(f"h={horizon}: intent static/flip={static_intent:.6f}/{flip_intent:.6f}; speed static/flip={static_speed:.6f}/{flip_speed:.6f}")
    (root / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def _plot(report, path):
    plt.rcParams["font.family"] = ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(3, 2, figsize=(13, 11), dpi=140)
    metrics = [
        ("intent_tv", "目的地分布总变差"),
        ("speed_mae", "速度平均绝对差 (m/s)"),
        ("vx_mae", "vx 平均绝对差 (m/s)"),
        ("vz_mae", "vz 平均绝对差 (m/s)"),
        ("density_mae", "密度平均绝对差 (人/m²)"),
    ]
    for ax, (key, title) in zip(axes.flat, metrics):
        for seed in report["per_seed"]:
            series = seed["series"]
            ax.plot([row["t"] for row in series], [row[key] for row in series], color="#999999", alpha=0.35, lw=0.8)
        times = [row["t"] for row in report["per_seed"][0]["series"]]
        mean = np.mean([[row[key] for row in seed["series"]] for seed in report["per_seed"]], axis=0)
        ax.plot(times, mean, color="#c0392b", lw=2.0, label="8种子均值")
        ax.axvline(report["flip_t"], color="black", ls="--", lw=1.0)
        ax.set_title(title)
        ax.set_xlabel("模拟时间 (s)")
        ax.grid(alpha=0.25)
    ax = axes.flat[5]
    horizons = report["horizons_s"]
    for arm, color in (("static", "#1f77b4"), ("flip", "#c0392b")):
        values = [np.mean([seed["persistence"][arm][h]["intent_tv"] for seed in report["per_seed"]]) for h in horizons]
        ax.plot(horizons, values, marker="o", color=color, label=arm)
    ax.set_title("持续性基线：目的地场误差")
    ax.set_xlabel("预测时域 (s)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.suptitle(f"改牌响应机制（mechanism_pass={report['mechanism_pass']}）", fontsize=15)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
