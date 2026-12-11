import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
from station_rl.intervention_events import (
    ARM_SPECS,
    assert_actual_action_events,
    build_matrix_report,
    exit_oscillations,
    response_strata,
)
from station_rl.sign_perception import sign_perception
from station_rl.sign_response import (
    _pair_errors,
    action_protocol_matches,
    assert_valid_pair,
    destination_latencies,
    load_rows,
    paired_prefix_equal,
    persistence_errors,
    repro_rows_equal,
)

HORIZONS = [0.5, 1.0, 2.0, 4.0, 6.0, 12.0, 30.0]
CHANGED = {"single_c0": ["sign_19"], "multi_c0": ["sign_13", "sign_16", "sign_19"]}


def main():
    root = REPO / "runs/intervention_event_v2_20261130"
    config = json.loads((root / "config.json").read_text())
    flip_t = float(config["flip_t"])
    layout = json.loads(Path(config["layout"]).read_text())
    sign_positions = {sign["id"]: sign["pos"] for sign in layout["signs"]}
    per_seed = []
    sources = []
    for arm in ARM_SPECS:
        for seed in config["seeds"]:
            paths = sorted((root / arm).glob(f"seed{seed}_rep*_t{config['seconds']:g}.jsonl"))
            if len(paths) != int(config["reps"]):
                raise RuntimeError(f"{arm} seed {seed}: expected {config['reps']} files, got {len(paths)}")
            rows_by_rep = [load_rows(path) for path in paths]
            allowed_sign_indices = ARM_SPECS[arm]["indices"] if arm in CHANGED else None
            repro = all(repro_rows_equal(rows_by_rep[0], other, flip_t, allowed_sign_indices) for other in rows_by_rep[1:])
            rows = rows_by_rep[0]
            if arm in CHANGED:
                baseline = load_rows(root / "static_c0" / paths[0].name)
                prefix = paired_prefix_equal(baseline, rows, flip_t)
                indices = ARM_SPECS[arm]["indices"]
                for path in paths:
                    if not action_protocol_matches(root / "static_c0" / path.with_suffix(".npz").name, path.with_suffix(".npz"), sign_indices=indices):
                        raise RuntimeError(f"action protocol failed: {arm}/{path.name}")
                    event_doc = json.loads(path.with_suffix(".event.json").read_text())
                    assert_actual_action_events(load_rows(path), event_doc["events"], flip_t)
            else:
                baseline = load_rows(root / "static_c6" / paths[0].name) if arm == "static_c0" else rows
                prefix = paired_prefix_equal(baseline, rows, flip_t, {"cooldown_remaining", "last_sign_read_sim_time", "last_destination_change_sim_time", "last_read_sign_id"}) if arm == "static_c0" else True
            assert_valid_pair(repro, prefix, seed)
            sources.extend(str(path.relative_to(REPO)) for path in paths)
            if arm in CHANGED:
                strata = response_strata(rows, flip_t, CHANGED[arm], "exit_s0", "exit_e1")
                latencies = destination_latencies(rows, flip_t, "exit_s0", "exit_e1")
                series = [{"t": float(a["t"]), **_pair_errors(a, b)} for a, b in zip(baseline, rows) if float(a["t"]) >= flip_t]
                persistence = persistence_errors([row for row in rows if float(row["t"]) >= flip_t], HORIZONS)
                flip_row = next(row for row in rows if float(row["t"]) == flip_t)
                perception = {sign_id: sign_perception(flip_row["persons"], sign_id, sign_positions[sign_id], "exit_e1") for sign_id in CHANGED[arm]}
            else:
                strata = {"responded": [], "no_contact": []}
                latencies = []
                series = [{"t": float(a["t"]), **_pair_errors(a, b)} for a, b in zip(baseline, rows) if float(a["t"]) >= flip_t] if arm == "static_c0" else []
                persistence = persistence_errors([row for row in rows if float(row["t"]) >= flip_t], HORIZONS)
                perception = {}
            per_seed.append({
                "arm": arm, "seed": int(seed), "repro_identical": repro, "prefix_equal": prefix,
                "strata": strata, "latencies_s": latencies, "oscillations": exit_oscillations(rows),
                "series": series, "persistence": persistence, "sign_perception": perception,
            })
    report = build_matrix_report(per_seed, sources, HORIZONS)
    (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    lines = [f"mechanism_pass={report['mechanism_pass']}"]
    for arm, summary in report["arm_summaries"].items():
        lines.append(f"{arm}: mechanism_pass={summary['mechanism_pass']}, responder_mean={summary['responder_mean']:.3f}, no_contact_mean={summary['no_contact_mean']:.3f}, oscillation_mean={summary['oscillation_mean']:.3f}")
        for item in summary["per_seed"]:
            strata = item["strata"]
            lines.append(f"  seed={item['seed']} responded={len(strata['responded'])} cooldown_blocked={len(strata.get('cooldown_blocked', []))} guidance_blocked={len(strata.get('guidance_blocked', []))} no_contact={len(strata['no_contact'])} oscillations={item['oscillations']}")
            for sign_id, perception in item["sign_perception"].items():
                lines.append(f"    {sign_id}: total={perception['total']} eligible={perception['eligible_count']} approaching15={perception['approaching_15']} cooldown={perception['cooldown_blocked']} guidance_cap={perception['guidance_blocked']} toward={perception['toward_count']} away={perception['away_count']} lateral={perception['lateral_count']} eta_mean={perception['eta_mean_s']}")
    (root / "report.txt").write_text("\n".join(lines) + "\n")
    _plot(report, root / "report.png")
    print("\n".join(lines), flush=True)


def _plot(report, path):
    plt.rcParams["font.family"] = ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(3, 2, figsize=(13, 11), dpi=140)
    seeds = sorted({item["seed"] for summary in report["arm_summaries"].values() for item in summary["per_seed"]})
    for ax, key, title in ((axes.flat[0], "responded", "改向人数"), (axes.flat[1], "no_contact", "始终未接触人数")):
        for arm, offset in (("single_c0", -0.18), ("multi_c0", 0.18)):
            rows = report["arm_summaries"][arm]["per_seed"]
            values = [len(next(item for item in rows if item["seed"] == seed)["strata"][key]) for seed in seeds]
            ax.bar(np.array(seeds) + offset, values, width=0.34, label=arm)
        ax.set_title(title)
        ax.set_xticks(seeds)
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
    ax = axes.flat[2]
    for arm in ARM_SPECS:
        summary = report["arm_summaries"][arm]
        values = [next(item for item in summary["per_seed"] if item["seed"] == seed)["oscillations"] for seed in seeds]
        ax.plot(seeds, values, marker="o", label=arm)
    ax.set_title("出口往返切换次数（6秒内）")
    ax.set_xticks(seeds)
    ax.legend()
    ax.grid(alpha=0.25)
    for ax, key, title in ((axes.flat[3], "intent_tv", "目的地分布总变差"), (axes.flat[4], "speed_mae", "速度平均绝对差 (m/s)"), (axes.flat[5], "density_mae", "密度平均绝对差 (人/m²)")):
        for arm, color in (("single_c0", "#1f77b4"), ("multi_c0", "#c0392b")):
            rows = report["arm_summaries"][arm]["per_seed"]
            times = sorted({row["t"] for item in rows for row in item["series"]})
            aligned = []
            for item in rows:
                lookup = {row["t"]: row[key] for row in item["series"]}
                aligned.append([lookup.get(t, np.nan) for t in times])
            with np.errstate(invalid="ignore"):
                values = np.nanmean(aligned, axis=0)
            ax.plot(times, values, label=arm, color=color)
        ax.axvline(20.0, color="black", ls="--", lw=1.0)
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle(f"干预事件矩阵（mechanism_pass={report['mechanism_pass']}）")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
