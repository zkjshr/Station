import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SANDBOX = REPO / "runs/rvo_sfm_deterministic_20261130/_sandbox"
FAMILIES = ("time10_single19", "time35_single19", "multi_seq", "reverse_single5",
            "reverse_covered", "multi_seq_covered", "reverse_w2_n3", "reverse_s0_n3")


def events_for_arm(events, arm):
    if arm == "static":
        return []
    if arm == "first_only":
        first_t = float(events[0]["effective_t"])
        return [event for event in events if float(event["effective_t"]) == first_t]
    if arm == "intervention":
        return list(events)
    raise ValueError(f"unknown arm: {arm}")


def resolve_run_layout(args):
    layout = args.layout if args.layout is not None else args.sandbox / "runs/collection_sight/layouts_v11/hot_block.json"
    layout = layout.resolve()
    if args.pedestrians <= 0:
        raise ValueError("pedestrians must be positive")
    return layout, int(args.pedestrians)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--families", default=",".join(FAMILIES))
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--out", type=Path, default=REPO / "runs/intervention_matrix_v3")
    parser.add_argument("--port", type=int, default=13101)
    parser.add_argument("--sandbox", type=Path, default=DEFAULT_SANDBOX)
    parser.add_argument("--layout", type=Path)
    parser.add_argument("--pedestrians", type=int, default=500)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--include-first-only", action="store_true")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.sandbox = args.sandbox.resolve()
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    families = [value for value in args.families.split(",") if value.strip()]
    unknown = set(families) - set(FAMILIES)
    if unknown:
        raise ValueError(f"unknown event families: {sorted(unknown)}")
    if args.reps < 1 or args.seconds <= 0.0:
        raise ValueError("reps and seconds must be positive")
    recorder = REPO / "scripts/rl/intervention_event_recorder.gd"
    layout, pedestrians = resolve_run_layout(args)
    if not recorder.is_file() or not layout.is_file():
        raise FileNotFoundError("recorder or layout is missing")
    sys.path.insert(0, str(args.sandbox / "python"))
    import station_rl
    station_rl.__path__.append(str(REPO / "python/station_rl"))
    from station_rl import collect_data
    from station_rl.intervention_events import response_strata
    from station_rl.scheduled_events import (
        materialize_events,
        scheduled_rows_equal,
        validate_observed_schedule,
        validate_scheduled_actions,
    )
    from station_rl.sign_perception import sign_perception
    from station_rl.sign_response import load_rows, paired_prefix_equal
    if not Path(collect_data.__file__).resolve().is_relative_to(args.sandbox):
        raise RuntimeError("collect_data must come from sandbox")
    geometry = json.loads(layout.read_text())
    sign_positions = {sign["id"]: sign["pos"] for sign in geometry["signs"]}
    event_configs = {
        family: json.loads((args.out / "events" / f"{family}.json").read_text())
        for family in families
    }
    schedules = {family: materialize_events(events, geometry) for family, events in event_configs.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    config = {
        "seeds": seeds, "reps": args.reps, "seconds": args.seconds,
        "pedestrians": pedestrians, "time_scale": 1.0, "cooldown": 0.0,
        "guidance_limit": 3, "families": families, "event_configs": event_configs,
        "effective_events": schedules, "layout": str(layout),
        "sandbox": str(args.sandbox), "record_cells": False,
        "control_step_s": 2.0, "include_first_only": args.include_first_only,
    }
    (args.out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    if not args.audit_only:
        for key in list(os.environ):
            if key.startswith(("WM_", "STATION_")):
                os.environ.pop(key)
        os.environ.update({
            "STATION_GODOT_ARGS": "--script " + str(recorder),
            "STATION_DISABLE_ANIM": "1",
            "STATION_STUCK_REASSIGN": "0",
            "STATION_AVOID": "rvo",
            "STATION_SIGN_READ_COOLDOWN": "0",
            "WM_INTERVENTION_MAX_T": str(args.seconds),
        })
        for seed in seeds:
            for rep in range(args.reps):
                for family in families:
                    events = schedules[family]
                    sample_times = [event["effective_t"] for event in events]
                    for arm in (("static", "intervention", "first_only") if args.include_first_only else ("static", "intervention")):
                        directory = args.out / family / arm
                        directory.mkdir(parents=True, exist_ok=True)
                        tag = f"seed{seed}_rep{rep}_t{args.seconds:g}"
                        jsonl = directory / f"{tag}.jsonl"
                        npz = directory / f"{tag}.npz"
                        event_path = directory / f"{tag}.event.json"
                        if jsonl.exists() and npz.exists() and event_path.exists():
                            print("skip", family, arm, tag, flush=True)
                            continue
                        if jsonl.exists() or npz.exists() or event_path.exists():
                            raise RuntimeError(f"partial output exists: {family}/{arm}/{tag}")
                        actual_events = events_for_arm(events, arm)
                        policy_events = [{"t": event["t"], "sign_id": event["sign_id"],
                                          "target_exit": event["new_target"]}
                                         for event in actual_events]
                        policy = ("schedule@" + json.dumps(policy_events, separators=(",", ":"))
                                  if arm != "static" else "static_nearest")
                        sample_times = [event["effective_t"] for event in events]
                        os.environ.update({
                            "WM_INTERVENTION_OUT": str(jsonl),
                            "WM_INTERVENTION_EVENTS": json.dumps(actual_events, separators=(",", ":")),
                            "WM_INTERVENTION_SAMPLE_TIMES": json.dumps(sample_times, separators=(",", ":")),
                            "WM_INTERVENTION_FLIP_T": str(sample_times[0]),
                            "STATION_GODOT_LOG": str(directory / f"godot_{tag}.log"),
                        })
                        event_path.write_text(json.dumps({
                            "family": family, "arm": arm, "seed": seed, "rep": rep,
                            "policy": policy, "events": actual_events,
                            "sample_times": sample_times,
                        }, ensure_ascii=False, indent=2) + "\n")
                        started = time.time()
                        collect_data.collect(
                            str(npz), layout_paths=[str(layout)], episodes_per=1, seed=seed,
                            max_pedestrians=pedestrians, base_port=args.port, policies=[policy],
                            T=max(1, int(args.seconds / 2)), n_instances=1, action_repeat=1,
                            record_cells=False, cell="intervention_matrix_v3",
                            scene_path="stages/station/station_train.tscn", time_scale=1.0,
                            max_episode_time=args.seconds,
                        )
                        if not jsonl.is_file() or jsonl.stat().st_size == 0:
                            raise RuntimeError(f"intervention recorder produced no JSONL: {jsonl}")
                        print("done", family, arm, tag,
                              f"{time.time() - started:.1f}s", flush=True)
    report = audit(args.out, seeds, args.reps, families, args.seconds, schedules,
                   geometry, sign_positions, load_rows, paired_prefix_equal, scheduled_rows_equal,
                   validate_scheduled_actions, validate_observed_schedule,
                   response_strata, sign_perception)
    (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    lines = ["family seed rep prefix_equal repro_identical event effective_t observed_t eligible responded no_contact"]
    for row in report["pairs"]:
        for coverage in row["coverage"]:
            lines.append(
                f"{row['family']} {row['seed']} {row['rep']} {row['prefix_equal']} "
                f"{row['repro_identical']} {coverage['sign_id']} {coverage['effective_t']:g} "
                f"{coverage['observed_t']:g} {coverage['eligible_count']} {coverage['responded']} {coverage['no_contact']}")
    (args.out / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print("INTERVENTION_MATRIX_V3_DONE", flush=True)


def audit(root, seeds, reps, families, seconds, schedules, geometry, sign_positions,
          load_rows, paired_prefix_equal, scheduled_rows_equal, validate_scheduled_actions,
          validate_observed_schedule, response_strata, sign_perception):
    pairs = []
    for family in families:
        for seed in seeds:
            for rep in range(reps):
                tag = f"seed{seed}_rep{rep}_t{seconds:g}"
                static_jsonl = root / family / "static" / f"{tag}.jsonl"
                intervention_jsonl = root / family / "intervention" / f"{tag}.jsonl"
                static_rows = load_rows(static_jsonl)
                intervention_rows = load_rows(intervention_jsonl)
                events = schedules[family]
                first_t = events[0]["effective_t"]
                prefix = paired_prefix_equal(static_rows, intervention_rows, first_t)
                if not prefix:
                    raise RuntimeError(f"paired prefix mismatch: {family}/{tag}")
                if rep > 0:
                    previous = f"seed{seed}_rep0_t{seconds:g}.jsonl"
                    if static_rows != load_rows(static_jsonl.with_name(previous)):
                        raise RuntimeError(f"static repeat mismatch: {family}/{tag}")
                    if not scheduled_rows_equal(
                            intervention_rows, load_rows(intervention_jsonl.with_name(previous)), events):
                        raise RuntimeError(f"intervention repeat mismatch: {family}/{tag}")
                sign_ids = list(static_rows[0]["cells"]["sign_ids"])
                exit_ids = list(static_rows[0]["cells"]["exit_ids"])
                with np.load(static_jsonl.with_suffix(".npz"), allow_pickle=True) as static_npz, \
                        np.load(intervention_jsonl.with_suffix(".npz"), allow_pickle=True) as intervention_npz:
                    initial_targets = static_npz["actions"][0, 0].copy()
                    validate_observed_schedule(static_rows, [], initial_targets=initial_targets)
                    observed_events = validate_observed_schedule(
                        intervention_rows, events, initial_targets=initial_targets)
                    validate_scheduled_actions(
                        static_npz["actions"], static_npz["length"],
                        intervention_npz["actions"], intervention_npz["length"],
                        events, sign_ids, exit_ids)
                coverage = []
                for event in observed_events:
                    effective_t = float(event["effective_t"])
                    before = [row for row in intervention_rows if float(row["t"]) < effective_t]
                    if not before:
                        raise RuntimeError(f"missing pre-event row: {family}/{tag}/{event['sign_id']}")
                    perception = sign_perception(
                        before[-1]["persons"], event["sign_id"],
                        sign_positions[event["sign_id"]], event["new_target"])
                    strata = response_strata(
                        intervention_rows, effective_t, [event["sign_id"]],
                        event["old_target"], event["new_target"])
                    coverage.append({
                        **event, "eligible_count": perception["eligible_count"],
                        "coverage_count": perception["total"],
                        "approaching_15": perception["approaching_15"],
                        "responded": len(strata["responded"]),
                        "late_contact_responded": len(strata["late_contact_responded"]),
                        "no_contact": len(strata["no_contact"]),
                        "guidance_blocked": len(strata["guidance_blocked"]),
                        "other_unresponded": len(strata["other_unresponded"]),
                        "same_target": len(strata["same_target"]),
                    })
                pairs.append({
                    "family": family, "seed": seed, "rep": rep,
                    "prefix_equal": prefix, "repro_identical": True,
                    "coverage": coverage,
                })
    return {
        "seconds": seconds, "seeds": list(seeds), "reps": reps,
        "families": list(families), "pair_count": len(pairs), "pairs": pairs,
        "family_summaries": {
            family: {
                "responded_mean": float(np.mean([
                    event["responded"] for pair in pairs if pair["family"] == family
                    for event in pair["coverage"]])) if pairs else 0.0,
                "zero_response_events": sum(
                    event["responded"] == 0 for pair in pairs if pair["family"] == family
                    for event in pair["coverage"]),
            } for family in families
        },
    }


if __name__ == "__main__":
    main()
