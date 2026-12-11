import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SANDBOX = REPO / "runs/rvo_sfm_deterministic_20261130/_sandbox"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--out", type=Path, default=REPO / "runs/intervention_event_v2_20261130")
    parser.add_argument("--port", type=int, default=13001)
    parser.add_argument("--sandbox", type=Path, default=DEFAULT_SANDBOX)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.sandbox = args.sandbox.resolve()
    recorder = REPO / "scripts/rl/intervention_event_recorder.gd"
    if not recorder.is_file():
        raise FileNotFoundError(f"intervention recorder missing: {recorder}")
    sys.path.insert(0, str(args.sandbox / "python"))
    import station_rl
    from station_rl import collect_data
    station_rl.__path__.insert(0, str(REPO / "python/station_rl"))
    from station_rl.intervention_events import ARM_SPECS, action_events_for_arm, fixed_arm_spec
    from station_rl.sign_response import action_protocol_matches, load_rows
    if not Path(collect_data.__file__).resolve().is_relative_to(args.sandbox):
        raise RuntimeError("collect_data must come from sandbox")
    layout = args.sandbox / "runs/collection_sight/layouts_v11/hot_block.json"
    if not layout.is_file():
        raise FileNotFoundError(layout)
    args.out.mkdir(parents=True, exist_ok=True)
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    config = {
        "seeds": seeds, "reps": args.reps, "seconds": args.seconds,
        "flip_t": 20.0, "pedestrians": 500, "time_scale": 1.0,
        "arms": {name: {"cooldown": spec["cooldown"], "indices": spec["indices"]} for name, spec in ARM_SPECS.items()},
        "layout": str(layout), "sandbox": str(args.sandbox), "record_cells": False,
    }
    (args.out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    for key in list(os.environ):
        if key.startswith(("WM_", "STATION_")):
            os.environ.pop(key)
    os.environ.update({
        "STATION_GODOT_ARGS": "--script " + str(recorder),
        "STATION_DISABLE_ANIM": "1",
        "STATION_STUCK_REASSIGN": "0",
        "STATION_AVOID": "rvo",
        "WM_INTERVENTION_FLIP_T": "20.0",
        "WM_INTERVENTION_MAX_T": str(args.seconds),
    })
    for seed in seeds:
        for rep in range(args.reps):
            for arm, spec in ARM_SPECS.items():
                directory = args.out / arm
                directory.mkdir(parents=True, exist_ok=True)
                tag = f"seed{seed}_rep{rep}_t{args.seconds:g}"
                jsonl = directory / f"{tag}.jsonl"
                npz = directory / f"{tag}.npz"
                event_path = directory / f"{tag}.event.json"
                if jsonl.exists() and npz.exists() and event_path.exists():
                    print("skip", arm, tag, flush=True)
                    continue
                if jsonl.exists() or npz.exists() or event_path.exists():
                    raise RuntimeError(f"partial output exists: {arm}/{tag}")
                events = action_events_for_arm(arm, 20.0)
                policy = spec.get("policy") or fixed_arm_spec(spec["indices"])
                os.environ.update({
                    "STATION_SIGN_READ_COOLDOWN": str(spec["cooldown"]),
                    "WM_INTERVENTION_OUT": str(jsonl),
                    "WM_INTERVENTION_EVENTS": json.dumps(events, separators=(",", ":")),
                    "STATION_GODOT_LOG": str(directory / f"godot_{tag}.log"),
                })
                event_path.write_text(json.dumps({"arm": arm, "policy": policy, "events": events}, ensure_ascii=False, indent=2) + "\n")
                started = time.time()
                collect_data.collect(
                    str(npz), layout_paths=[str(layout)], episodes_per=1, seed=seed,
                    max_pedestrians=500, base_port=args.port, policies=[policy],
                    T=max(1, int(args.seconds / 2)), n_instances=1, action_repeat=1,
                    record_cells=False, cell="intervention_event_v2",
                    scene_path="stages/station/station_train.tscn", time_scale=1.0,
                    max_episode_time=args.seconds,
                )
                if not jsonl.is_file() or jsonl.stat().st_size == 0:
                    raise RuntimeError(f"intervention recorder produced no JSONL: {jsonl}")
                rows = load_rows(jsonl)
                print("done", arm, tag, f"rows={len(rows)}", f"{time.time() - started:.1f}s", flush=True)
    for seed in seeds:
        for rep in range(args.reps):
            tag = f"seed{seed}_rep{rep}_t{args.seconds:g}"
            if args.seconds > 20.0:
                for arm, indices in (("single_c0", (6,)), ("multi_c0", (2, 3, 6))):
                    if not action_protocol_matches(args.out / "static_c0" / f"{tag}.npz", args.out / arm / f"{tag}.npz", sign_indices=indices):
                        raise RuntimeError(f"invalid action protocol: {arm}/{tag}")
            with np.load(args.out / "static_c6" / f"{tag}.npz", allow_pickle=True) as a, np.load(args.out / "static_c0" / f"{tag}.npz", allow_pickle=True) as b:
                if not np.array_equal(a["actions"], b["actions"]):
                    raise RuntimeError(f"static action mismatch: {tag}")
    print("INTERVENTION_MATRIX_DONE", flush=True)


if __name__ == "__main__":
    main()
