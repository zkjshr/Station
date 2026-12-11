import argparse
from pathlib import Path

from tools.run_sign_content_comparison import collect_scheme


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", required=True)
    parser.add_argument("--wm", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--base-port", type=int, required=True)
    parser.add_argument("--seeds", default="1,2,3,4,6")
    parser.add_argument("--max-episode-time", type=float, default=900.0)
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    for seed in seeds:
        collect_scheme(Path(args.out) / "schemes", args.layout,
                       "stages/station/station_train.tscn",
                       f"wm_dynamic@{args.wm}", seed, 500, 4.0,
                       args.max_episode_time, args.base_port)
        print("COLLECTED_EXTRA wm_dynamic", seed, flush=True)
    for seed in seeds:
        collect_scheme(Path(args.out) / "reverse8/schemes", args.layout,
                       "stages/station/station_train.tscn",
                       "fork@balanced>static_nearest>8", seed, 500, 4.0,
                       args.max_episode_time, args.base_port)
        print("COLLECTED_EXTRA reverse8", seed, flush=True)


if __name__ == "__main__":
    main()
