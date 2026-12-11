"""固定 50/50 平均两个 CellWorldModel checkpoint。"""
import argparse

from station_rl.checkpoint_soup import average_checkpoint_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", required=True)
    parser.add_argument("--second", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    average_checkpoint_files(args.first, args.second, args.output)
    print(f"SOUP_DONE {args.output}")


if __name__ == "__main__":
    main()
