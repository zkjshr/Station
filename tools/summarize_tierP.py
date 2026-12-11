"""从多个 checkpoint 评估 JSON 重算逐种子统计与 H* 成功门。"""
import argparse
import json
from pathlib import Path

from station_rl.tierp_summary import summarize_evaluations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True,
                        metavar="SEED=JSON", help="按目标 seed 顺序重复提供")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluations = {}
    sources = []
    for item in args.input:
        seed_text, path_text = item.split("=", 1)
        seed = int(seed_text)
        if seed in evaluations:
            raise ValueError(f"seed {seed} 重复")
        path = Path(path_text).resolve()
        doc = json.loads(path.read_text())
        evaluations[seed] = doc
        sources.append({"seed": seed, "path": str(path),
                        "model": doc.get("model"), "label": doc.get("label")})

    out = summarize_evaluations(evaluations)
    out["_meta"]["sources"] = sources
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for tier, row in out.items():
        if tier.startswith("_"):
            continue
        print(f"{tier}: H*={row['exit_H_per_seed']} median={row['exit_H_median']} "
              f"CI95={row['exit_H_ci95']} gate_pass={row['gate_pass']}")
    print(f"SUMMARY_DONE {args.output.resolve()}")


if __name__ == "__main__":
    main()
