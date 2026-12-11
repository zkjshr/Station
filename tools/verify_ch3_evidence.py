#!/usr/bin/env python3
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))

from station_rl.ch3_evidence import validate_evidence


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="runs/ch3_current/mainline_manifest.json")
    ap.add_argument("--summary", default="runs/ch3_current/eval/summary.json")
    ap.add_argument("--allow-negative", action="store_true",
                    help="允许结构完整的负结果；不执行 H*/inv_acc 目标门")
    a = ap.parse_args()
    with open(a.manifest, encoding="utf-8") as f:
        manifest = json.load(f)
    with open(a.summary, encoding="utf-8") as f:
        summary = json.load(f)
    result = validate_evidence(manifest, summary, require_targets=not a.allow_negative)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
