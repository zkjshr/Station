import argparse
import hashlib
import json
from pathlib import Path
import shlex
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from station_rl.response_coverage import audit_response_coverage

CODE_FILES = [
    "python/station_rl/response_coverage.py",
    "python/station_rl/field_response_data.py",
    "python/station_rl/intent_response_data.py",
    "python/station_rl/intervention_events.py",
    "python/station_rl/person_response_data.py",
    "python/station_rl/person_transition_data.py",
    "python/station_rl/sign_perception.py",
    "python/station_rl/sign_response.py",
    "tools/audit_response_coverage.py",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", default=[
        "runs/intervention_event_v2_20261130", "runs/intervention_matrix_v3"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--families", nargs="+")
    parser.add_argument("--horizons", nargs="+", type=float, default=[0.5, 1.0, 2.0, 4.0, 6.0, 12.0, 30.0])
    parser.add_argument("--offsets", nargs="+", type=float,
                        default=[0.0, 0.2, 0.5, 1.0, 2.0, 4.0, 6.0, 10.0, 15.0, 30.0])
    parser.add_argument("--person-cap", type=int, default=40)
    args = parser.parse_args()
    result = audit_response_coverage(
        args.sources, args.horizons, args.offsets, seeds=args.seeds,
        families=args.families, person_cap=args.person_cap)
    result["reproduction"] = {"command": shlex.join([sys.executable, *sys.argv])}
    result["code_sha256"] = {
        name: hashlib.sha256((REPO / name).read_bytes()).hexdigest() for name in CODE_FILES}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for row in result["by_horizon"]:
        print("h", row["requested_horizon"], "people", row["sampled_people"],
              "known", row["direct_known"], "direct", row["direct"],
              "eligible", row["eligible"], "no_contact", row["no_contact"],
              "event_delay", row["event_delay_mean"], flush=True)
    print("RESPONSE_COVERAGE_DONE", args.out, flush=True)


if __name__ == "__main__":
    main()
