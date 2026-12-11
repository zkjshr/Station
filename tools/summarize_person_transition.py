import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from station_rl.person_transition_eval import evaluate_transition
from tools.train_person_transition import _load_cache, _subset, load_frozen_transition

CODE_FILES = [
    "python/station_rl/__init__.py",
    "python/station_rl/person_transition_data.py",
    "python/station_rl/person_transition_model.py",
    "python/station_rl/person_transition_eval.py",
    "python/station_rl/person_response_data.py",
    "python/station_rl/person_response_eval.py",
    "python/station_rl/intent_response_data.py",
    "python/station_rl/field_response_data.py",
    "python/station_rl/intervention_events.py",
    "python/station_rl/sign_perception.py",
    "python/station_rl/sign_response.py",
    "python/station_rl/person_to_grid.py",
    "python/station_rl/person_transition_cache.py",
    "python/station_rl/response_coverage.py",
    "python/station_rl/scheduled_events.py",
    "python/station_rl/spawn_distribution.py",
    "python/station_rl/hotspot_policies.py",
    "scripts/rl/intervention_event_recorder.gd",
    "tools/run_intervention_matrix_v3.py",
    "tools/merge_transition_caches.py",
    "tools/revise_event_evaluation.py",
    "tools/audit_response_coverage.py",
    "tools/train_person_transition.py",
    "tools/summarize_person_transition.py",
]


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _named_path(value):
    name, separator, path = value.partition("=")
    if not separator or not name or not path:
        raise ValueError("expected NAME=PATH")
    return name, Path(path)


def _check_schema(saved, metadata):
    mode = saved["config"].get("feature_mode")
    expected = {"person_transition_event_coupled_v2": 4,
                "person_transition_event_coupled_v1": 4,
                "person_transition_event_delay_v1": 4,
                "person_transition_event_v1": 4,
                "person_transition_v2": 3}.get(mode, 2)
    if metadata.get("schema_version") != expected:
        raise ValueError("checkpoint feature semantics do not match the cache schema")


def _evaluate_and_write(model, saved, mean, std, data, metadata, cache, directory, device):
    document = {
        "dataset": {"source_fingerprint": metadata["source_fingerprint"],
                    "sources": metadata["sources"], "rows": len(data["base"]),
                    "evaluation_revision": metadata.get("evaluation_revision", 1),
                    "data_sha256": _sha256(cache)},
        "config": saved["config"],
        "evaluation_protocol": "straight_through hard forward; union occupancy mask; active_weight=1-p_evac",
        "evaluation_device": device,
        "checkpoint": {"epoch": int(saved["epoch"]),
                       "best_val_loss": float(saved["best_val_loss"])},
        "test": evaluate_transition(model, data, mean, std, device=device),
    }
    directory.mkdir(parents=True, exist_ok=True)
    directory.joinpath("metrics.json").write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    return document


def _zero_effect_pair(data, first, second):
    families = [str(value) for value in data["family_names"]]
    if first not in families or second not in families:
        return []
    fields = ("current_position", "future_position", "current_velocity", "future_velocity",
              "current_target", "destination", "direct")
    result = []
    for seed in sorted(set(int(value) for value in data["seed"])):
        left = (data["seed"] == seed) & (data["family"] == families.index(first))
        right = (data["seed"] == seed) & (data["family"] == families.index(second))
        if not left.any() and not right.any():
            continue
        if left.sum() != right.sum():
            raise ValueError("zero-effect pair has unequal sample counts")
        keys_equal = all(np.array_equal(data[key][left], data[key][right])
                         for key in ("person_id", "current_t", "requested_horizon"))
        if not keys_equal:
            raise ValueError("zero-effect pair is not aligned by person, time and horizon")
        identical = {key: bool(np.array_equal(data[key][left], data[key][right])) for key in fields}
        zero_observed = all(identical.values()) and int(data["direct"][left].sum()) == 0
        result.append({"seed": seed, "families": [first, second],
                       "pairing_keys_equal": True, "identical_fields": identical,
                       "direct_positives": [int(data["direct"][left].sum()),
                                            int(data["direct"][right].sum())],
                       "zero_effect_observed": zero_observed,
                       "interpretation": "zero observed response; not evidence of direction generalization"
                       if zero_observed else "not a zero-effect pair"})
    return result


def _regression(path):
    if path is None:
        return {"status": "not_provided"}
    text = path.read_text()
    lines = [line for line in text.splitlines() if line.strip()]
    summary = lines[-1] if lines else ""
    result = {"path": str(path), "sha256": _sha256(path), "summary": summary,
              "status": "recorded" if re.search(r"\d+ passed", summary) else "not_passed"}
    for key in ("passed", "skipped", "xfailed", "failed"):
        match = re.search(rf"(\d+) {key}", summary)
        result[key] = int(match.group(1)) if match else 0
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--candidate", action="append", required=True, help="NAME=MODEL_DIRECTORY")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--original-data", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--zero-effect-pair", action="append", default=[], help="FAMILY_A=FAMILY_B")
    parser.add_argument("--regression-log", type=Path)
    args = parser.parse_args()
    metadata = json.loads(args.data.with_suffix(".meta.json").read_text())
    data = _load_cache(args.data)
    original = None
    if args.original_data is not None:
        original_metadata = json.loads(args.original_data.with_suffix(".meta.json").read_text())
        original = (_load_cache(args.original_data), original_metadata)
    zero_effect = []
    for pair in args.zero_effect_pair:
        first, second = pair.split("=", 1)
        zero_effect.extend(_zero_effect_pair(data, first, second))
    report = {
        "stage": "person_transition_probe",
        "pass": False,
        "candidate_advanced": None,
        "data": {"cache": str(args.data), "cache_sha256": _sha256(args.data),
                 "source_fingerprint": metadata["source_fingerprint"]["sha256"],
                 "sources": metadata["sources"],
                 "seeds": sorted(set(int(value) for value in data["seed"])),
                 "sampled_rows": len(data["base"]),
                 "groups": len(set(int(value) for value in data["group"])),
                 "direct_positives": int(data["direct"][data["direct_known"]].sum()),
                 "role": "diagnostic_after_review; not first-touch independent confirmation",
                 "evaluation_revision": metadata.get("evaluation_revision", 1)},
        "candidates": {}, "zero_effect_audit": zero_effect,
        "limitations": ["multistep rollout not evaluated",
                        "capacity-constrained local exit absorption not evaluated",
                        "unseen physical layout not evaluated",
                        "response delay modelling is candidate-specific; see response_delay_modelled"],
        "regression": _regression(args.regression_log),
        "reproduction": {"mode": "frozen_eval_only",
                         "command": shlex.join([sys.executable, *sys.argv])},
        "code_sha256": {name: _sha256(REPO / name) for name in CODE_FILES},
    }
    for value in args.candidate:
        name, directory = _named_path(value)
        if name in report["candidates"]:
            raise ValueError(f"duplicate candidate: {name}")
        model_path = directory / "model.pt"
        model_hash = _sha256(model_path)
        saved, model, mean, std = load_frozen_transition(model_path)
        _check_schema(saved, metadata)
        independent = _evaluate_and_write(
            model, saved, mean, std, data, metadata, args.data,
            directory / "independent_full_eval", args.device)
        record = {
            "model": str(model_path), "model_sha256": model_hash,
            "config": saved["config"], "epoch": int(saved["epoch"]),
            "evaluation_device": args.device,
            "independent_metrics": str(directory / "independent_full_eval/metrics.json"),
            "independent": independent["test"],
            "full_group_boundary": independent["test"]["full_group_boundary_constraint"],
        }
        if original is not None:
            original_data, original_metadata = original
            _check_schema(saved, original_metadata)
            original_document = {
                "dataset": {"source_fingerprint": original_metadata["source_fingerprint"],
                            "sources": original_metadata["sources"],
                            "rows": len(original_data["base"]),
                            "evaluation_revision": original_metadata.get("evaluation_revision", 1),
                            "data_sha256": _sha256(args.original_data)},
                "config": saved["config"],
                "evaluation_device": args.device,
                "evaluation_protocol": "straight_through hard forward; union occupancy mask; active_weight=1-p_evac",
                "checkpoint": {"epoch": int(saved["epoch"]),
                               "best_val_loss": float(saved["best_val_loss"])},
            }
            for split in ("val", "test"):
                subset = _subset(original_data, split)
                if len(subset["base"]):
                    original_document[split] = evaluate_transition(
                        model, subset, mean, std, device=args.device)
            original_dir = directory / "full_eval"
            original_dir.mkdir(parents=True, exist_ok=True)
            original_dir.joinpath("metrics.json").write_text(
                json.dumps(original_document, indent=2, allow_nan=False) + "\n")
            record["development_metrics"] = str(original_dir / "metrics.json")
            record["development_cache"] = str(args.original_data)
            record["development_val"] = original_document.get("val")
            record["development_test"] = original_document.get("test")
            record["seed13_targeted_val"] = original_document.get("val", {}).get("person", {}).get("seed=13")
            record["seed14_targeted_test"] = original_document.get("test", {}).get("person", {}).get("seed=14")
        if _sha256(model_path) != model_hash:
            raise RuntimeError("frozen model changed during evaluation")
        report["candidates"][name] = record
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / "independent_metrics.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, record in report["candidates"].items():
        print(name, "probe_pass", record["independent"]["verdict"]["pass"], flush=True)
    print("PERSON_TRANSITION_SUMMARY_DONE", output, flush=True)


if __name__ == "__main__":
    main()
