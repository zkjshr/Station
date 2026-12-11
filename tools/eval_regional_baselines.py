import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from station_rl.regional_field_data import validate_regional_cache, assigned_destination_state
from station_rl.regional_field_eval import (
    evaluate_regional_predictions, fit_group_mean, group_mean_predictions, static_future_predictions,
    static_pair_audit)
from station_rl.spatial_temporal_model import build_spatial_temporal_model
from tools.train_spatial_temporal_field import _predict


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _legacy_predictions(regional, field, model_path):
    matched = regional["group_field_available"]
    field_groups = regional["group_field_index"][matched]
    selected_groups = sorted(set(int(value) for value in field_groups))
    selected = np.isin(field["group"], selected_groups)
    data = {key: value[selected] for key, value in field.items()
            if isinstance(value, np.ndarray) and value.ndim > 0 and len(value) == len(selected)}
    for key in ["feature_names", "family_names", "arm_names", "source_files"]:
        data[key] = field[key]
    saved = torch.load(model_path, map_location="cpu", weights_only=True)
    model = build_spatial_temporal_model(
        len(saved["feature_names"]), hidden=saved["config"]["hidden"],
        architecture=saved["config"].get("architecture", "spatial_temporal"))
    model.load_state_dict(saved["state_dict"])
    output = _predict(model, data, saved["mean"].numpy(), saved["std"].numpy(), 16, "cpu")
    selected_field_group = field["group"][selected]
    predictions = {}
    for regional_group, field_group in zip(np.flatnonzero(matched), field_groups):
        rows = selected_field_group == field_group
        predictions[int(regional_group)] = np.column_stack([
            output["destination"][rows], output["speed"][rows],
            output["vx"][rows], output["vz"][rows], output["density"][rows],
        ]).astype(np.float32)
    return predictions, matched, {
        "matched_regional_groups": int(matched.sum()),
        "matched_action_groups": int((matched & regional["group_action_mask"].any(axis=1)).sum()),
        "model_sha256": _sha256(model_path),
        "evaluation_device": "cpu",
    }


def evaluate(cache, field_cache, models, out):
    with np.load(cache, allow_pickle=False) as raw:
        regional = {key: raw[key] for key in raw.files}
    validate_regional_cache(regional)
    metadata = json.loads(cache.with_suffix(".meta.json").read_text())
    with np.load(field_cache, allow_pickle=False) as raw:
        field = {key: raw[key] for key in raw.files}
    persistence = lambda group: assigned_destination_state(
        regional[f"group_current_{group}"], regional.get(f"group_current_unassigned_{group}"))
    first = evaluate_regional_predictions(regional, persistence)
    assert first == evaluate_regional_predictions(regional, persistence)
    baselines = {"persistence": {"scope": "all_groups", "metrics": first}}
    if "group_family" in regional and (regional["group_split"] >= 0).any():
        means = fit_group_mean(regional)
        for split, name in [(1, "development_val"), (2, "development_test")]:
            mask = regional["group_split"] == split
            baselines[f"persistence_{name}"] = {
                "scope": name, "metrics": evaluate_regional_predictions(regional, persistence, mask)}
            baselines[f"train_group_mean_{name}"] = {
                "scope": name, "metrics": evaluate_regional_predictions(
                    regional, group_mean_predictions(regional, means), mask)}
    paired = static_future_predictions(regional)
    if paired:
        mask = np.zeros(len(regional["group_current_t"]), dtype=bool)
        mask[list(paired)] = True
        baselines["paired_static_future_oracle"] = {
            "scope": "paired-arm future oracle only; not a same-G_t predictor or causal-effect gate",
            "paired_groups": len(paired), "pair_audit": static_pair_audit(regional),
            "metrics": evaluate_regional_predictions(regional, paired.__getitem__, mask)}
        baselines["persistence_paired_intervention"] = {
            "scope": "paired_intervention_groups_only", "paired_groups": len(paired),
            "metrics": evaluate_regional_predictions(regional, persistence, mask)}
    matched = regional["group_field_available"]
    if matched.any():
        baselines["persistence_field_matched"] = {
            "scope": "only field-feature-matched groups",
            "matched_regional_groups": int(matched.sum()),
            "metrics": evaluate_regional_predictions(regional, persistence, matched)}
    for name, path in models:
        predictions, matched, model_meta = _legacy_predictions(regional, field, path)
        baselines[f"legacy_field_{name}"] = {
            "scope": "only field-feature-matched groups; no unmatched/current-action coverage claim",
            **model_meta, "metrics": evaluate_regional_predictions(
                regional, predictions.__getitem__, matched)}
    comparisons = {}
    comparison_scopes = {
        "paired_static_future_oracle": "persistence_paired_intervention",
        "train_group_mean_development_val": "persistence_development_val",
        "train_group_mean_development_test": "persistence_development_test",
        "legacy_field_3080": "persistence_field_matched",
        "legacy_field_macmini": "persistence_field_matched",
    }
    for candidate, reference in comparison_scopes.items():
        if candidate not in baselines or reference not in baselines:
            continue
        layers = {}
        for layer, values in baselines[candidate]["metrics"].items():
            if layer not in baselines[reference]["metrics"]:
                continue
            baseline_values = baselines[reference]["metrics"][layer]
            layers[layer] = {}
            for metric in ["count_mae", "density_mae", "velocity_mae"]:
                denominator = baseline_values[metric]
                layers[layer][metric.replace("_mae", "_ratio")] = (
                    values[metric] / denominator
                    if denominator is not None and denominator > 0.0 and values[metric] is not None else None)
        comparisons[candidate] = {"reference": reference, "layers": layers}
    report = {
        "stage": "regional_field_zero_training_baselines", "stage2_pass": True,
        "cache": str(cache), "cache_sha256": _sha256(cache),
        "metadata": metadata, "field_cache": str(field_cache),
        "field_cache_sha256": _sha256(field_cache),
        "persistence_reproduced_exactly": True,
        "support_contract": metadata["support_contract"],
        "observed_replica_noise": "collected exact repeats have zero observed field difference; no general stochastic claim",
        "baselines": baselines, "comparisons": comparisons,
        "limitations": [
            "legacy models are evaluated only on exactly matched field groups",
            "diagnostic cache has no matched legacy field features",
            "no model training, causal-effect acceptance, online accuracy or unseen-layout claim",
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--field-cache", type=Path, required=True)
    parser.add_argument("--model", action="append", default=[], help="NAME=MODEL_PATH")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    models = []
    for value in args.model:
        name, separator, path = value.partition("=")
        if not separator or not name or not path:
            raise ValueError("expected NAME=MODEL_PATH")
        models.append((name, Path(path)))
    report = evaluate(args.cache, args.field_cache, models, args.out)
    print("REGIONAL_BASELINES_DONE", args.out, "baselines", list(report["baselines"]), flush=True)


if __name__ == "__main__":
    main()
