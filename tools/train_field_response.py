import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
from station_rl.field_response_data import build_field_samples, source_fingerprint
from station_rl.field_response_eval import (
    evaluate_predictions,
    mechanism_verdict,
    persistence_predictions,
)
from station_rl.field_response_model import FieldResponseMLP, _batch_indices, train_model
from station_rl.intent_response_data import seed_split

HORIZONS = (0.5, 1.0, 2.0, 4.0, 6.0, 12.0, 30.0)
ARRAY_KEYS = (
    "X", "current", "future", "walkable_area", "group", "responded", "no_contact",
    "horizon", "requested_horizon", "seed", "family", "arm", "event_index", "cell_index", "source", "current_t",
    "is_intervention", "responded_person_count", "no_contact_person_count",
)


def _clean(value):
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def _assert_finite(value, path="metrics"):
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_finite(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _assert_finite(item, f"{path}[{index}]")
    elif isinstance(value, (float, np.floating)) and not np.isfinite(value):
        raise ValueError(f"non-finite value at {path}")


def _subset(data, split):
    mask = np.asarray([seed_split(int(seed)) == split for seed in data["seed"]])
    result = {key: value[mask] for key, value in data.items() if key in ARRAY_KEYS}
    for key in ("feature_names", "family_names", "arm_names", "source_files"):
        result[key] = data[key]
    return result


def _predict(model, data, mean, std, batch_groups=16, device="cpu"):
    device = torch.device(device)
    model = model.to(device)
    n = len(data["X"])
    result = {
        "destination": np.empty((n, 4), dtype=np.float32),
        "speed": np.empty(n, dtype=np.float32), "vx": np.empty(n, dtype=np.float32),
        "vz": np.empty(n, dtype=np.float32), "density": np.empty(n, dtype=np.float32),
    }
    model.eval()
    with torch.no_grad():
        for indices in _batch_indices(data["group"], batch_groups):
            x = torch.from_numpy((data["X"][indices] - mean) / std).float().to(device)
            current = torch.from_numpy(data["current"][indices]).float().to(device)
            output = model(x, current)
            result["destination"][indices] = torch.softmax(output["destination_logits"], dim=1).cpu().numpy()
            for key in ("speed", "vx", "vz", "density"):
                result[key][indices] = output[key].cpu().numpy()
    return result


def _validate_samples(samples):
    missing = set(ARRAY_KEYS) - set(samples)
    if missing:
        raise ValueError(f"sample arrays missing: {sorted(missing)}")
    n = len(samples["X"])
    if samples["X"].ndim != 2:
        raise ValueError("X must be a matrix")
    for key in ARRAY_KEYS:
        if len(samples[key]) != n:
            raise ValueError(f"sample length mismatch: {key}")
    if len(samples["feature_names"]) != samples["X"].shape[1]:
        raise ValueError("feature schema mismatch")
    for key in ("X", "current", "future", "walkable_area", "horizon", "requested_horizon"):
        if not np.isfinite(samples[key]).all():
            raise ValueError(f"non-finite sample array: {key}")
    if np.any(samples["horizon"] <= 0.0) or np.any(samples["requested_horizon"] <= 0.0):
        raise ValueError("horizon must be positive")
    if np.any(np.diff(samples["group"]) < 0):
        raise ValueError("sample groups must be sorted")


def _load_or_build(args, sources):
    metadata = {
        "schema_version": 4,
        "sources": [str(path) for path in sources],
        "horizons": list(HORIZONS), "frame_cap": args.frame_cap,
    }
    if args.data.is_file() and not args.rebuild:
        meta_path = args.data.with_suffix(".meta.json")
        if not meta_path.is_file():
            raise RuntimeError("sample cache metadata is missing; use --rebuild")
        previous = json.loads(meta_path.read_text())
        if not args.cache_only:
            metadata["source_fingerprint"] = source_fingerprint(sources)
        elif "source_fingerprint" not in previous:
            raise RuntimeError("cache-only input lacks source fingerprint")
        if any(previous.get(key) != metadata.get(key)
               for key in ("schema_version", "sources", "horizons", "frame_cap")):
            raise RuntimeError("sample cache configuration differs; use --rebuild")
        if (not args.cache_only
                and previous.get("source_fingerprint") != metadata["source_fingerprint"]):
            raise RuntimeError("sample source fingerprint differs; use --rebuild")
        with np.load(args.data, allow_pickle=False) as raw:
            samples = {key: raw[key] for key in raw.files}
        _validate_samples(samples)
        return samples, previous
    if args.cache_only:
        raise FileNotFoundError(f"cache-only input not found: {args.data}")
    metadata["source_fingerprint"] = source_fingerprint(sources)
    samples = build_field_samples(sources, horizons=HORIZONS, frame_cap=args.frame_cap)
    _validate_samples(samples)
    args.data.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.data, **samples)
    args.data.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return samples, metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", default=[
        "runs/intervention_event_v2_20261130", "runs/intervention_matrix_v3"])
    parser.add_argument("--out", type=Path, default=REPO / "runs/field_response_v1")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--frame-cap", type=int, default=12)
    parser.add_argument("--responded-weight", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-groups", type=int, default=8)
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.data = (args.out / "samples.npz") if args.data is None else args.data.resolve()
    sources = [str(path) if args.cache_only else
               str((REPO / path).resolve() if not Path(path).is_absolute() else Path(path).resolve())
               for path in args.sources]
    if args.cache_only and args.rebuild:
        raise ValueError("--cache-only and --rebuild are mutually exclusive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    args.out.mkdir(parents=True, exist_ok=True)
    samples, sample_metadata = _load_or_build(args, sources)
    if args.build_only:
        print(f"FIELD_SAMPLES_DONE rows={len(samples['X'])} sha256={sample_metadata['source_fingerprint']['sha256']}", flush=True)
        return
    train = _subset(samples, "train")
    val = _subset(samples, "val")
    test = _subset(samples, "test")
    if not len(train["X"]) or not len(val["X"]) or not len(test["X"]):
        raise RuntimeError("train/val/test split is empty")
    config = {
        "epochs": args.epochs, "batch_groups": args.batch_groups, "hidden": 96,
        "learning_rate": 0.001, "seed": args.seed, "device": args.device,
        "responded_weight": args.responded_weight, "conservation_weight": 0.1,
    }
    checkpoint = train_model(train, val, config)
    model = checkpoint["model"]
    model_path = args.out / "model.pt"
    torch.save({
        "state_dict": checkpoint["state_dict"],
        "mean": torch.from_numpy(checkpoint["mean"]),
        "std": torch.from_numpy(checkpoint["std"]),
        "feature_names": [str(value) for value in samples["feature_names"]],
        "family_names": [str(value) for value in samples["family_names"]],
        "arm_names": [str(value) for value in samples["arm_names"]],
        "config": config, "epoch": checkpoint["epoch"],
        "best_val_loss": checkpoint["best_val_loss"],
        "sample_sha256": sample_metadata["source_fingerprint"]["sha256"],
    }, model_path)
    (args.out / "history.json").write_text(json.dumps(checkpoint["history"], indent=2) + "\n")
    saved = torch.load(model_path, map_location="cpu", weights_only=True)
    reloaded = FieldResponseMLP(len(saved["feature_names"]), hidden=saved["config"]["hidden"])
    reloaded.load_state_dict(saved["state_dict"])
    results = {
        "dataset": {
            "sources": [str(path) for path in sources], "sample_cache": str(args.data),
            "rows": int(len(samples["X"])), "groups": int(len(np.unique(samples["group"]))),
            "train_rows": int(len(train["X"])), "val_rows": int(len(val["X"])),
            "test_rows": int(len(test["X"])), "rep0_only": True,
            "seed_split": {"train": "0-5", "val": "6", "test": "7"},
            "cross_event_windows_excluded": True,
            "initializations": 1, "training_seed": args.seed, "device": args.device,
            "sample_sha256": sample_metadata["source_fingerprint"]["sha256"],
            "actual_horizon_used": True,
        },
        "checkpoint": {"epoch": checkpoint["epoch"], "best_val_loss": checkpoint["best_val_loss"]},
    }
    for split, data in (("val", val), ("test", test)):
        model_predictions = _predict(
            model, data, checkpoint["mean"], checkpoint["std"],
            batch_groups=args.batch_groups, device=args.device)
        reloaded_predictions = _predict(
            reloaded, data, saved["mean"].numpy(), saved["std"].numpy(),
            batch_groups=args.batch_groups, device=args.device)
        if saved["sample_sha256"] != sample_metadata["source_fingerprint"]["sha256"]:
            raise RuntimeError("checkpoint sample fingerprint mismatch")
        if any(not np.array_equal(model_predictions[key], reloaded_predictions[key])
               for key in model_predictions):
            raise RuntimeError(f"reloaded model predictions differ: {split}")
        model_metrics = evaluate_predictions(data, model_predictions)
        baseline_metrics = evaluate_predictions(data, persistence_predictions(data))
        results[split] = {
            "model": model_metrics, "persistence": baseline_metrics,
            "verdict": mechanism_verdict(model_metrics, baseline_metrics),
            "reload_recompute_exact": True,
        }
    _assert_finite(results)
    (args.out / "metrics.json").write_text(json.dumps(_clean(results), ensure_ascii=False, indent=2) + "\n")
    if not args.no_plot:
        _plot(checkpoint["history"], results, args.out / "training.png")
    lines = [
        f"场响应原型（rep0训练；seeds 0–5/6/7=train/val/test；初始化seed={args.seed}；device={args.device}）",
        "简称：macro_f1=逐格主导目的地宏F1；switch_f1=逐格目的地改向F1；MAE=平均绝对误差；conservation=每组人数绝对误差。",
        "responder_present_cell/no_contact_present_cell是场格辅助指标，person_count是真实逐人支持数，不是逐人预测准确率。",
        "persistence=当前场原样保持的零预测基线。",
    ]
    for split in ("val", "test"):
        lines.append(f"{split}: verdict={results[split]['verdict']}")
        for name in ("model", "persistence"):
            row = results[split][name]["overall"]
            lines.append(
                f"  {name}: macro_f1={row['macro_f1']:.4f}, switch_f1={row['switch_f1']:.4f}, "
                f"speed_mae={row['speed_mae']:.4f}, density_mae={row['density_mae']:.4f}, "
                f"conservation={row['conservation_mae']:.4f}")
        for horizon in HORIZONS:
            key = f"h={horizon:g}"
            if key not in results[split]["model"]:
                continue
            model_row = results[split]["model"][key]
            base_row = results[split]["persistence"][key]
            lines.append(
                f"  {key}: model_f1={model_row['macro_f1']:.4f}/base={base_row['macro_f1']:.4f}, "
                f"model_switch={model_row['switch_f1']:.4f}/base={base_row['switch_f1']:.4f}, "
                f"speed={model_row['speed_mae']:.4f}/base={base_row['speed_mae']:.4f}, "
                f"density={model_row['density_mae']:.4f}/base={base_row['density_mae']:.4f}")
        for key in sorted(results[split]["model"]):
            if key.startswith("family_intervention=") or key.startswith("event=") or key in ("responder_present_cell", "not_responded", "no_contact_present_cell"):
                row = results[split]["model"][key]
                lines.append(
                    f"  {key}: count={row['count']}, person_count={row.get('person_count')}, "
                    f"macro_f1={row['macro_f1']:.4f}, switch_f1={row['switch_f1']:.4f}, "
                    f"speed={row['speed_mae']:.4f}, density={row['density_mae']:.4f}")
    lines.append("限制：单一初始化与单布局原型；机制通过也不等于稳定泛化，未通过则不扩大模型。")
    (args.out / "report.txt").write_text("\n".join(lines) + "\n")
    (args.out / "config.json").write_text(json.dumps({
        "training": config, "sources": [str(path) for path in sources],
        "frame_cap": args.frame_cap, "horizons": HORIZONS,
        "sample_sha256": sample_metadata["source_fingerprint"]["sha256"],
    }, ensure_ascii=False, indent=2) + "\n")
    print("\n".join(lines[:12]), flush=True)
    print("FIELD_RESPONSE_TRAINING_DONE", flush=True)


def _plot(history, results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), dpi=140)
    axes[0].plot([row["epoch"] for row in history], [row["train_loss"] for row in history], label="train")
    axes[0].plot([row["epoch"] for row in history], [row["val_loss"] for row in history], label="val")
    axes[0].set_title("场联合损失")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    horizons = [horizon for horizon in HORIZONS if f"h={horizon:g}" in results["test"]["model"]]
    for name, label in (("model", "model"), ("persistence", "persistence")):
        axes[1].plot(horizons, [results["test"][name][f"h={h:g}"]["macro_f1"] for h in horizons], marker="o", label=label)
        axes[2].plot(horizons, [results["test"][name][f"h={h:g}"]["density_mae"] for h in horizons], marker="o", label=label)
    axes[1].set_title("测试集目的地宏 F1")
    axes[1].set_xlabel("horizon (s)")
    axes[2].set_title("测试集密度 MAE")
    axes[2].set_xlabel("horizon (s)")
    for ax in axes[1:]:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
