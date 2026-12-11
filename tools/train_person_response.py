import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from station_rl.intent_response_data import seed_split
from station_rl.person_response_eval import (
    always_no_response_scores,
    eligible_rule_scores,
    evaluate_person,
)
from station_rl.person_response_model import PersonResponseMLP, train_person_model


def _subset(data, split):
    mask = np.asarray([seed_split(int(seed)) == split for seed in data["seed"]])
    result = {key: value[mask] for key, value in data.items()
              if isinstance(value, np.ndarray) and value.ndim > 0 and len(value) == len(mask)}
    for key in ("feature_names", "family_names", "arm_names", "source_files", "reason_names"):
        result[key] = data[key]
    return result


def _predict(model, data, mean, std, batch_size=4096, device="cpu"):
    device = torch.device(device)
    model = model.to(device)
    n = len(data["X"])
    result = {
        "destination": np.empty((n, 6), dtype=np.float32), "switch": np.empty(n, dtype=np.float32),
        "direct": np.empty(n, dtype=np.float32), "remaining_delay": np.empty(n, dtype=np.float32),
    }
    model.eval()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            indices = np.arange(start, min(start + batch_size, n))
            x = torch.from_numpy((data["X"][indices] - mean) / std).float().to(device)
            output = model(x)
            result["destination"][indices] = torch.softmax(output["destination_logits"], dim=1).cpu().numpy()
            result["switch"][indices] = torch.sigmoid(output["switch_logits"]).cpu().numpy()
            result["direct"][indices] = torch.sigmoid(output["direct_logits"]).cpu().numpy()
            result["remaining_delay"][indices] = output["remaining_delay"].cpu().numpy() * 30.0
    return result


def _verdict(model, always_no, eligible):
    row = model["overall"]
    not_evaluable = []
    if row["direct_count"] <= 0 or row["direct_positives"] <= 0 or row["known_coverage"] < 0.8:
        not_evaluable.append("direct_response")
    f1_ok = (row["direct_f1"] > always_no["overall"]["direct_f1"]
             and row["direct_f1"] > eligible["overall"]["direct_f1"])
    no_contact_ok = row["no_contact_fpr"] <= 0.25
    return {
        "pass": bool(not not_evaluable and f1_ok and no_contact_ok),
        "not_evaluable": not_evaluable, "direct_f1_ok": bool(f1_ok),
        "no_contact_ok": bool(no_contact_ok), "no_contact_fpr_limit": 0.25,
        "minimum_known_coverage": 0.8,
    }


def _plot(history, results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), dpi=140)
    axes[0].plot([row["epoch"] for row in history], [row["train_loss"] for row in history], label="train")
    axes[0].plot([row["epoch"] for row in history], [row["val_loss"] for row in history], label="val")
    axes[0].set_title("逐人联合损失"); axes[0].legend(); axes[0].grid(alpha=.3)
    horizons = [h for h in (.5, 1, 2, 4, 6, 12, 30) if f"h={h:g}" in results["test"]["model"]]
    for name in ("model", "eligible"):
        axes[1].plot(horizons, [results["test"][name][f"h={h:g}"]["direct_f1"] for h in horizons], marker="o", label=name)
    axes[1].set_title("测试集直接响应 F1"); axes[1].set_xlabel("horizon (s)"); axes[1].legend(); axes[1].grid(alpha=.3)
    axes[2].bar(["model", "eligible"], [results["test"]["model"]["overall"]["no_contact_fpr"], results["test"]["eligible"]["overall"]["no_contact_fpr"]])
    axes[2].set_title("no-contact 误报率"); axes[2].grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def _exclude_family(data, family_names, excluded):
    if not excluded:
        return data
    codes = {index for index, name in enumerate(family_names) if name in excluded}
    mask = ~np.isin(data["family"], list(codes))
    result = {key: value[mask] for key, value in data.items()
              if isinstance(value, np.ndarray) and value.ndim > 0 and len(value) == len(mask)}
    for key in ("feature_names", "family_names", "arm_names", "source_files", "reason_names"):
        result[key] = data[key]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--holdout-family", default="")
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    if not args.cache_only:
        raise ValueError("use verified person sample cache with --cache-only")
    data_path, out = args.data.resolve(), args.out.resolve()
    meta = json.loads(data_path.with_suffix(".meta.json").read_text())
    if meta.get("schema_version") != 1:
        raise ValueError("person label schema1 required")
    with np.load(data_path, allow_pickle=False) as raw:
        samples = {key: raw[key] for key in raw.files}
    train, val, test = (_subset(samples, split) for split in ("train", "val", "test"))
    if args.holdout_family:
        excluded = {args.holdout_family}
        train = _exclude_family(train, samples["family_names"], excluded)
        val = _exclude_family(val, samples["family_names"], excluded)
    if not train["direct"].sum() or not val["direct"].sum() or not test["direct"].sum():
        raise ValueError("direct response support missing in train/val/test")
    out.mkdir(parents=True, exist_ok=True)
    config = {"epochs": args.epochs, "batch_size": args.batch_size, "hidden": 96,
              "learning_rate": .001, "seed": args.seed, "device": args.device,
              "responded_weight": 4.0, "holdout_family": args.holdout_family}
    checkpoint = train_person_model(train, val, config)
    model = checkpoint["model"]
    model_path = out / "model.pt"
    torch.save({"state_dict": checkpoint["state_dict"], "mean": torch.from_numpy(checkpoint["mean"]),
                "std": torch.from_numpy(checkpoint["std"]),
                "feature_names": [str(value) for value in samples["feature_names"]],
                "config": config, "epoch": checkpoint["epoch"], "best_val_loss": checkpoint["best_val_loss"],
                "sample_sha256": meta["source_fingerprint"]["sha256"], "label_schema": 1}, model_path)
    (out / "history.json").write_text(json.dumps(checkpoint["history"], indent=2) + "\n")
    saved = torch.load(model_path, map_location="cpu", weights_only=True)
    reloaded = PersonResponseMLP(len(saved["feature_names"]), hidden=saved["config"]["hidden"])
    reloaded.load_state_dict(saved["state_dict"])
    results = {"dataset": {"sample_sha256": meta["source_fingerprint"]["sha256"],
                            "rows": len(samples["X"]), "label_schema": 1,
                            "train_rows": len(train["X"]), "val_rows": len(val["X"]),
                            "test_rows": len(test["X"]), "holdout_family": args.holdout_family},
               "config": config,
               "checkpoint": {"epoch": checkpoint["epoch"], "best_val_loss": checkpoint["best_val_loss"]}}
    for split, data in (("val", val), ("test", test)):
        prediction = _predict(model, data, checkpoint["mean"], checkpoint["std"],
                              device=args.device)
        reload_prediction = _predict(reloaded, data, saved["mean"].numpy(), saved["std"].numpy(),
                                     device=args.device)
        if any(not np.array_equal(prediction[key], reload_prediction[key]) for key in prediction):
            raise RuntimeError("reloaded person model differs")
        model_metrics = evaluate_person(data, prediction)
        always_metrics = evaluate_person(data, always_no_response_scores(data))
        eligible_metrics = evaluate_person(data, eligible_rule_scores(data))
        results[split] = {"model": model_metrics, "always_no": always_metrics,
                          "eligible": eligible_metrics,
                          "verdict": _verdict(model_metrics, always_metrics, eligible_metrics),
                          "reload_recompute_exact": True}
    (out / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, default=lambda value: value.item() if isinstance(value, np.generic) else value) + "\n")
    if not args.no_plot:
        _plot(checkpoint["history"], results, out / "training.png")
    lines = [f"逐人响应模型（seed={args.seed}, device={args.device}）",
             "direct只在known标签上评价；delay_mae=current相对剩余延迟；event_delay_mean=事件相对真实延迟。",
             "eligible=满足读牌条件就预测响应的规则；always_no=全部不响应。"]
    for split in ("val", "test"):
        lines.append(f"{split}: verdict={results[split]['verdict']}")
        for name in ("model", "always_no", "eligible"):
            row = results[split][name]["overall"]
            lines.append(f"  {name}: direct_f1={row['direct_f1']:.4f}, precision={row['direct_precision']:.4f}, recall={row['direct_recall']:.4f}, positives={row['direct_positives']}, known={row['direct_count']}, coverage={row['known_coverage']:.3f}, no_contact_fpr={row['no_contact_fpr']:.4f}")
        for key, row in results[split]["model"].items():
            if key.startswith("family="):
                lines.append(f"  {key}: positives={row['direct_positives']}, known={row['direct_count']}, f1={row['direct_f1']:.4f}, precision={row['direct_precision']:.4f}, recall={row['direct_recall']:.4f}")
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print("\n".join(lines), flush=True)
    print("PERSON_RESPONSE_TRAINING_DONE", flush=True)


if __name__ == "__main__":
    main()
