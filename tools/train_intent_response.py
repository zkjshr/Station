import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
from station_rl.intent_response_data import FEATURE_NAMES, seed_split
from station_rl.intent_response_eval import evaluate_predictions, mechanism_verdict, persistence_scores
from station_rl.intent_response_model import train_model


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


def _scores(model, x, mean, std, batch_size=8192):
    destination_parts, switch_parts = [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy((x[start:start + batch_size] - mean) / std).float()
            destination, switch = model(batch)
            destination_parts.append(torch.softmax(destination, dim=1).numpy())
            switch_parts.append(torch.sigmoid(switch).squeeze(-1).numpy())
    return np.concatenate(destination_parts), np.concatenate(switch_parts)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="runs/intent_response_v1")
    parser.add_argument("--data", default="runs/intent_response_v1/samples.npz")
    parser.add_argument("--responded-weight", type=float, default=0.0)
    args = parser.parse_args()
    root = REPO / args.out
    raw = np.load(REPO / args.data, allow_pickle=True)
    samples = {key: raw[key] for key in raw.files}
    train = {key: value[np.array([seed_split(int(seed)) == "train" for seed in samples["group"]])] for key, value in samples.items()}
    val = {key: value[np.array([seed_split(int(seed)) == "val" for seed in samples["group"]])] for key, value in samples.items()}
    test = {key: value[np.array([seed_split(int(seed)) == "test" for seed in samples["group"]])] for key, value in samples.items()}
    config = {"epochs": 12, "batch_size": 2048, "hidden": 96, "learning_rate": 0.001, "seed": 0, "responded_weight": args.responded_weight}
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    checkpoint = train_model(train, val, config)
    model = checkpoint["model"]
    torch.save({
        "state_dict": checkpoint["state_dict"], "mean": checkpoint["mean"],
        "std": checkpoint["std"], "feature_names": FEATURE_NAMES,
        "config": config, "epoch": checkpoint["epoch"], "best_val_loss": checkpoint["best_val_loss"],
    }, root / "model.pt")
    (root / "history.json").write_text(json.dumps(checkpoint["history"], indent=2) + "\n")
    results = {}
    for split, data in (("val", val), ("test", test)):
        model_scores = _scores(model, data["X"], checkpoint["mean"], checkpoint["std"])
        persistence = persistence_scores(data)
        majority = np.bincount(train["destination"], minlength=6).argmax()
        majority_scores = (np.eye(6)[np.full(len(data["destination"]), majority)], np.zeros(len(data["destination"])))
        results[split] = {
            "model": evaluate_predictions(data, *model_scores),
            "persistence": evaluate_predictions(data, *persistence),
            "majority": evaluate_predictions(data, *majority_scores),
            "verdict": mechanism_verdict(evaluate_predictions(data, *model_scores), evaluate_predictions(data, *persistence)),
        }
    (root / "metrics.json").write_text(json.dumps(_clean(results), ensure_ascii=False, indent=2) + "\n")
    history = checkpoint["history"]
    plt.rcParams["font.family"] = ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=140)
    axes[0].plot([row["epoch"] for row in history], [row["train_loss"] for row in history], label="train")
    axes[0].plot([row["epoch"] for row in history], [row["val_loss"] for row in history], label="val")
    axes[0].set_title("联合损失")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    horizons = sorted({float(value) for value in test["horizon"]})
    model_f1 = [results["test"]["model"][f"h={horizon:g}"]["macro_f1"] for horizon in horizons]
    persistence_f1 = [results["test"]["persistence"][f"h={horizon:g}"]["macro_f1"] for horizon in horizons]
    axes[1].plot(horizons, model_f1, marker="o", label="model")
    axes[1].plot(horizons, persistence_f1, marker="o", label="persistence")
    axes[1].set_title("测试集目的地宏 F1")
    axes[1].set_xlabel("horizon (s)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(root / "training.png")
    plt.close(fig)
    lines = []
    for split in ("val", "test"):
        result = results[split]
        lines.append(f"{split}: verdict={result['verdict']}")
        for name in ("model", "persistence", "majority"):
            overall = result[name]["overall"]
            lines.append(f"  {name}: acc={overall['accuracy']:.4f} macro_f1={overall['macro_f1']:.4f} switch_f1={overall['switch_f1']:.4f} brier={overall['brier']:.4f}")
        for horizon in horizons:
            model_row = result["model"][f"h={horizon:g}"]
            base_row = result["persistence"][f"h={horizon:g}"]
            lines.append(f"  h={horizon:g}: model_f1={model_row['macro_f1']:.4f}/{model_row['switch_f1']:.4f}, persistence_f1={base_row['macro_f1']:.4f}/{base_row['switch_f1']:.4f}")
        for group in ("single_c0", "multi_c0", "responded", "not_responded"):
            row = result["model"][group]
            lines.append(f"  {group}: acc={row['accuracy']:.4f} macro_f1={row['macro_f1']:.4f} switch_f1={row['switch_f1']:.4f}")
    (root / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
