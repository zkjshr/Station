import numpy as np


def _metrics(destination, switch, destination_scores, switch_scores):
    predicted = destination_scores.argmax(axis=1)
    accuracy = float((predicted == destination).mean()) if len(destination) else 0.0
    f1s = []
    for label in sorted(set(destination.tolist()) | set(predicted.tolist())):
        tp = float(((predicted == label) & (destination == label)).sum())
        fp = float(((predicted == label) & (destination != label)).sum())
        fn = float(((predicted != label) & (destination == label)).sum())
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1e-12))
    switch_pred = switch_scores >= 0.5
    switch_true = switch >= 0.5
    tp = float((switch_pred & switch_true).sum())
    fp = float((switch_pred & ~switch_true).sum())
    fn = float((~switch_pred & switch_true).sum())
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    return {
        "accuracy": accuracy,
        "macro_f1": float(np.mean(f1s)),
        "switch_precision": precision,
        "switch_recall": recall,
        "switch_f1": 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0,
        "brier": float(np.mean((switch_scores - switch) ** 2)),
        "count": int(len(destination)),
    }


def evaluate_predictions(samples, destination_scores, switch_scores) -> dict:
    result = {"overall": _metrics(samples["destination"], samples["switch"], destination_scores, switch_scores)}
    for arm in sorted(set(samples["arm"].tolist())):
        mask = samples["arm"] == arm
        result[arm] = _metrics(samples["destination"][mask], samples["switch"][mask], destination_scores[mask], switch_scores[mask])
    for label, value in (("responded", True), ("not_responded", False)):
        mask = samples["responded"] == value
        if mask.any():
            result[label] = _metrics(samples["destination"][mask], samples["switch"][mask], destination_scores[mask], switch_scores[mask])
    for horizon in sorted(set(samples["horizon"].tolist())):
        mask = samples["horizon"] == horizon
        result[f"h={horizon:g}"] = _metrics(samples["destination"][mask], samples["switch"][mask], destination_scores[mask], switch_scores[mask])
    return result


def persistence_scores(samples):
    return np.eye(6)[samples["current_target"]], np.zeros(len(samples["destination"]), dtype=float)


def mechanism_verdict(metrics, persistence) -> dict:
    macro_gain = metrics["overall"]["macro_f1"] - persistence["overall"]["macro_f1"]
    switch_gain = metrics["overall"]["switch_f1"] - persistence["overall"]["switch_f1"]
    direct_ok = metrics.get("responded", {}).get("switch_f1", 0.0) > 0.0
    nonresponded_ok = (
        "not_responded" not in metrics or "not_responded" not in persistence
        or metrics["not_responded"]["macro_f1"] >= 0.95 * persistence["not_responded"]["macro_f1"]
    )
    return {
        "pass": macro_gain > 0.0 and switch_gain > 0.0 and direct_ok and nonresponded_ok,
        "macro_f1_gain": macro_gain,
        "switch_f1_gain": switch_gain,
        "direct_response_ok": direct_ok,
        "nonresponded_ok": nonresponded_ok,
    }
