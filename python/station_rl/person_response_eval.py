import numpy as np


def _f1(actual, predicted):
    tp = float((actual & predicted).sum())
    fp = float((~actual & predicted).sum())
    fn = float((actual & ~predicted).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return precision, recall, 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _macro_f1(actual, predicted):
    scores = []
    for label in sorted(set(actual.tolist()) | set(predicted.tolist())):
        _, _, score = _f1(actual == label, predicted == label)
        scores.append(score)
    return float(np.mean(scores)) if scores else 0.0


def _metrics(samples, scores, mask):
    count = int(mask.sum())
    known = mask & samples["direct_known"]
    actual_direct = samples["direct"][known] > 0.5
    predicted_direct = scores["direct"][known] >= 0.5
    precision, recall, f1 = _f1(actual_direct, predicted_direct)
    delay_mask = known & (samples["direct"] > 0.5)
    active_delay_mask = (delay_mask & samples["future_active"]
                         if "future_active" in samples else delay_mask)
    no_contact = known & samples["no_contact"]
    predicted_destination = scores["destination"].argmax(axis=1)
    predicted_direct_mask = known & (scores["direct"] >= 0.5)
    if "current_target" in samples:
        current = samples["current_target"]
        stay = np.where(current >= 0, current, scores["destination"].shape[1] - 2)
        predicted_switch = ((predicted_destination != stay)
                            & (predicted_destination < scores["destination"].shape[1] - 2))
        direct_destination_consistency = (float(predicted_switch[predicted_direct_mask].mean())
                                          if predicted_direct_mask.any() else None)
    else:
        direct_destination_consistency = None
    return {
        "count": count, "destination_accuracy": float((scores["destination"][mask].argmax(axis=1) == samples["destination"][mask]).mean()) if count else 0.0,
        "destination_macro_f1": _macro_f1(samples["destination"][mask], scores["destination"][mask].argmax(axis=1)) if count else 0.0,
        "switch_f1": _f1(samples["switch"][mask] > 0.5, scores["switch"][mask] >= 0.5)[2] if count else 0.0,
        "direct_precision": precision, "direct_recall": recall, "direct_f1": f1,
        "direct_predicted": int(predicted_direct.sum()),
        "direct_brier": float(np.mean((scores["direct"][known] - samples["direct"][known]) ** 2)) if known.any() else 0.0,
        "direct_count": int(known.sum()), "direct_positives": int(actual_direct.sum()),
        "responder_destination_accuracy": float(
            (predicted_destination[delay_mask] == samples["destination"][delay_mask]).mean()
        ) if delay_mask.any() else None,
        "responder_destination_count": int(delay_mask.sum()),
        "direct_destination_consistency": direct_destination_consistency,
        "direct_destination_consistency_count": int(predicted_direct_mask.sum()),
        "known_coverage": known.sum() / count if count else 0.0,
        "no_contact_fpr": float(predicted_direct[no_contact[known]].mean()) if no_contact.any() else 0.0,
        "no_contact_count": int(no_contact.sum()),
        "delay_mae": float(np.abs(scores["remaining_delay"][delay_mask] - samples["remaining_delay"][delay_mask]).mean()) if delay_mask.any() else None,
        "delay_count": int(delay_mask.sum()),
        "active_delay_mae": float(np.abs(
            scores["remaining_delay"][active_delay_mask] - samples["remaining_delay"][active_delay_mask]
        ).mean()) if active_delay_mask.any() else None,
        "active_delay_count": int(active_delay_mask.sum()),
        "event_delay_mean": float(samples["event_delay"][delay_mask].mean()) if delay_mask.any() else None,
    }


def evaluate_person(samples, scores):
    all_rows = np.ones(len(samples["seed"]), dtype=bool)
    result = {"overall": _metrics(samples, scores, all_rows)}
    for code, family in enumerate(samples["family_names"]):
        mask = samples["family"] == code
        if mask.any():
            result[f"family={family}"] = _metrics(samples, scores, mask)
    for horizon in sorted(set(float(value) for value in samples["requested_horizon"])):
        result[f"h={horizon:g}"] = _metrics(samples, scores, samples["requested_horizon"] == horizon)
    for name, mask in (("eligible", samples["eligible"]), ("not_eligible", ~samples["eligible"]),
                       ("no_contact", samples["no_contact"])):
        if mask.any():
            result[name] = _metrics(samples, scores, mask)
    for seed in sorted(set(int(value) for value in samples["seed"])):
        result[f"seed={seed}"] = _metrics(samples, scores, samples["seed"] == seed)
    if "action_conditioned" in samples:
        action = np.asarray(samples["action_conditioned"], dtype=bool)
        if action.any():
            result["action-current"] = _metrics(samples, scores, action)
        known_action = samples["action_time"] >= 0.0
        past = known_action & (samples["current_t"] > samples["action_time"] + 1e-6)
        delayed = past & ~action
        if delayed.any():
            result["post-delayed"] = _metrics(samples, scores, delayed)
        elapsed = samples["current_t"] - samples["action_time"]
        for lower, upper in ((0.0, 2.0), (2.0, 6.0), (6.0, 12.0), (12.0, 30.0), (30.0, np.inf)):
            mask = known_action & (elapsed >= lower) & (elapsed < upper)
            if mask.any():
                name = f"event_elapsed={lower:g}-{upper:g}" if np.isfinite(upper) else f"event_elapsed={lower:g}+"
                result[name] = _metrics(samples, scores, mask)
    directions = samples["direction"] if "direction" in samples else np.zeros(len(samples["seed"]), dtype=int)
    if "response_direction" in samples:
        directions = np.where(samples["direct"] > 0.5, samples["response_direction"], directions)
    for code, direction in enumerate(samples.get("direction_names", [])):
        result[f"direction={direction}"] = _metrics(
            samples, scores, directions == code)
    return result


def eligible_rule_scores(samples):
    n = len(samples["seed"])
    if "current_target" in samples:
        destination = np.eye(6)[samples["current_target"]]
    else:
        destination = np.eye(6)[np.zeros(n, dtype=int)]
    return {
        "destination": destination, "switch": np.zeros(n),
        "direct": samples["eligible"].astype(float), "remaining_delay": np.zeros(n),
    }


def always_no_response_scores(samples):
    scores = eligible_rule_scores(samples)
    scores["direct"] = np.zeros(len(samples["seed"]))
    return scores
