import copy

import numpy as np
import torch
from torch import nn


class PersonResponseMLP(nn.Module):
    def __init__(self, input_dim, hidden=96):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.destination_head = nn.Linear(hidden, 6)
        self.switch_head = nn.Linear(hidden, 1)
        self.direct_head = nn.Linear(hidden, 1)
        self.delay_head = nn.Linear(hidden, 1)

    def forward(self, x):
        hidden = self.trunk(x)
        return {
            "destination_logits": self.destination_head(hidden),
            "switch_logits": self.switch_head(hidden).squeeze(-1),
            "direct_logits": self.direct_head(hidden).squeeze(-1),
            "remaining_delay": nn.functional.softplus(self.delay_head(hidden).squeeze(-1)),
        }


def person_loss(output, batch, response_weight=4.0):
    destination = nn.functional.cross_entropy(output["destination_logits"], batch["destination"])
    switch = nn.functional.binary_cross_entropy_with_logits(output["switch_logits"], batch["switch"])
    known = batch["direct_known"]
    direct_values = nn.functional.binary_cross_entropy_with_logits(
        output["direct_logits"], batch["direct"], reduction="none")
    if known.any():
        weights = 1.0 + float(response_weight) * batch["direct"][known]
        direct = (direct_values[known] * weights).mean()
    else:
        direct = direct_values.sum() * 0.0
    delay_mask = known & (batch["direct"] > 0.5)
    if delay_mask.any():
        delay = ((output["remaining_delay"][delay_mask]
                  - batch["remaining_delay"][delay_mask] / 30.0) ** 2).mean()
    else:
        delay = output["remaining_delay"].sum() * 0.0
    return {
        "loss": destination + 0.5 * switch + direct + 0.2 * delay,
        "destination": destination, "switch": switch, "direct": direct, "delay": delay,
    }


def _tensors(data, indices, device=None):
    result = {
        "x": torch.from_numpy(data["X"][indices]).float(),
        "destination": torch.from_numpy(data["destination"][indices]).long(),
        "switch": torch.from_numpy(data["switch"][indices]).float(),
        "direct": torch.from_numpy(data["direct"][indices]).float(),
        "direct_known": torch.from_numpy(data["direct_known"][indices]).bool(),
        "remaining_delay": torch.from_numpy(data["remaining_delay"][indices]).float(),
    }
    return result if device is None else {key: value.to(device) for key, value in result.items()}


def train_person_model(train, val, config):
    torch.manual_seed(int(config.get("seed", 0)))
    mean = train["X"].mean(axis=0)
    std = np.maximum(train["X"].std(axis=0), 1e-6)
    device = torch.device(config.get("device", "cpu"))
    model = PersonResponseMLP(train["X"].shape[1], hidden=int(config.get("hidden", 96))).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config.get("learning_rate", 0.001)))
    batch_size = int(config.get("batch_size", 1024))
    response_weight = float(config.get("responded_weight", 4.0))
    best_val = float("inf")
    best_state = None
    best_epoch = -1
    history = []
    for epoch in range(int(config.get("epochs", 12))):
        model.train()
        rng = np.random.default_rng(int(config.get("seed", 0)) + epoch)
        order = rng.permutation(len(train["X"]))
        train_losses = []
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            batch = _tensors(train, indices, device)
            normalized_x = torch.from_numpy((train["X"][indices] - mean) / std).float().to(device)
            output = model(normalized_x)
            loss = person_loss(output, batch, response_weight=response_weight)["loss"]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach()))
        model.eval()
        val_losses, val_counts = [], []
        with torch.no_grad():
            for start in range(0, len(val["X"]), batch_size):
                indices = np.arange(start, min(start + batch_size, len(val["X"])))
                batch = _tensors(val, indices, device)
                normalized_x = torch.from_numpy((val["X"][indices] - mean) / std).float().to(device)
                loss = person_loss(model(normalized_x), batch, response_weight=response_weight)["loss"]
                val_losses.append(float(loss))
                val_counts.append(len(indices))
        val_loss = float(np.average(val_losses, weights=val_counts))
        history.append({"epoch": epoch, "train_loss": float(np.mean(train_losses)), "val_loss": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
    model.load_state_dict(best_state)
    return {
        "model": model, "state_dict": best_state, "mean": mean, "std": std,
        "best_val_loss": best_val, "epoch": best_epoch, "history": history,
        "feature_dim": train["X"].shape[1], "config": dict(config),
    }
