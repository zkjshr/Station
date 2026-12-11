import copy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class IntentResponseMLP(nn.Module):
    def __init__(self, input_dim, hidden=96):
        super().__init__()
        self.feature_dim = int(input_dim)
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.destination_head = nn.Linear(hidden, 6)
        self.switch_head = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.trunk(x)
        return self.destination_head(h), self.switch_head(h)


def joint_loss(destination_logits, switch_logits, destination, switch, sample_weight=None):
    destination_loss = nn.functional.cross_entropy(destination_logits, destination, reduction="none")
    switch_loss = nn.functional.binary_cross_entropy_with_logits(switch_logits.squeeze(-1), switch, reduction="none")
    loss = destination_loss + 0.5 * switch_loss
    return (loss * sample_weight).mean() if sample_weight is not None else loss.mean()


def train_model(train, val, config) -> dict:
    torch.manual_seed(int(config.get("seed", 0)))
    mean = train["X"].mean(axis=0)
    std = np.maximum(train["X"].std(axis=0), 1e-6)
    x_train = torch.from_numpy((train["X"] - mean) / std).float()
    y_train = torch.from_numpy(train["destination"]).long()
    switch_train = torch.from_numpy(train["switch"]).float()
    x_val = torch.from_numpy((val["X"] - mean) / std).float()
    y_val = torch.from_numpy(val["destination"]).long()
    switch_val = torch.from_numpy(val["switch"]).float()
    model = IntentResponseMLP(train["X"].shape[1], config.get("hidden", 96))
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config.get("learning_rate", 0.001)))
    response_weight = float(config.get("responded_weight", 0.0))
    weights = 1.0 + response_weight * train.get("responded", np.zeros(len(x_train), dtype=np.float32))
    loader = DataLoader(TensorDataset(x_train, y_train, switch_train, torch.from_numpy(weights).float()), batch_size=int(config.get("batch_size", 1024)), shuffle=True)
    best_val = float("inf")
    best_state = None
    best_epoch = -1
    history = []
    for epoch in range(int(config.get("epochs", 10))):
        model.train()
        train_losses = []
        for xb, yb, sb, wb in loader:
            optimizer.zero_grad()
            destination, switch = model(xb)
            loss = joint_loss(destination, switch, yb, sb, sample_weight=wb)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            destination, switch = model(x_val)
            val_loss = float(joint_loss(destination, switch, y_val, switch_val))
        history.append({"epoch": epoch, "train_loss": float(np.mean(train_losses)), "val_loss": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
    model.load_state_dict(best_state)
    return {
        "model": model,
        "state_dict": best_state,
        "mean": mean,
        "std": std,
        "best_val_loss": best_val,
        "epoch": best_epoch,
        "history": history,
        "feature_dim": train["X"].shape[1],
        "config": dict(config),
    }
