import numpy as np
import torch

from station_rl.intent_response_model import IntentResponseMLP, joint_loss, train_model


def test_model_outputs_and_loss_are_finite():
    model = IntentResponseMLP(47, hidden=16)
    destination, switch = model(torch.randn(3, 47))
    assert destination.shape == (3, 6)
    assert switch.shape == (3, 1)
    loss = joint_loss(destination, switch, torch.randint(0, 6, (3,)), torch.rand(3))
    assert torch.isfinite(loss)


def test_joint_loss_can_upweight_direct_responders():
    destination = torch.zeros(2, 6)
    switch = torch.tensor([[2.0], [-2.0]])
    target = torch.tensor([0, 0])
    switch_target = torch.tensor([1.0, 0.0])
    weighted = joint_loss(destination, switch, target, switch_target, sample_weight=torch.tensor([4.0, 1.0]))
    plain = joint_loss(destination, switch, target, switch_target, sample_weight=torch.tensor([1.0, 1.0]))
    assert weighted > plain


def test_training_normalizes_only_on_train_and_returns_best_val():
    rng = np.random.default_rng(0)
    train = {
        "X": rng.normal(10, 2, size=(256, 47)).astype(np.float32),
        "destination": rng.integers(0, 6, 256),
        "switch": rng.random(256).astype(np.float32),
    }
    val = {
        "X": rng.normal(100, 2, size=(64, 47)).astype(np.float32),
        "destination": rng.integers(0, 6, 64),
        "switch": rng.random(64).astype(np.float32),
    }
    checkpoint = train_model(train, val, {"epochs": 2, "batch_size": 64, "hidden": 16, "learning_rate": 0.001})
    assert checkpoint["mean"].shape == (47,)
    assert np.allclose(checkpoint["mean"], train["X"].mean(axis=0))
    assert np.isfinite(checkpoint["best_val_loss"])
    assert checkpoint["epoch"] >= 0
    assert checkpoint["feature_dim"] == 47
