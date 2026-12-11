# python/station_rl/test_load_mappo.py
import numpy as np
import pytest
import torch
from station_rl.mappo import MAPPO, load_mappo
from station_rl.collect_data import _make_policy

def test_load_mappo_roundtrip(tmp_path):
    torch.manual_seed(0)
    src = MAPPO(obs_size=28, n_agents=4, n_actions=4, seed=0)
    torch.save({"actor": src.actor.state_dict(),
                "critic": src.critic.state_dict()}, tmp_path / "ck.pt")
    dst = load_mappo(str(tmp_path / "ck.pt"), obs_size=28, n_agents=4,
                     n_actions=4)
    for p1, p2 in zip(src.actor.parameters(), dst.actor.parameters()):
        assert torch.equal(p1, p2)
    a, logp, v = dst.act(np.zeros(28, np.float32))
    assert a.shape == (4,) and logp.shape == (4,)

def test_load_mappo_missing_keys_raises(tmp_path):
    torch.save({"actor": {}}, tmp_path / "bad.pt")
    with pytest.raises(ValueError):
        load_mappo(str(tmp_path / "bad.pt"), obs_size=28, n_agents=4,
                   n_actions=4)

def test_make_policy_mappo_at(tmp_path):
    src = MAPPO(obs_size=28, n_agents=4, n_actions=4, seed=0)
    torch.save({"actor": src.actor.state_dict(),
                "critic": src.critic.state_dict()}, tmp_path / "ck.pt")
    pol = _make_policy(f"mappo@{tmp_path}/ck.pt", 28, 4, 4, seed=0)
    assert isinstance(pol, MAPPO)

def test_make_policy_mappo_bad_path_raises():
    with pytest.raises((ValueError, FileNotFoundError)):
        _make_policy("mappo@/nonexistent/ck.pt", 28, 4, 4, seed=0)
