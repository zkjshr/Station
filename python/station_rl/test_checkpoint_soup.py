import torch

from station_rl.cell_world_model import CellWorldModel, load_cell_wm
from station_rl.test_reward_weight import _model_args
from station_rl.train_cell_wm import _make_ckpt_saver


def test_periodic_saver_writes_fixed_average_of_last_two(tmp_path):
    args = _model_args(z_dim=8, scale_cond=True, scale_film=True,
                       gru_input_norm=True)
    args.out = str(tmp_path)
    args.cf_target = "thr"
    args.roll_anchor = 0.8
    args.anchor_noise = 0.0
    args.lam_c = 0.5
    args.soup_last_two = True
    wm = CellWorldModel(z_dim=8, c_dim=8, scale_cond=True, scale_film=True,
                        gru_input_norm=True)
    saver = _make_ckpt_saver(wm, args)

    with torch.no_grad():
        for param in wm.parameters():
            param.fill_(1.0)
    saver(wm, 1000)
    assert not (tmp_path / "cell_wm_soup.pt").exists()

    with torch.no_grad():
        for param in wm.parameters():
            param.fill_(3.0)
    saver(wm, 2000)

    soup_path = tmp_path / "cell_wm_soup.pt"
    assert soup_path.exists()
    soup = torch.load(soup_path, map_location="cpu", weights_only=False)
    assert soup["weight_average"] == {
        "method": "last_two", "previous_it": 1000, "current_it": 2000,
        "weights": [0.5, 0.5],
    }
    parameter_names = {name for name, _ in wm.named_parameters()}
    for name in parameter_names:
        value = soup["state_dict"][name]
        assert torch.allclose(value, torch.full_like(value, 2.0)), name
    assert torch.allclose(soup["state_dict"]["scale_log"], wm.scale_log)
    raw = torch.load(tmp_path / "cell_wm.pt", map_location="cpu", weights_only=False)
    assert raw["state_dict"]["dynamics.weight_ih"].mean() == 3.0
    assert raw["gru_input_norm"] is True
    restored = load_cell_wm(str(soup_path))
    assert restored.scale_film is True
    assert restored.gru_input_norm is True


def test_periodic_saver_preserves_residual_gru_without_soup(tmp_path):
    args = _model_args(z_dim=8, scale_cond=True, residual_gru=True)
    args.out = str(tmp_path)
    args.cf_target = "thr"
    args.roll_anchor = 0.8
    args.anchor_noise = 0.0
    args.lam_c = 0.5
    args.soup_last_two = False
    wm = CellWorldModel(z_dim=8, c_dim=8, scale_cond=True,
                        residual_gru=True)
    _make_ckpt_saver(wm, args)(wm, 1000)

    raw = torch.load(tmp_path / "cell_wm.pt", map_location="cpu",
                     weights_only=False)
    assert raw["residual_gru"] is True
    assert raw["gru_input_norm"] is False
    restored = load_cell_wm(str(tmp_path / "cell_wm.pt"))
    assert restored.residual_gru is True
    assert torch.count_nonzero(restored.residual_gate) == 0
    assert not (tmp_path / "cell_wm_soup.pt").exists()


def test_periodic_saver_preserves_exit_scale_norm(tmp_path):
    mapping = {-0.693147: [35.0, 36.0], 1.609438: [132.0, 133.0]}
    args = _model_args(z_dim=8, scale_cond=True, exit_head=1.0,
                       exit_scale_norm=True, exit_var_by_scale=mapping,
                       exit_scale_cap_global=True)
    args.out = str(tmp_path)
    args.cf_target = "thr"
    args.roll_anchor = 0.8
    args.anchor_noise = 0.0
    args.lam_c = 0.5
    args.soup_last_two = False
    wm = CellWorldModel(z_dim=8, c_dim=8, scale_cond=True, exit_head=True)
    _make_ckpt_saver(wm, args)(wm, 1000)
    raw = torch.load(tmp_path / "cell_wm.pt", map_location="cpu",
                     weights_only=False)
    assert raw["exit_scale_norm"] is True
    assert raw["exit_var_by_scale"] == mapping
    assert raw["exit_scale_cap_global"] is True
    restored = load_cell_wm(str(tmp_path / "cell_wm.pt"))
    assert restored.exit_scale_norm is True
    assert restored.exit_var_by_scale == mapping
    assert restored.exit_scale_cap_global is True
    legacy = tmp_path / "legacy.pt"
    torch.save({"state_dict": wm.state_dict(), "z_dim": 8, "c_dim": 8,
                "scale_cond": True, "exit_head": True}, legacy)
    old = load_cell_wm(str(legacy))
    assert old.exit_scale_norm is False
    assert old.exit_var_by_scale == {}
    assert old.exit_scale_cap_global is False


def test_periodic_saver_preserves_residual_scale_gate(tmp_path):
    args = _model_args(z_dim=8, scale_cond=True, residual_gru=True,
                       residual_gate_init=1.0, residual_scale_gate=True)
    args.out = str(tmp_path)
    args.cf_target = "thr"
    args.roll_anchor = 0.8
    args.anchor_noise = 0.0
    args.lam_c = 0.5
    args.soup_last_two = False
    wm = CellWorldModel(z_dim=8, c_dim=8, scale_cond=True,
                        residual_gru=True, residual_gate_init=1.0,
                        residual_scale_gate=True)
    with torch.no_grad():
        wm.residual_scale_gate_weight.copy_(torch.linspace(-0.2, 0.5, 8))
    _make_ckpt_saver(wm, args)(wm, 1000)
    raw = torch.load(tmp_path / "cell_wm.pt", map_location="cpu",
                     weights_only=False)
    assert raw["residual_scale_gate"] is True
    restored = load_cell_wm(str(tmp_path / "cell_wm.pt"))
    assert restored.residual_scale_gate is True
    assert torch.equal(restored.residual_scale_gate_weight,
                       wm.residual_scale_gate_weight)
    legacy = tmp_path / "legacy.pt"
    legacy_wm = CellWorldModel(z_dim=8, c_dim=8, scale_cond=True,
                               residual_gru=True)
    torch.save({"state_dict": legacy_wm.state_dict(), "z_dim": 8, "c_dim": 8,
                "scale_cond": True, "residual_gru": True}, legacy)
    old = load_cell_wm(str(legacy))
    assert old.residual_scale_gate is False


def test_periodic_saver_preserves_residual_gate_init(tmp_path):
    args = _model_args(z_dim=8, scale_cond=True, residual_gru=True,
                       residual_gate_init=1.0)
    args.out = str(tmp_path)
    args.cf_target = "thr"
    args.roll_anchor = 0.8
    args.anchor_noise = 0.0
    args.lam_c = 0.5
    args.soup_last_two = False
    wm = CellWorldModel(z_dim=8, c_dim=8, scale_cond=True,
                        residual_gru=True, residual_gate_init=1.0)
    _make_ckpt_saver(wm, args)(wm, 1000)
    raw = torch.load(tmp_path / "cell_wm.pt", map_location="cpu",
                     weights_only=False)
    assert raw["residual_gate_init"] == 1.0
    restored = load_cell_wm(str(tmp_path / "cell_wm.pt"))
    assert restored.residual_gate_init == 1.0
    assert torch.equal(restored.residual_gate, torch.ones(8))
