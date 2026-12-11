from types import SimpleNamespace

import torch

from station_rl import train_cell_wm as tw


def _args():
    return SimpleNamespace(
        dens_recon=0.0, exit_head=0.0, exit_roll=0.0, cf_rank=0.0,
        kin_recon=0.0, kin_occ_min_dens=0.0, intent_recon=0.0,
        mass_anchor=0.0, prev_noise=0.0, hotspot_w=0.0, lam_c=0.5, lam_v=1.0,
        lam_d=0.1,
    )


def test_long_horizon_schedule_has_four_fixed_segments():
    schedule = [10, 40, 80, 150]
    actual = [tw.scheduled_k(10, schedule, it, 8) for it in range(8)]
    assert actual == [10, 10, 40, 40, 80, 80, 150, 150]
    assert tw.scheduled_k(20, [], 7, 8) == 20


def test_horizon_validation_fails_before_training_when_data_is_too_short():
    import pytest
    with pytest.raises(ValueError, match="T_use"):
        tw.validate_horizons(22, 10, [10, 40, 80, 150])
    tw.validate_horizons(151, 150, [10, 40, 80, 150])


def test_training_lambdas_preserve_default_reward_weight():
    result = tw.training_lambdas(_args())

    assert result["r"] == tw.LAMBDAS["r"]
    assert result["v"] == tw.LAMBDAS["v"]
    assert result["c"] == 0.5
    args2 = _args()
    args2.lam_v, args2.lam_d = 0.0, 0.0
    result2 = tw.training_lambdas(args2)
    assert result2["v"] == 0.0 and result2["d"] == 0.0  # 预算中性旋钮生效


def test_reward_weight_override_does_not_change_other_losses():
    args = _args()
    args.reward_weight = 1.0

    result = tw.training_lambdas(args)

    assert result["r"] == 1.0
    assert result["v"] == tw.LAMBDAS["v"]
    assert result["d"] == tw.LAMBDAS["d"]
    assert result["c"] == 0.5


def _model_args(**kw):
    base = dict(z_dim=8, c_dim=8, dens_hidden=64, dens_occ=False,
                dens_feedback=False, pool_keep_scale=False, geo_node_feat=False,
                rgcn_layers=2, coarse_k=0, dens_recon=0.0, exit_head=0.0,
                exit_cap=False, exit_cond=False, exit_util=False,
                kin_recon=0.0, kin_occ_min_dens=0.0, intent_recon=0.0,
                compliance_cond=False, reward_aux=0.0, exit_evac=0.0,
                exit_arrivals=0.0, scale_cond=False, scale_film=False,
                cohort_dynamics=False)
    base.update(kw)
    return SimpleNamespace(**base)


def test_build_model_passes_every_flag():
    """CLI 标志必须真的传到模型构造(reward_aux 曾在 saver 里记录、构造里丢失)。"""
    wm = tw._build_model(_model_args(reward_aux=1.0, exit_head=1.0, exit_arrivals=1.0))
    assert wm.reward_aux is True
    assert wm.exit_arrivals is True and wm.exit_var.shape == (3,)
    cohort = tw._build_model(_model_args(exit_head=1.0, exit_arrivals=1.0,
                                         cohort_dynamics=True))
    assert cohort.cohort_dynamics is True
    wm2 = tw._build_model(_model_args(exit_head=1.0, exit_evac=1.0))
    assert wm2.exit_evac is True and wm2.exit_var.shape == (3,)
    wm = tw._build_model(_model_args(reward_aux=1.0, exit_head=1.0))
    wm = tw._build_model(_model_args(reward_aux=1.0, exit_head=1.0))
    assert wm.reward_head[0].in_features == 8 + 8 + 5
    wm = tw._build_model(_model_args(exit_head=1.0))
    assert wm.reward_aux is False
    assert wm.reward_head[0].in_features == 8 + 8
    wm = tw._build_model(_model_args(scale_cond=True, scale_film=True))
    assert wm.scale_film is True
    assert wm.dynamics.weight_ih.shape[1] == 16
    wm = tw._build_model(_model_args(scale_cond=True, gru_input_norm=True))
    assert wm.gru_input_norm is True
    assert wm.gru_in_norm.normalized_shape == (17,)
    assert tw._build_model(_model_args(scale_cond=True)).gru_input_norm is False
    wm = tw._build_model(_model_args(scale_cond=True, residual_gru=True))
    assert wm.residual_gru is True
    assert wm.residual_gate.shape == (8,)
    assert torch.count_nonzero(wm.residual_gate) == 0
    assert tw._build_model(_model_args(scale_cond=True)).residual_gru is False
    import pytest as _pytest
    with _pytest.raises(ValueError, match="exit_head"):
        tw._build_model(_model_args(reward_aux=1.0))  # 无出口头必须当场报错


def test_exit_scale_var_groups_preserve_global_npz_rows(monkeypatch):
    import numpy as np
    scales = np.array([-0.693147, 0.0, -0.693147, 1.609438], np.float32)
    data = {"sel": np.array([10, 11, 12, 13]), "scale_per_ep": scales}
    seen = []

    def fake_var(view, k, n_rows, **kwargs):
        seen.append((view["sel"].tolist(), n_rows))
        return [float(n_rows), 1.0]

    monkeypatch.setattr(tw, "exit_target_var", fake_var)
    out = tw.exit_target_var_by_scale(data, k=10)
    assert list(out) == [float(scales[0]), 0.0, float(scales[3])]
    assert seen == [([10, 12], 2), ([11], 1), ([13], 1)]
    assert out[float(scales[0])] == [2.0, 1.0]
    assert data["sel"].tolist() == [10, 11, 12, 13]
    assert np.array_equal(data["scale_per_ep"], scales)
    capped = tw.exit_target_var_by_scale(data, k=10, global_cap=[1.5, 0.5])
    assert capped[float(scales[0])] == [1.5, 0.5]
    assert capped[0.0] == [1.0, 0.5]
    assert data["sel"].tolist() == [10, 11, 12, 13]


def test_build_model_residual_scale_gate():
    wm = tw._build_model(_model_args(scale_cond=True, residual_gru=True,
                                    residual_gate_init=1.0,
                                    residual_scale_gate=True))
    assert wm.residual_scale_gate is True
    assert wm.residual_scale_gate_weight.shape == (8,)
    assert torch.count_nonzero(wm.residual_scale_gate_weight) == 0
    default = tw._build_model(_model_args(scale_cond=True, residual_gru=True))
    assert not hasattr(default, "residual_scale_gate_weight")


def test_build_model_residual_gate_init():
    wm = tw._build_model(_model_args(scale_cond=True, residual_gru=True,
                                    residual_gate_init=1.0))
    assert torch.equal(wm.residual_gate, torch.ones(8))
    assert wm.residual_gate_init == 1.0
    assert torch.count_nonzero(tw._build_model(_model_args(
        scale_cond=True, residual_gru=True)).residual_gate) == 0


def test_build_model_passes_exit_service_rates():
    import pytest
    wm = tw._build_model(_model_args(
        exit_head=1.0, exit_arrivals=1.0,
        exit_service_rates="4.309807,5.039477,5.039477,2.154904"))
    assert wm.exit_service_rate.tolist() == pytest.approx(
        [4.309807, 5.039477, 5.039477, 2.154904])
    legacy = tw._build_model(_model_args(exit_head=1.0, exit_arrivals=1.0))
    assert legacy.exit_service_rate.numel() == 0


def test_training_lambdas_pass_arrival_peak_weight():
    args = _args()
    args.exit_arrival_peak = 4.0
    assert tw.training_lambdas(args)["exit_arrival_peak"] == 4.0
    assert tw.training_lambdas(_args())["exit_arrival_peak"] == 0.0


def test_arrival_row_probabilities_oversample_only_overcapacity_episodes():
    import numpy as np
    cells_exits = np.zeros((2, 3, 2, 6), dtype=np.float32)
    cells_exits[0, 1, 0, 5] = 20.0
    data = {"sel": np.array([0, 1]), "T_use": 2,
            "npz": {"cells_exits": cells_exits}}
    probabilities = tw.arrival_row_probabilities(
        data, [2.0, 4.0], oversample=4.0)
    assert probabilities.tolist() == [0.8, 0.2]
    assert tw.arrival_row_probabilities(data, [2.0, 4.0], oversample=1.0) is None
    assert tw.arrival_row_probabilities(data, [], oversample=4.0) is None


def _terminal_padding_npz(path):
    import json
    import numpy as np
    np.savez(path,
             cells_raster=np.zeros((1, 7, 2, 1, 1), dtype=np.float32),
             cells_exits=np.zeros((1, 7, 1, 6), dtype=np.float32),
             cells_signs=np.zeros((1, 7, 1, 4), dtype=np.float32),
             cells_static_exit_mask=np.ones((1, 1), dtype=np.float32),
             cells_static_sign_mask=np.ones((1, 1), dtype=np.float32),
             cells_static_grid=np.array([[1, 1, 5, 0, 0, 5, 5]], dtype=np.float32),
             cells_static_connect=np.zeros((1, 1, 1, 2), dtype=np.float32),
             length=np.array([2]), layout_idx=np.array([0]),
             actions=np.zeros((1, 6, 1), dtype=np.int64),
             rewards=np.zeros((1, 6), dtype=np.float32),
             dones=np.array([[0, 0, 1, 0, 0, 0]], dtype=np.float32),
             arm_per_episode=np.array(["static_nearest"]),
             layout_file_per_episode=np.array(["layout.json"]))
    path.with_suffix(".meta.json").write_text(json.dumps(
        {"cell": "train", "layouts": ["layout.json"],
         "config": {"max_pedestrians": 500}}))


def test_terminal_padding_loader_keeps_short_done_episode(tmp_path):
    import pytest
    path = tmp_path / "short.npz"
    _terminal_padding_npz(path)
    with pytest.raises(ValueError):
        tw.load_cells_data(str(path), k=3)
    data = tw.load_cells_data(str(path), k=3, allow_terminal_padding=True)
    assert data["sel"] == [0]
    assert data["T_use"] == 4
    assert data["actions"].shape == (1, 4, 1)
    assert data["force_t0_zero"] is True
    assert data["dones"].tolist() == [[0, 0, 1, 0]]


def test_terminal_padding_forces_window_start_at_episode_origin():
    import numpy as np
    rng = np.random.default_rng(0)
    assert tw.sample_t0({"T_use": 10, "force_t0_zero": True}, rng, 3) == 0
