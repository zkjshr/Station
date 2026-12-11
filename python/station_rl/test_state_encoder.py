# python/station_rl/test_state_encoder.py
import numpy as np, torch
from station_rl.layout_encoder import load_layout, layout_meta, build_graph
from station_rl.state_encoder import parse_obs, StateEncoder, SCALAR_DIM, ENTITY_FEAT_DIM

L = load_layout("../stages/station/station_layout.json")
META = layout_meta(L)
LB = load_layout("../stages/station/station_layout_burst.json")
METAB = layout_meta(LB)

def _fake_obs(meta):
    ns, ne, ng = meta["n_spaces"], meta["n_exits"], meta["n_signs"]
    D = ns + ne + ng * ne + ng + ne + 2  # sign one-hot 后有 ng 个每牌局部密度
    return np.arange(D, dtype=np.float32)  # 可定位每个段

def test_parse_obs_shapes_and_layout():
    obs = _fake_obs(META)
    scalars, entities, mask = parse_obs(obs, META, L)
    assert scalars.shape == (SCALAR_DIM,)
    ne_ent = META["n_spaces"] + META["n_exits"]
    assert entities.shape == (ne_ent, ENTITY_FEAT_DIM)
    assert mask.shape == (ne_ent,) and mask.all()
    # 标量 = obs 末两位(evacuated_ratio, time_norm)
    assert scalars[0] == obs[-2] and scalars[1] == obs[-1]
    # 第一维 entity type one-hot:前 n_spaces 个是 space,后 n_exits 个是 exit
    assert np.all(entities[:META["n_spaces"], 0] == 1.0)
    assert np.all(entities[META["n_spaces"]:, 1] == 1.0)
    # space 的 density(v1)= obs 对应段
    assert entities[0, 2] == obs[0]

def test_state_encoder_forward_fixed_dim():
    obs = _fake_obs(META)
    scalars, entities, mask = parse_obs(obs, META, L)
    enc = StateEncoder()
    z = enc(torch.tensor(scalars).unsqueeze(0).float(),
            torch.tensor(entities).unsqueeze(0).float(),
            torch.tensor(mask).unsqueeze(0).bool())
    assert z.shape == (1, 64)

def _norm(v, half):
    return v / half  # floor 80x60 -> ax=40, az=30, an=4800

def test_parse_obs_space_pairing_pinned():
    # 旧布局文件序 [platform, hall] vs obs densities 字母序 [hall, platform]。
    # ent[0] 必须是 hall 几何(area 3200/4800, cz 10/30),ent[1] platform(1600/4800, -20/30)。
    obs = np.zeros(32, np.float32)
    obs[0], obs[1] = 0.5, 0.25  # densities[0]=hall, densities[1]=platform
    _, ent, _ = parse_obs(obs, META, L)
    # ent[i] = [is_space, is_exit, density, area_norm, cx_norm, cz_norm]
    assert ent[0, 2] == 0.5 and ent[1, 2] == 0.25
    assert abs(ent[0, 3] - 3200.0 / 4800.0) < 1e-4   # hall area
    assert abs(ent[0, 5] - 10.0 / 30.0) < 1e-4       # hall cz
    assert abs(ent[1, 3] - 1600.0 / 4800.0) < 1e-4   # platform area
    assert abs(ent[1, 5] - (-20.0 / 30.0)) < 1e-4    # platform cz

def test_parse_obs_exit_pairing_pinned():
    # 旧布局 exits 文件序 [west,east,south_a,south_b] vs obs queues 字母序
    # [east,south_a,south_b,west]。ent[2](ns=2 后第 0 个 exit)= exit_east x=39/40。
    obs = np.zeros(32, np.float32)
    _, ent, _ = parse_obs(obs, META, L)
    ns = META["n_spaces"]
    assert abs(ent[ns + 0, 4] - 39.0 / 40.0) < 1e-4   # exit_east x_norm
    assert abs(ent[ns + 3, 4] - (-39.0 / 40.0)) < 1e-4  # exit_west x_norm(字母序最后)

def test_parse_obs_burst_pairing_pinned():
    # burst 布局 spaces 文件序==字母序,但 exits 文件序 [north,south,west,east]
    # vs 字母序 [east,north,south,west]。ent[0]=space_1_platform,ent[2]=exit_east。
    obs = np.zeros(32, np.float32)
    _, ent, _ = parse_obs(obs, METAB, LB)
    ns = METAB["n_spaces"]
    assert abs(ent[0, 3] - 1600.0 / 4800.0) < 1e-4   # space_1_platform area
    assert abs(ent[1, 3] - 3200.0 / 4800.0) < 1e-4   # space_2_hall area
    assert abs(ent[ns + 0, 4] - 39.0 / 40.0) < 1e-4  # exit_east(字母序首)x_norm
    assert abs(ent[ns + 1, 5] - (-29.0 / 30.0)) < 1e-4  # exit_north cz_norm
