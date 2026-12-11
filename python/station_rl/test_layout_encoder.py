# python/station_rl/test_layout_encoder.py
import numpy as np, torch
from station_rl.layout_encoder import (load_layout, layout_meta, build_graph,
                                       collate_graphs, LayoutEncoder,
                                       NODE_FEAT_DIM, N_RELATIONS)

L = load_layout("../stages/station/station_layout.json")

def test_node_features():
    g = build_graph(L)
    ns, ne, nsg = len(L["spaces"]), len(L["exits"]), len(L["signs"])
    assert g["nodes"].shape == (ns + ne + nsg, NODE_FEAT_DIM)
    assert np.allclose(g["nodes"][:, :3].sum(axis=1), 1.0)  # type one-hot
    # exits: width feature at col 6, west width 1.0 / 4.0
    west = g["node_ids"].index("exit_west")
    assert abs(g["nodes"][west, 6] - 0.25) < 1e-6
    # spaces: two exit distances at cols 6-7, sorted, bounded
    assert np.all(g["nodes"][:ns, 6] >= 0.0) and np.all(g["nodes"][:ns, 6] <= 1.0)
    assert np.all(g["nodes"][:ns, 6] <= g["nodes"][:ns, 7] + 1e-9)
    # signs: target unit vector at 6-7, yaw sin/cos at 8-9
    assert np.allclose(np.linalg.norm(g["nodes"][ns + ne:, 6:8], axis=1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(g["nodes"][ns + ne:, 8:10], axis=1), 1.0, atol=1e-5)

def test_centroid_values_pinned():
    # Hand-computed shoelace centroids (platform rect [-40,-30]x[40,-10]:
    # cx = (0*2400 + 80*800 + 0*(-800) + (-80)*800) / (6*1600) = 0,
    # cz = (-60*2400 - 40*800 + 20*800 - 40*800) / 9600 = -20; hall: (0, 10)).
    # floor 80x60 -> ax=40, az=30. Pins frozen cols 3/4 against real geometry.
    g = build_graph(L)
    plat = g["node_ids"].index("space_platform")
    hall = g["node_ids"].index("space_hall")
    assert abs(g["nodes"][plat, 3] - 0.0) < 1e-6
    assert abs(g["nodes"][plat, 4] - (-20.0 / 30.0)) < 1e-6
    assert abs(g["nodes"][hall, 3] - 0.0) < 1e-6
    assert abs(g["nodes"][hall, 4] - (10.0 / 30.0)) < 1e-6

def test_typed_sparse_edges():
    g = build_graph(L)
    n = g["nodes"].shape[0]
    E = g["edge_index"].shape[1]
    assert E < n * (n - 1)  # 不再全连接(base 90 -> 稀疏)
    assert g["edge_type"].max() < N_RELATIONS
    # platform-hall edge: 6 gates x 2m over 80m shared boundary -> weight 0.15
    ss = [(i, j) for i, j, t in zip(g["edge_index"][0], g["edge_index"][1], g["edge_type"]) if t == 0]
    assert len(ss) == 2  # 双向
    w = g["edge_weight"][g["edge_type"] == 0]
    assert np.allclose(w, 0.15, atol=1e-6)
    # 每个 exit/sign 至少一条邻接边
    deg = np.bincount(g["edge_index"][0], minlength=n) + np.bincount(g["edge_index"][1], minlength=n)
    assert np.all(deg > 0)

def test_collate_offsets():
    graphs = [build_graph(L), build_graph(L)]
    nodes, ei, et, ew, mask = collate_graphs(graphs)
    N = graphs[0]["nodes"].shape[0]
    assert nodes.shape == (2, N, NODE_FEAT_DIM) and mask.shape == (2, N)
    assert ei[1].max() == 2 * N - 1  # 第二样本边已偏移
    assert mask.all()

def test_encoder_forward_and_sensitivity():
    g = build_graph(L)
    nodes, ei, et, ew, mask = collate_graphs([g])
    enc = LayoutEncoder()
    c = enc(torch.tensor(nodes), torch.tensor(ei), torch.tensor(et),
            torch.tensor(ew), mask)
    assert c.shape == (1, 64) and torch.isfinite(c).all()
    # 布局敏感:挪动一个 space 质心 → c 变
    g2 = build_graph(L); g2["nodes"] = g2["nodes"].copy(); g2["nodes"][0, 3] += 5.0
    n2, e2, t2, w2, m2 = collate_graphs([g2])
    c2 = enc(torch.tensor(n2), torch.tensor(e2), torch.tensor(t2),
             torch.tensor(w2), m2)
    assert not torch.allclose(c, c2)

def test_layout_meta_counts():
    m = layout_meta(L)
    assert m["n_spaces"] == len(L["spaces"])
    assert m["n_exits"] == len(L["exits"])
    assert m["n_signs"] == len(L["signs"])
