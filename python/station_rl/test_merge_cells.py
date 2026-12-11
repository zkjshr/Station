"""merge_cells_npz 的测试 —— 两个静默损坏必须被挡住。"""
import os
import tempfile

import numpy as np
import pytest

from station_rl.merge_cells_npz import merge


def _mk(path, n_ep, arms, static_seed=0, nlay=2, policies=None):
    """建一份假 npz **并配上 meta** —— merge 现在要求源 meta 存在(它要产出合并后的
    meta 给 load_cells_data 用)。"""
    rs = np.random.RandomState(static_seed)
    np.savez(path,
             length=np.full(n_ep, 5, np.int64),
             actions=np.zeros((n_ep, 5, 3), np.int64),
             rewards=np.zeros((n_ep, 5), np.float32),
             layout_idx=np.zeros(n_ep, np.int64),
             arm_per_episode=np.array(arms),
             replica_group_per_episode=np.array(["0|0|%d" % i for i in range(n_ep)]),
             replica_idx_per_episode=np.zeros(n_ep, np.int64),
             cells_static_grid=rs.rand(nlay, 4),
             cells_static_connect=rs.rand(nlay, 4))
    import json as _json
    _json.dump({"config": {"policies": policies or sorted(set(map(str, arms))),
                           "layouts": ["L%d" % i for i in range(nlay)]}},
               open(path.replace(".npz", "") + ".meta.json", "w"))


def test_replica_groups_are_namespaced_per_source():
    """两份数据里都有 "0|0|0" 但含义不同,合并后必须分开。"""
    with tempfile.TemporaryDirectory() as td:
        a, b, o = (os.path.join(td, x) for x in ("a.npz", "b.npz", "o.npz"))
        _mk(a, 3, ["random"] * 3)
        _mk(b, 3, ["switch@4"] * 3)
        info = merge([a, b], o)
        assert info["n_total"] == 6
        assert info["n_replica_groups"] == 6      # 不撞车
        with np.load(o, allow_pickle=True) as d:
            assert len(set(map(str, d["replica_group_per_episode"]))) == 6


def test_mismatched_static_layouts_are_refused():
    """布局静态数组不同 -> 必须拒绝,否则拼出「A 的人群 + B 的几何」。"""
    with tempfile.TemporaryDirectory() as td:
        a, b, o = (os.path.join(td, x) for x in ("a.npz", "b.npz", "o.npz"))
        _mk(a, 2, ["x"] * 2, static_seed=0)
        _mk(b, 2, ["y"] * 2, static_seed=99)
        with pytest.raises(SystemExit):
            merge([a, b], o)


def test_field_set_mismatch_is_refused():
    with tempfile.TemporaryDirectory() as td:
        a, b, o = (os.path.join(td, x) for x in ("a.npz", "b.npz", "o.npz"))
        _mk(a, 2, ["x"] * 2)
        d = dict(np.load(a, allow_pickle=True))
        d.pop("rewards")
        np.savez(b, **d)
        with pytest.raises(SystemExit):
            merge([a, b], o)


def test_per_episode_fields_are_concatenated_in_order():
    with tempfile.TemporaryDirectory() as td:
        a, b, o = (os.path.join(td, x) for x in ("a.npz", "b.npz", "o.npz"))
        _mk(a, 2, ["A1", "A2"])
        _mk(b, 3, ["B1", "B2", "B3"])
        merge([a, b], o)
        with np.load(o, allow_pickle=True) as d:
            assert list(map(str, d["arm_per_episode"])) == ["A1", "A2", "B1", "B2", "B3"]


def test_merged_meta_is_written_and_unions_policies():
    """合并必须同时产出 .meta.json;load_cells_data 会读它,少了就直接崩。"""
    import json
    with tempfile.TemporaryDirectory() as td:
        a, b, o = (os.path.join(td, x) for x in ("a.npz", "b.npz", "o.npz"))
        _mk(a, 2, ["x"] * 2, policies=["random"])
        _mk(b, 2, ["y"] * 2, policies=["switch@4"])
        merge([a, b], o)
        mp = o.replace(".npz", "") + ".meta.json"
        assert os.path.exists(mp)
        m = json.load(open(mp))
        assert m["config"]["policies"] == ["random", "switch@4"]
        assert len(m["merged_from"]) == 2


def test_missing_source_meta_is_refused():
    with tempfile.TemporaryDirectory() as td:
        a, b, o = (os.path.join(td, x) for x in ("a.npz", "b.npz", "o.npz"))
        _mk(a, 2, ["x"] * 2)
        _mk(b, 2, ["y"] * 2)
        os.remove(b.replace(".npz", "") + ".meta.json")
        with pytest.raises(SystemExit):
            merge([a, b], o)


def test_union_layouts_offsets_layout_idx():
    """布局集求并:第二批的 layout_idx 必须平移,否则会索引到第一批的布局上。"""
    with tempfile.TemporaryDirectory() as td:
        a, b, o = (os.path.join(td, x) for x in ("a.npz", "b.npz", "o.npz"))
        _mk(a, 2, ["x"] * 2, static_seed=0, nlay=2)
        _mk(b, 2, ["y"] * 2, static_seed=9, nlay=3)
        merge([a, b], o, union_layouts=True)
        with np.load(o, allow_pickle=True) as d:
            assert d["cells_static_grid"].shape[0] == 5          # 2 + 3
            assert list(d["layout_idx"]) == [0, 0, 2, 2]         # 第二批平移 +2


def test_union_layouts_pads_mismatched_tail_dims():
    """栅格宽度不同(38 vs 39)时零填充到最大值,而不是报错或截断。"""
    with tempfile.TemporaryDirectory() as td:
        a, b, o = (os.path.join(td, x) for x in ("a.npz", "b.npz", "o.npz"))
        _mk(a, 2, ["x"] * 2, nlay=1)
        _mk(b, 2, ["y"] * 2, nlay=1)
        for p, w in ((a, 4), (b, 6)):
            d = dict(np.load(p, allow_pickle=True))
            d["cells_static_connect"] = np.zeros((1, w), np.float32)
            np.savez(p, **d)
        merge([a, b], o, union_layouts=True)
        with np.load(o, allow_pickle=True) as d:
            assert d["cells_static_connect"].shape == (2, 6)


def test_union_off_still_refuses_mismatched_layouts():
    """默认(不求并)时,布局不一致仍必须拒绝 —— 这是防错的主路径。"""
    with tempfile.TemporaryDirectory() as td:
        a, b, o = (os.path.join(td, x) for x in ("a.npz", "b.npz", "o.npz"))
        _mk(a, 2, ["x"] * 2, static_seed=0)
        _mk(b, 2, ["y"] * 2, static_seed=9)
        with pytest.raises(SystemExit):
            merge([a, b], o)


def test_cf_group_key_survives_double_prefixing():
    """重复合并会叠加来源前缀("s0|s0|li|pi|e");键解析必须从**末尾**取,
    否则会把「布局」当成「e」,把不同布局的 episode 归进同一反事实组。"""
    from station_rl.train_cell_wm import build_cf_groups
    rg = np.array(["s0|s0|0|0|0", "s0|s0|0|1|0",      # 布局0 e=0 -> 同组
                   "s0|s0|1|0|0", "s0|s0|1|1|0",      # 布局1 e=0 -> 另一组
                   "s1|0|0|0", "s1|0|1|0"])           # 另一来源 -> 第三组
    with tempfile.TemporaryDirectory() as td:
        # 不能写死 "/tmp/...":Windows 上解析到当前盘根的 \tmp,多半不存在
        npz = os.path.join(td, "_cf_key_test.npz")
        data = {"sel": list(range(6)), "npz_path": npz}
        np.savez(npz, replica_group_per_episode=rg,
                 replica_idx_per_episode=np.zeros(6, np.int64))
        g = build_cf_groups(data)
    assert len(g) == 3, "键解析错位:组数 %d != 3" % len(g)
    assert all(len(v) == 2 for v in g)


def test_obs_size_scalar_mismatch_takes_max():
    """牌数/出口数不同 -> obs 长度不同(实测 369 vs 330)。obs_size 是全局标量,
    合并取最大值;逐条真实长度看 obs_size_per_episode。"""
    with tempfile.TemporaryDirectory() as td:
        a, b, o = (os.path.join(td, x) for x in ("a.npz", "b.npz", "o.npz"))
        for p, n_obs in ((a, 369), (b, 330)):
            _mk(p, 2, ["x"] * 2, nlay=1)
            d = dict(np.load(p, allow_pickle=True))
            d["obs"] = np.zeros((2, 5, n_obs), np.float32)
            d["obs_size"] = np.array(n_obs)
            d["obs_size_per_episode"] = np.full(2, n_obs, np.int64)
            np.savez(p, **d)
        merge([a, b], o, union_layouts=True)
        with np.load(o, allow_pickle=True) as d:
            assert int(d["obs_size"]) == 369
            assert d["obs"].shape == (4, 5, 369), d["obs"].shape
            assert list(d["obs_size_per_episode"]) == [369, 369, 330, 330]


def test_cli_cell_label_override_updates_npz_and_meta(monkeypatch):
    """评测语料改作训练集时必须能换格名,否则与评测集撞名并在训练收尾退出。"""
    import json
    from station_rl.merge_cells_npz import main

    with tempfile.TemporaryDirectory() as td:
        a, b, o = (os.path.join(td, x) for x in ("a.npz", "b.npz", "o.npz"))
        for p, n in ((a, 2), (b, 3)):
            _mk(p, n, ["x"] * n)
            with np.load(p, allow_pickle=True) as d:
                arrays = dict(d)
            arrays["cell_per_episode"] = np.full(n, "eval_only")
            np.savez(p, **arrays)
            mp = p.replace(".npz", ".meta.json")
            meta = json.load(open(mp))
            meta["cell"] = "eval_only"
            json.dump(meta, open(mp, "w"))
        monkeypatch.setattr("sys.argv", [
            "merge_cells_npz", "--npz", a, "--npz", b, "--out", o,
            "--cell-label", "comp_cond",
        ])
        try:
            main()
        except SystemExit as exc:
            pytest.fail(f"合并命令拒绝 --cell-label: {exc}")
        with np.load(o, allow_pickle=True) as d:
            assert set(d["cell_per_episode"]) == {"comp_cond"}
            assert len(d["cell_per_episode"]) == 5
        meta = json.load(open(o.replace(".npz", ".meta.json")))
        assert meta["cell"] == "comp_cond"
