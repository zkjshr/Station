"""collect_cells 的格体系不变量(2026-08-22, ch3 P1)。

重点锁三件事:
1. `heldout_sign` 格存在且挂在 TRAIN_ARMS / manifest 键 `heldout_sign` 上。
2. 与其他布局外推格一样,**拒绝手工 --layouts**(否则"训练侧没见过这些布局"
   这句话没有任何东西保证)。
3. `plan_layout_split` 对同 key 的既有 manifest 直接复用、不再重生成 ——
   v3cal 的手写牌数感知拆分依赖这条;如果哪天有人把这改成"总是重生成",
   v3cal 的 heldout_sign 隔离会静默失效,本测试会在那之前变红。
"""
import argparse
import json
import os

import pytest

from station_rl.collect_cells import (CELLS, LAYOUT_SIDES, TRAIN_ARMS,
                                      plan_layout_split, resolve_layouts)


def test_heldout_sign_cell_registered():
    assert CELLS["heldout_sign"] == (TRAIN_ARMS, "heldout_sign")
    assert LAYOUT_SIDES["heldout_sign"] == "heldout_sign"
    # 布局外推格的守卫依赖 side 名以 heldout 开头
    assert LAYOUT_SIDES["heldout_sign"].startswith("heldout")


def test_heldout_sign_rejects_manual_layouts(tmp_path):
    a = argparse.Namespace(out=str(tmp_path), cell="heldout_sign",
                           layouts=["some.json"],
                           base_layout="", n_variants=40, k_geom=5,
                           k_scale=5, layout_seed=101)
    with pytest.raises(SystemExit, match="布局外推格"):
        resolve_layouts(a, CELLS["heldout_sign"][1])


def _write_manifest(tmp_path, base, key_over=None):
    key = {"base": os.path.abspath(base), "n_variants": 60, "k_geom": 5,
           "k_scale": 5, "seed": 202, "version": 2}
    if key_over:
        key.update(key_over)
    man = {"key": key, "seen": [os.path.abspath(base)],
           "heldout_geom": [], "heldout_scale": [], "heldout_sign": [],
           "sign_counts": {"base": 8}}
    mpath = os.path.join(str(tmp_path), "split_manifest.json")
    with open(mpath, "w") as f:
        json.dump(man, f)
    return man, mpath


def test_same_key_manifest_is_reused_verbatim(tmp_path):
    base = tmp_path / "base.json"
    base.write_text("{}", encoding="utf-8")
    man, _ = _write_manifest(tmp_path, str(base))
    got, mpath = plan_layout_split(str(base), str(tmp_path), 60, 5, 202,
                                   k_scale=5)
    assert got is man or got == man          # 原样返回,不重生成
    assert got["heldout_sign"] == []
    assert not os.path.isdir(os.path.join(str(tmp_path), "layouts"))


def test_mismatched_key_manifest_is_rejected(tmp_path):
    base = tmp_path / "base.json"
    base.write_text("{}", encoding="utf-8")
    _write_manifest(tmp_path, str(base), key_over={"seed": 999})
    with pytest.raises(SystemExit, match="参数不同"):
        plan_layout_split(str(base), str(tmp_path), 60, 5, 202, k_scale=5)
