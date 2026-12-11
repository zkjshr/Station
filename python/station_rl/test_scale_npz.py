import json

import numpy as np
import pytest

from station_rl.scale_npz import convert_share_npz_to_absolute


def _source(tmp_path, with_scale=False):
    src = tmp_path / "source.npz"
    exits = np.zeros((2, 1, 1, 6), dtype=np.float32)
    exits[..., 3] = np.array([0.1, 0.2])[:, None, None]
    exits[..., 5] = np.array([0.01, 0.02])[:, None, None]
    arrays = {"length": np.array([1, 1]), "cells_exits": exits,
              "cell_per_episode": np.array(["train", "train"])}
    if with_scale:
        arrays["scale_per_ep"] = np.zeros(2, dtype=np.float32)
    np.savez(src, **arrays)
    src.with_suffix(".meta.json").write_text(json.dumps({
        "config": {"max_pedestrians": 2000}, "cell": "train"}))
    return src


def test_share_conversion_preserves_units_and_adds_scale(tmp_path):
    src = _source(tmp_path)
    dst = tmp_path / "converted.npz"

    info = convert_share_npz_to_absolute(str(src), str(dst), "p2000")

    with np.load(dst, allow_pickle=True) as data:
        assert data["cells_exits"][..., 3].tolist() == [[ [200.0] ], [[400.0]]]
        assert data["cells_exits"][..., 5].tolist() == [[ [20.0] ], [[40.0]]]
        assert data["cells_exits"][..., 4].sum() == 0.0
        assert data["scale_per_ep"] == pytest.approx([np.log(2.0), np.log(2.0)])
        assert data["src_tier"].tolist() == ["p2000", "p2000"]
    meta = json.loads(dst.with_suffix(".meta.json").read_text())
    assert meta["config"]["max_pedestrians"] == 1
    assert meta["config"]["_source_max_pedestrians"] == 2000
    assert info["episodes"] == 2


def test_conversion_refuses_already_scaled_source(tmp_path):
    src = _source(tmp_path, with_scale=True)

    with pytest.raises(ValueError, match="已含 scale_per_ep"):
        convert_share_npz_to_absolute(str(src), str(tmp_path / "out.npz"), "p2000")
