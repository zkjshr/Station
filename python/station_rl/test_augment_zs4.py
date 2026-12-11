import json

import numpy as np
import pytest

from station_rl.augment_zs4 import build_augmented_zs4
from station_rl.train_cell_wm import load_cells_data


def _root(tmp_path):
    root = tmp_path / "repo"
    meta_dir = root / "runs" / "collection_v2"
    meta_dir.mkdir(parents=True)
    (meta_dir / "merged_zs4.meta.json").write_text(json.dumps({
        "layouts": ["layout.json"],
        "config": {"max_pedestrians": 1, "action_repeat": 3, "seed": 42},
        "cell": "train",
    }))
    return root


def _write_source(root, tier, seed, static_value=1.0):
    ped = int(tier[1:])
    directory = root / "runs" / "collection_multiseed" / f"{tier}_s{seed}" / "train"
    directory.mkdir(parents=True)
    path = directory / "data_train.npz"
    exits = np.ones((2, 3, 2, 6), np.float32)
    exits[..., 5] = 0.25
    np.savez(path,
             obs=np.ones((2, 3, 4), np.float32),
             actions=np.zeros((2, 3, 1), np.int64),
             rewards=np.ones((2, 3), np.float32),
             dones=np.zeros((2, 3), np.float32),
             length=np.array([3, 3], np.int64),
             layout_idx=np.array([0, 0], np.int64),
             policy_idx=np.array([0, 0], np.int64),
             obs_size=np.array(4, np.int64),
             obs_size_per_episode=np.array([4, 4], np.int64),
             cell_per_episode=np.array(["train", "train"]),
             arm_per_episode=np.array(["static_nearest", "static_nearest"]),
             layout_file_per_episode=np.array(["layout.json", "layout.json"]),
             compliance_per_episode=np.array([0.6, 0.6], np.float32),
             replica_group_per_episode=np.array(["0", "1"]),
             replica_idx_per_episode=np.array([0, 0], np.int64),
             cells_raster=np.ones((2, 3, 1, 1, 2), np.float16),
             cells_exits=exits,
             cells_signs=np.ones((2, 3, 1, 5), np.float32),
             cells_static_grid=np.full((1, 7), static_value, np.float32),
             cells_static_connect=np.full((1, 1, 1, 2), static_value, np.float32),
             cells_static_exit_mask=np.full((1, 2), static_value, np.float32),
             cells_static_sign_mask=np.full((1, 1), static_value, np.float32))
    assert not path.with_suffix(".meta.json").exists()
    return path


def test_merge_missing_meta_preserves_units_scale_and_static(tmp_path):
    root = _root(tmp_path)
    for tier in ("p1000", "p2000"):
        for seed in ("0", "5"):
            _write_source(root, tier, seed)

    manifest = build_augmented_zs4(
        root, tiers=("p1000", "p2000"), birth_seeds=("0", "5"),
        loader_k=2)

    assert manifest["episodes"] == 8
    assert len(manifest["source_files"]) == 4
    assert manifest["tier_counts"] == {"p1000": 4, "p2000": 4}
    assert manifest["cell_counts"] == {"train": 8}
    assert manifest["excluded"] == {"p5000_train": True, "P_grids": True}
    out = root / "runs" / "collection_v2" / "merged_zs4_aug" / "data_train.npz"
    with np.load(out, allow_pickle=True) as merged:
        assert merged["cells_static_grid"].shape == (1, 7)
        for tier in ("p1000", "p2000"):
            ped = int(tier[1:])
            mask = merged["src_tier"] == tier
            assert mask.sum() == 4
            assert np.allclose(merged["scale_per_ep"][mask], np.log(ped / 1000))
            assert np.allclose(merged["cells_exits"][mask, ..., 3], ped)
            assert np.allclose(merged["cells_exits"][mask, ..., 5], 0.25 * ped)
    data = load_cells_data(str(out), k=2)
    assert len(data["sel"]) == 8
    assert data["cell"] == "train"
    for scale in (0.0, float(np.log(2.0))):
        assert np.isclose(data["scale_per_ep"], scale, atol=1e-6).sum() == 4
    with pytest.raises(FileExistsError):
        build_augmented_zs4(root, tiers=("p1000", "p2000"),
                            birth_seeds=("0", "5"))


def test_merge_rejects_forbidden_tier_before_reading(tmp_path):
    root = _root(tmp_path)
    with pytest.raises(ValueError, match="p5000"):
        build_augmented_zs4(root, tiers=("p5000",), birth_seeds=("0",))
    assert not (root / "runs" / "collection_v2" / "merged_zs4_aug" /
                "data_train.npz").exists()


def test_merge_rejects_mismatched_static_layout(tmp_path):
    root = _root(tmp_path)
    _write_source(root, "p1000", "0", static_value=1.0)
    _write_source(root, "p1000", "5", static_value=2.0)

    with pytest.raises(ValueError, match="静态"):
        build_augmented_zs4(root, tiers=("p1000",), birth_seeds=("0", "5"))
    assert not (root / "runs" / "collection_v2" / "merged_zs4_aug" /
                "data_train.npz").exists()
