from tools.prepare_spawn_training import prepare_npz


def test_spawn_training_conversion_preserves_mixed_units(tmp_path):
    import json
    import numpy as np
    source = tmp_path / "source.npz"
    exits = np.zeros((1, 2, 1, 6), dtype=np.float32)
    exits[..., 3] = 0.1
    exits[..., 4] = 0.5
    exits[..., 5] = 0.02
    np.savez(source, cells_exits=exits, length=np.array([1]))
    source.with_suffix(".meta.json").write_text(json.dumps({"cell": "eval_only"}))
    output = tmp_path / "out" / "converted.npz"
    prepare_npz(source, output, max_ped=500)
    with np.load(output, allow_pickle=True) as data:
        assert np.allclose(data["cells_exits"][..., 3], 50.0)
        assert np.allclose(data["cells_exits"][..., 4], 0.5)
        assert np.allclose(data["cells_exits"][..., 5], 10.0)
        assert np.allclose(data["scale_per_ep"], np.log(0.5))
    meta = json.loads(output.with_suffix(".meta.json").read_text())
    assert meta["cell"] == "train_spawn"
    assert meta["training_transform"]["queue_throughput"] == "fraction_to_people"
