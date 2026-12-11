import numpy as np

from tools.probe_spawn_distributions import mechanism_gate, probe_layout, spatial_gate


def test_mechanism_gate_requires_strong_nonuniformity_but_not_uniform_peak():
    good = [{"total_people": 500.0, "peak_density": 1.2, "top10_share": 0.60}]
    assert mechanism_gate("single_peak", good) == []
    assert mechanism_gate("uniform", [{"total_people": 500.0,
                                      "peak_density": 0.2, "top10_share": 0.2}]) == []
    assert any("peak" in error for error in mechanism_gate(
        "dual_peak", [{"total_people": 500.0, "peak_density": 0.9,
                       "top10_share": 0.60}]))
    assert any("top10" in error for error in mechanism_gate(
        "single_peak", [{"total_people": 500.0, "peak_density": 1.2,
                         "top10_share": 0.50}]))


def test_mechanism_gate_rejects_missing_nonfinite_and_wrong_population():
    assert mechanism_gate("uniform", [])
    assert mechanism_gate("uniform", [{"total_people": 499.0,
                                      "peak_density": 0.2, "top10_share": 0.2}])
    assert mechanism_gate("uniform", [{"total_people": float("nan"),
                                      "peak_density": 0.2, "top10_share": 0.2}])
    assert mechanism_gate("single_peak", [{"total_people": 500.0,
                                          "peak_density": float("nan"),
                                          "top10_share": 0.7}])


def test_spatial_gate_is_required_for_every_seed():
    good = {"seed": 0, "total": 500, "first_share": 0.74, "second_share": 0.01}
    assert spatial_gate("single_peak", [0], [good]) == []
    assert spatial_gate("single_peak", [0], None)
    bad = dict(good, first_share=0.4, second_share=0.3)
    assert spatial_gate("single_peak", [0], [bad])
    assert spatial_gate("dual_peak", [0], [dict(good, second_share=0.1)])
    assert spatial_gate("single_peak", [0, 5], [good])


def test_probe_layout_uses_reset_only_and_closes_env(tmp_path):
    calls = []
    layout = tmp_path / "layout.json"
    layout.write_text("{}")

    class Env:
        def reset(self, seed, options):
            calls.append(("reset", seed, options))
            return {"s0": np.zeros(2)}, {}

        def observe_cells(self):
            return {"grid": {"nx": 2, "nz": 1}, "exit_ids": [],
                    "density": [10.0, 10.0], "speed": [0.0, 0.0],
                    "vx": [0.0, 0.0], "vz": [0.0, 0.0],
                    "walkable": [1.0, 1.0], "intent": []}

        def step(self, joint):
            raise AssertionError("probe must not step")

    class FakeVec:
        def __init__(self, **kwargs):
            calls.append(("init", kwargs))
            self.envs = [Env()]
            self.closed = False

        def close(self):
            self.closed = True
            calls.append(("close",))

    report = probe_layout(str(layout), "single_peak", [7], FakeVec,
                          base_port=12000, repeat=False)
    assert report["records"][0]["seed"] == 7
    assert report["records"][0]["metrics"]["total_people"] == 500.0
    assert report["gate_pass"] is False
    init = calls[0][1]
    assert init["time_scale"] == 4.0 and init["max_episode_time"] == 900.0
    assert init["scene_path"] == "stages/station/station_train.tscn"
    assert calls[1] == ("reset", 7, {"max_pedestrians": 500})
    assert calls[-1] == ("close",)
