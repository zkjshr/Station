import importlib

import pytest


SEEDS = (0, 5, 17, 42, 888)
SOURCE = "runs/ch3_current/compgrid/c0.8/data_eval_only.npz"


def _module():
    try:
        return importlib.import_module("station_rl.compliance_summary")
    except ImportError as exc:
        pytest.fail(f"缺少行为继承汇总模块: {exc}")


def _pair(i):
    ideal = float(100 * (i + 1))
    return {"layout": "layout_v2.json", "arm": "conc@2", "e": i,
            "replica": 0, "evac_c0.6": ideal * 0.7, "evac_c1.0": ideal,
            "gap_ideal_vs_060": 0.3, "actions_exact_match": True}


def _sim():
    return {
        "horizon_macro_steps": 9,
        "sources": {"c0.8": SOURCE},
        "summary": {"n_pairs": 5, "n_valid_gap": 5, "mean": 0.3, "pooled_mean": 0.3},
        "pairs": [_pair(i) for i in range(5)],
    }


def _wm(offset, bias=0.1):
    records = []
    pooled_ideal = pooled_base = 0.0
    for i, pair in enumerate(_sim()["pairs"]):
        ideal = float(100 * (i + 1))
        gap = 0.1 * (i + 1) + offset
        base = ideal * (1.0 - gap)
        pooled_ideal += ideal
        pooled_base += base
        records.append({k: pair[k] for k in ("layout", "arm", "e", "replica")} | {
            "pred": 50.0 + bias, "truth": 50.0,
            "sweep": {"0.4": base, "0.6": base, "0.8": 50.0 + bias, "1.0": ideal},
        })
    return {"cells": {"c0.8": {
        "horizon_macro_steps": 9, "source_npz": SOURCE,
        "wm_gap_ideal_vs_060": (pooled_ideal - pooled_base) / pooled_ideal,
        "bias": bias, "rmse": abs(bias),
        "sweep_mean": {"0.4": 1, "0.6": 2, "0.8": 3, "1.0": 4},
        "per_episode": records,
    }}}


def _all_wm():
    return {s: _wm(offset, bias=(-0.1 if s == 5 else 0.1))
            for s, offset in zip(SEEDS, (-0.1, -0.05, 0.0, 0.05, 0.1))}


def test_summary_reports_all_seeds_and_paired_confidence_interval():
    cs = _module()

    result = cs.summarize(_sim(), _all_wm())

    assert result["horizon_macro_steps"] == 9
    assert [r["seed"] for r in result["per_seed"]] == list(SEEDS)
    assert result["summary"]["wm_gap"]["mean"] == pytest.approx(0.3666666667)
    assert result["summary"]["paired_diff"]["mean"] == pytest.approx(0.0666666667)
    assert result["summary"]["paired_diff"]["ci95"] == [
        pytest.approx(-0.0242, abs=0.0002),
        pytest.approx(0.1575, abs=0.0002),
    ]
    assert result["per_seed"][0]["wm_gap"] == pytest.approx(0.2666666667)
    assert result["per_seed"][0]["paired_diff"] == pytest.approx(-0.0333333333)
    assert result["per_seed"][1]["abs_bias"] == pytest.approx(0.1)


def test_summary_rejects_missing_required_seed():
    cs = _module()
    wm = _all_wm()
    wm.pop(888)

    with pytest.raises(ValueError, match="种子"):
        cs.summarize(_sim(), wm)


def test_summary_rejects_wm_horizon_mismatch():
    cs = _module()
    wm = _all_wm()
    wm[0]["cells"]["c0.8"]["horizon_macro_steps"] = 21

    with pytest.raises(ValueError, match="视野"):
        cs.summarize(_sim(), wm)


def test_summary_recomputes_sim_aggregate_from_pairs():
    cs = _module()
    sim = _sim()
    sim["summary"]["mean"] = 0.9

    with pytest.raises(ValueError, match="聚合|不一致"):
        cs.summarize(sim, _all_wm())


def test_summary_rejects_pair_identity_mismatch():
    cs = _module()
    wm = _all_wm()
    wm[0]["cells"]["c0.8"]["per_episode"][0]["replica"] = 99

    with pytest.raises(ValueError, match="配对"):
        cs.summarize(_sim(), wm)


def test_summary_rejects_wrong_wm_data_source():
    cs = _module()
    wm = _all_wm()
    wm[0]["cells"]["c0.8"]["source_npz"] = SOURCE.replace("c0.8", "c0.4")

    with pytest.raises(ValueError, match="数据源"):
        cs.summarize(_sim(), wm)


def test_summary_rejects_nonfinite_pair_value():
    cs = _module()
    sim = _sim()
    sim["pairs"][0]["evac_c1.0"] = float("nan")

    with pytest.raises(ValueError, match="有限"):
        cs.summarize(sim, _all_wm())


def test_summary_flags_nonpositive_ideal_predictions_as_diagnostics():
    cs = _module()
    wm = _all_wm()
    record = wm[0]["cells"]["c0.8"]["per_episode"][0]
    record["sweep"]["0.6"] = -0.01
    record["sweep"]["1.0"] = -0.001
    records = wm[0]["cells"]["c0.8"]["per_episode"]
    ideal = sum(r["sweep"]["1.0"] for r in records)
    base = sum(r["sweep"]["0.6"] for r in records)
    wm[0]["cells"]["c0.8"]["wm_gap_ideal_vs_060"] = (ideal - base) / ideal

    result = cs.summarize(_sim(), wm)

    diagnostics = result["per_seed"][0]["diagnostics"]
    assert diagnostics["nonpositive_ideal_predictions"] == 1
    assert diagnostics["min_ideal_prediction"] == pytest.approx(-0.001)
