import numpy as np
import pytest

from station_rl.tierp_calibration import fit_slopes, scaled_metrics


def test_fit_slopes_per_h_and_scaled_gate():
    pred = [np.array([1.0, 2.0]), np.array([2.0, 4.0])]
    true = [np.array([2.0, 4.0]), np.array([1.0, 2.0])]

    slopes = fit_slopes([pred], [true])
    out = scaled_metrics(pred, true, slopes, alpha=0.25)

    assert slopes == pytest.approx([2.0, 0.5])
    assert out["h_star"] == 2
    assert [row["cum_mse"] for row in out["per_h"]] == pytest.approx([0.0, 0.0])
    assert out["per_h"][0]["cum_bias"] == pytest.approx(0.0)


def test_fit_slopes_reuses_one_for_zero_prediction_energy():
    slopes = fit_slopes([[np.array([0.0, 0.0])]],
                        [[np.array([1.0, 2.0])]])

    assert slopes == [1.0]
