import numpy as np
import pytest

from station_rl.evac_calibration import least_squares_scale


def test_least_squares_scale_is_nonnegative_bounded_and_zero_safe():
    predicted = np.asarray([1.0, 1.0, 0.0])
    actual = np.asarray([0.5, 0.5, 1.0])
    assert least_squares_scale(predicted, actual) == pytest.approx(0.5)
    assert least_squares_scale(predicted, actual * 10.0) == 2.0
    assert least_squares_scale(np.zeros(3), actual) == 1.0
