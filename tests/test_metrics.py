from __future__ import annotations

import numpy as np
import pytest

from admet.metrics import endpoint_rae, mcc, macro_rae, rae
from admet.schema import REGRESSION_ENDPOINTS


def test_rae_perfect_is_zero():
    y = np.array([1.0, 2.0, 3.0])
    assert rae(y, y) == pytest.approx(0.0)


def test_rae_mean_predictor_is_one():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert rae(y, np.full_like(y, y.mean())) == pytest.approx(1.0)


def test_log_scored_endpoint_uses_log_scale():
    ep = REGRESSION_ENDPOINTS[0]
    true = np.array([1.0, 10.0, 100.0])
    pred = np.array([10.0, 10.0, 10.0])
    # In log10 space truth is [0,1,2] and pred is [1,1,1]; that is the mean
    # predictor in log space, so RAE is exactly 1.
    assert endpoint_rae(true, pred, ep) == pytest.approx(1.0)


def test_macro_rae_averages_endpoints():
    yt = {ep.key: np.array([1.0, 2.0, 3.0]) for ep in REGRESSION_ENDPOINTS}
    yp = {ep.key: np.array([1.0, 2.0, 3.0]) for ep in REGRESSION_ENDPOINTS}
    yp[REGRESSION_ENDPOINTS[0].key] = np.array([2.0, 2.0, 2.0])
    score = macro_rae(yt, yp)
    assert 0.0 < score < 1.0


def test_mcc_perfect_and_inverse():
    y = np.array([0, 1, 2, 0, 1, 2])
    assert mcc(y, y) == pytest.approx(1.0)
    # Cyclic permutation of the labels across three balanced classes -> -1/(C-1).
    flipped = np.array([1, 2, 0, 1, 2, 0])
    assert mcc(y, flipped) == pytest.approx(-0.5)


def test_mcc_constant_prediction_is_zero():
    y = np.array([0, 1, 2, 1, 2])
    assert mcc(y, np.zeros_like(y)) == pytest.approx(0.0)
