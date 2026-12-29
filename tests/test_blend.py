from __future__ import annotations

import numpy as np
import pytest

from admet.schema import REGRESSION_ENDPOINTS
from blend import best_blend_weight

# RPTEC is the linear endpoint, which keeps this test easy to reason about.
EP = REGRESSION_ENDPOINTS[3]


def test_weight_prefers_perfect_gnn():
    truth = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    gnn = truth.copy()
    base = np.full_like(truth, truth.mean())
    w, score = best_blend_weight(truth, gnn, base, EP)
    assert w == pytest.approx(1.0)
    assert score == pytest.approx(0.0)


def test_weight_prefers_perfect_baseline():
    truth = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    gnn = np.full_like(truth, truth.mean())
    base = truth.copy()
    w, score = best_blend_weight(truth, gnn, base, EP)
    assert w == pytest.approx(0.0)
    assert score == pytest.approx(0.0)


def test_blend_beats_both_components():
    truth = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    gnn = truth + 0.5      # biased high
    base = truth - 0.5     # biased low
    w, score = best_blend_weight(truth, gnn, base, EP)
    assert 0.0 < w < 1.0
    assert score < min(
        np.abs(gnn - truth).sum() / np.abs(truth - truth.mean()).sum(),
        np.abs(base - truth).sum() / np.abs(truth - truth.mean()).sum(),
    )
