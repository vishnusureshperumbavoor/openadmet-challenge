from __future__ import annotations

from admet.descriptors import DESCRIPTOR_FUNCS, featurize


def test_featurize_skips_invalid_and_reports_positions():
    X, valid = featurize(["CCO", "not-a-smiles", "c1ccccc1"])
    assert X.shape == (2, 2048 + len(DESCRIPTOR_FUNCS))
    assert valid.tolist() == [0, 2]


def test_featurize_empty_is_safe():
    X, valid = featurize([])
    assert X.shape[0] == 0
    assert valid.size == 0
