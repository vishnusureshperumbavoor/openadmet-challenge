from __future__ import annotations

import numpy as np
import pandas as pd

from admet.config import Config
from admet.schema import REGRESSION_ENDPOINTS
from admet.submission import (
    build_classification,
    build_regression,
    validate_classification,
    validate_regression,
)

CFG_TREE = {
    "submission": {
        "regression_columns": {ep.key: ep.key for ep in REGRESSION_ENDPOINTS},
        "classification_column": "hERG_Tier",
        "clip": {"PPB_fu": [0.0005, 1.0], "RPTEC_Cytotoxicity": [0.0, 100.0]},
    }
}


def _preds(n=4):
    return pd.DataFrame({
        "compound_id": [f"c{i}" for i in range(n)],
        "HLM_CLint": np.linspace(0.5, 5.0, n),
        "MDCK-MDR1_Papp": np.linspace(1.0, 50.0, n),
        "PPB_fu": np.linspace(0.01, 0.9, n),
        "RPTEC_Cytotoxicity": np.linspace(1.0, 90.0, n),
    })


def test_build_regression_roundtrips_and_validates():
    cfg = Config(CFG_TREE)
    preds = _preds()
    out = build_regression(preds, cfg)
    assert list(out.columns) == ["compound_id", *[ep.key for ep in REGRESSION_ENDPOINTS]]
    assert validate_regression(out, preds["compound_id"].tolist(), cfg) == []


def test_regression_rejects_nonpositive_log_endpoint():
    cfg = Config(CFG_TREE)
    out = build_regression(_preds(), cfg)
    out.loc[0, "PPB_fu"] = -0.1
    problems = validate_regression(out, out["compound_id"].tolist(), cfg)
    assert any("PPB_fu" in p and "> 0" in p for p in problems)


def test_regression_rejects_wrong_ids():
    cfg = Config(CFG_TREE)
    out = build_regression(_preds(), cfg)
    problems = validate_regression(out, ["x", "y", "z", "w"], cfg)
    assert any("ID" in p for p in problems)


def test_classification_clips_and_validates():
    cfg = Config(CFG_TREE)
    preds = pd.DataFrame({"compound_id": ["a", "b", "c"], "hERG_Tier": [0.4, 1.6, 2.4]})
    out = build_classification(preds, cfg)
    assert out["hERG_Tier"].tolist() == [0, 2, 2]
    assert validate_classification(out, ["a", "b", "c"], cfg) == []


def test_classification_rejects_out_of_range():
    cfg = Config(CFG_TREE)
    bad = pd.DataFrame({"compound_id": ["a"], "hERG_Tier": [3]})
    problems = validate_classification(bad, ["a"], cfg)
    assert problems
