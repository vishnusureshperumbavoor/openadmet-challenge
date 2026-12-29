from __future__ import annotations

import numpy as np
import pandas as pd

from _bootstrap import normalize_preds, parse_predictions

TARGETS = ["HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu", "RPTEC_Cytotoxicity"]


def test_normalize_named_columns_is_identity():
    df = pd.DataFrame({"compound_id": ["a"], **{t: [1.0] for t in TARGETS}})
    out = normalize_preds(df, TARGETS)
    assert list(out.columns) == list(df.columns)


def test_normalize_positional_columns():
    df = pd.DataFrame({"smiles": ["CCO"], "pred_0": [1.0], "pred_1": [2.0], "pred_2": [3.0], "pred_3": [4.0]})
    out = normalize_preds(df, TARGETS)
    assert out["MDCK-MDR1_Papp"].iloc[0] == 2.0
    assert out["RPTEC_Cytotoxicity"].iloc[0] == 4.0


def test_parse_regression_from_positional():
    df = pd.DataFrame({"pred_0": [1.5]})
    assert parse_predictions(df, "HLM_CLint", "regression").iloc[0] == 1.5


def test_parse_classification_from_packed_prob_column():
    # This is the real Chemprop 2.3 multiclass layout: decoded class + packed probs.
    df = pd.DataFrame({
        "hERG_Tier": [1, 1],
        "hERG_Tier_prob": ["0.28,0.40,0.32", "0.10,0.20,0.70"],
    })
    tiers = parse_predictions(df, "hERG_Tier", "classification")
    assert tiers.tolist() == [1, 2]


def test_parse_classification_from_class_columns():
    df = pd.DataFrame({"hERG_Tier_0": [0.1, 0.2], "hERG_Tier_1": [0.7, 0.3], "hERG_Tier_2": [0.2, 0.5]})
    tiers = parse_predictions(df, "hERG_Tier", "classification")
    assert tiers.tolist() == [1, 2]


def test_parse_classification_from_positional_probs():
    df = pd.DataFrame({"pred_0": [0.8, 0.1], "pred_1": [0.1, 0.1], "pred_2": [0.1, 0.8]})
    tiers = parse_predictions(df, "hERG_Tier", "classification")
    assert tiers.tolist() == [0, 2]
