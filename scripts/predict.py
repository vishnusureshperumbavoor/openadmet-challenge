#!/usr/bin/env python
"""Predict the test set and write intermediate predictions in linear units.

Unparseable test SMILES cannot go through the GNN; they are filled with
training-set fallbacks (per-endpoint median for regression, majority tier for
hERG) so every test row still receives a prediction.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from _bootstrap import ROOT, load_config, normalize_preds, parse_predictions

from admet import chemprop_runner as cp
from admet.data import inverse_transform
from admet.schema import REGRESSION_ENDPOINTS
from admet.submission import clip_endpoint


def _predict_subset(test: pd.DataFrame, model_dir, preds_path, cfg, task):
    valid = test[test["smiles"].notna()].reset_index(drop=True)
    preds = cp.predict(valid[["compound_id", "smiles"]], model_dir, preds_path, cfg)
    return valid, preds


def predict_regression(cfg) -> pd.DataFrame:
    processed = cfg.resolve("paths", "processed_dir")
    work = cfg.resolve("paths", "work_dir")
    test = pd.read_csv(processed / "test.csv")
    raw = pd.read_csv(processed / "train_raw.csv")

    valid, preds = _predict_subset(test, work / "model_regression", work / "pred_test_regression.csv", cfg, "regression")
    preds = normalize_preds(preds, list(cfg.train.regression_targets))

    out = pd.DataFrame({"compound_id": valid["compound_id"].values})
    for ep in REGRESSION_ENDPOINTS:
        how = cfg.train.target_transform.get(ep.key, "identity")
        out[ep.key] = inverse_transform(parse_predictions(preds, ep.key, "regression"), how)
        out[ep.key] = clip_endpoint(ep.key, out[ep.key], cfg).values

    invalid = test[test["smiles"].isna()]
    if len(invalid):
        fallback = {ep.key: float(raw[ep.key].median()) for ep in REGRESSION_ENDPOINTS}
        pad = pd.DataFrame({"compound_id": invalid["compound_id"].values, **{k: [v] * len(invalid) for k, v in fallback.items()}})
        out = pd.concat([out, pad], ignore_index=True)

    # Restore submission row order.
    out = test[["compound_id"]].merge(out, on="compound_id", how="left")
    dest = work / "test_predictions_regression.csv"
    out.to_csv(dest, index=False)
    print(f"Wrote {dest} ({len(out)} rows)")
    return out


def predict_classification(cfg) -> pd.DataFrame:
    processed = cfg.resolve("paths", "processed_dir")
    work = cfg.resolve("paths", "work_dir")
    test = pd.read_csv(processed / "test.csv")
    train_herg = pd.read_csv(processed / "train_herg.csv")

    valid, preds = _predict_subset(test, work / "model_herg", work / "pred_test_herg.csv", cfg, "classification")
    tiers = parse_predictions(preds, "hERG_Tier", "classification").astype(int)
    out = pd.DataFrame({"compound_id": valid["compound_id"].values, "hERG_Tier": tiers.values})

    invalid = test[test["smiles"].isna()]
    if len(invalid):
        mode = int(train_herg["hERG_Tier"].mode().iloc[0])
        pad = pd.DataFrame({"compound_id": invalid["compound_id"].values, "hERG_Tier": [mode] * len(invalid)})
        out = pd.concat([out, pad], ignore_index=True)

    out = test[["compound_id"]].merge(out, on="compound_id", how="left")
    dest = work / "test_predictions_herg.csv"
    out.to_csv(dest, index=False)
    print(f"Wrote {dest} ({len(out)} rows)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    ap.add_argument("--track", choices=["regression", "classification", "both"], default="both")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.track in ("regression", "both"):
        predict_regression(cfg)
    if args.track in ("classification", "both"):
        predict_classification(cfg)


if __name__ == "__main__":
    main()
