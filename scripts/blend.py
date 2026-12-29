#!/usr/bin/env python
"""Blend GNN and descriptor-baseline predictions using out-of-fold weights.

Weights are chosen per endpoint on the scaffold-CV OOF predictions (in the
scored log/linear space), then applied to the test predictions.

Inputs (from run_cv.py / baseline_cv.py / predict.py):
  work/oof_regression.csv, work/oof_herg.csv
  work/baseline_oof_regression.csv, work/baseline_oof_herg.csv
  work/test_predictions_regression.csv, work/baseline_test_regression.csv
  work/test_predictions_herg.csv, work/baseline_test_herg.csv

Outputs:
  work/test_predictions_regression_blend.csv
  work/test_predictions_herg_blend.csv
  work/blend_report.json
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from _bootstrap import ROOT, load_config

from admet.metrics import endpoint_rae, mcc
from admet.schema import REGRESSION_ENDPOINTS
from admet.submission import clip_endpoint


def best_blend_weight(truth, gnn, base, ep, steps: int = 51):
    """Grid-search w in [0,1] for w*gnn + (1-w)*base on the scored scale."""
    grid = np.linspace(0.0, 1.0, steps)
    scores = []
    for w in grid:
        pred = w * np.asarray(gnn, dtype=float) + (1.0 - w) * np.asarray(base, dtype=float)
        scores.append(endpoint_rae(truth, pred, ep))
    i = int(np.nanargmin(scores))
    return float(grid[i]), float(scores[i])


def blend_regression(cfg, work, processed, report):
    raw = pd.read_csv(processed / "train_raw.csv")
    gnn = pd.read_csv(work / "oof_regression.csv")
    base = pd.read_csv(work / "baseline_oof_regression.csv")
    df = gnn.merge(base, on="compound_id", suffixes=("_gnn", "_base"))
    df = df.merge(raw, on="compound_id", how="left")

    weights = {}
    for ep in REGRESSION_ENDPOINTS:
        gcol, bcol = f"{ep.key}_gnn", f"{ep.key}_base"
        if gcol not in df or bcol not in df:
            continue
        mask = df[ep.key].notna() & df[gcol].notna() & df[bcol].notna()
        if mask.sum() < 10:
            continue
        truth = df.loc[mask, ep.key].to_numpy()
        w, score = best_blend_weight(truth, df.loc[mask, gcol], df.loc[mask, bcol], ep)
        weights[ep.key] = w
        report["regression"][ep.key] = {
            "weight_gnn": w,
            "rae_gnn": endpoint_rae(truth, df.loc[mask, gcol], ep),
            "rae_baseline": endpoint_rae(truth, df.loc[mask, bcol], ep),
            "rae_blend": score,
        }

    gtest = pd.read_csv(work / "test_predictions_regression.csv")
    btest = pd.read_csv(work / "baseline_test_regression.csv")
    test = gtest.merge(btest, on="compound_id", suffixes=("_gnn", "_base"))
    out = pd.DataFrame({"compound_id": test["compound_id"]})
    for ep in REGRESSION_ENDPOINTS:
        gcol, bcol = f"{ep.key}_gnn", f"{ep.key}_base"
        w = weights.get(ep.key, 1.0)
        if gcol in test and bcol in test:
            out[ep.key] = w * test[gcol] + (1.0 - w) * test[bcol]
        elif gcol in test:
            out[ep.key] = test[gcol]
        else:
            out[ep.key] = np.nan
        out[ep.key] = clip_endpoint(ep.key, out[ep.key], cfg)
    dest = work / "test_predictions_regression_blend.csv"
    out.to_csv(dest, index=False)
    report["regression"]["_weights"] = weights
    report["regression"]["_output"] = str(dest)


def blend_classification(cfg, work, processed, report):
    truth = pd.read_csv(processed / "train_herg.csv")[["compound_id", "hERG_Tier"]]
    gnn = pd.read_csv(work / "oof_herg.csv").merge(truth, on="compound_id", how="inner")
    base = pd.read_csv(work / "baseline_oof_herg.csv").merge(truth, on="compound_id", how="inner")

    g_mcc = mcc(gnn["hERG_Tier_y"], gnn["hERG_Tier_x"])
    b_mcc = mcc(base["hERG_Tier_y"], base["hERG_Tier_x"])
    choice = "gnn" if g_mcc >= b_mcc else "baseline"
    report["classification"] = {"mcc_gnn": g_mcc, "mcc_baseline": b_mcc, "chosen": choice}

    src = work / ("test_predictions_herg.csv" if choice == "gnn" else "baseline_test_herg.csv")
    if src.exists():
        df = pd.read_csv(src)
        dest = work / "test_predictions_herg_blend.csv"
        df.to_csv(dest, index=False)
        report["classification"]["_output"] = str(dest)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    work = cfg.resolve("paths", "work_dir")
    processed = cfg.resolve("paths", "processed_dir")

    report = {"regression": {}, "classification": {}}
    if (work / "oof_regression.csv").exists() and (work / "baseline_oof_regression.csv").exists():
        blend_regression(cfg, work, processed, report)
    else:
        print("Skipping regression blend: need both OOF prediction files.")
    if (work / "oof_herg.csv").exists() and (work / "baseline_oof_herg.csv").exists():
        blend_classification(cfg, work, processed, report)
    else:
        print("Skipping hERG blend: need both OOF prediction files.")

    dest = work / "blend_report.json"
    dest.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"Wrote {dest}")


if __name__ == "__main__":
    main()
