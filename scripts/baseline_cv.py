#!/usr/bin/env python
"""Descriptor + LightGBM baseline for both tracks.

CPU-only, fast, and intentionally different from the GNN. Produces:
  work/baseline_oof_regression.csv   out-of-fold linear-unit predictions
  work/baseline_oof_herg.csv         out-of-fold tiers
  work/baseline_test_regression.csv  test predictions (linear units)
  work/baseline_test_herg.csv        test tiers
  work/baseline_cv.json              per-fold and mean metrics

Use scripts/blend.py afterwards to combine with the GNN.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor

from _bootstrap import ROOT, load_config

from admet.data import inverse_transform
from admet.descriptors import featurize
from admet.metrics import mcc, rae
from admet.schema import REGRESSION_ENDPOINTS
from admet.submission import clip_endpoint

REG_PARAMS = dict(
    n_estimators=600, learning_rate=0.03, num_leaves=31, subsample=0.8,
    colsample_bytree=0.5, min_child_samples=10, reg_lambda=1.0,
    n_jobs=-1, verbosity=-1,
)
CLF_PARAMS = dict(
    n_estimators=600, learning_rate=0.03, num_leaves=31, subsample=0.8,
    colsample_bytree=0.5, min_child_samples=10, reg_lambda=1.0,
    n_jobs=-1, verbosity=-1, objective="multiclass", num_class=3,
)


def _fit_reg(X, y, seed):
    return LGBMRegressor(**REG_PARAMS, random_state=seed).fit(X, y)


def _fit_clf(X, y, seed):
    return LGBMClassifier(**CLF_PARAMS, random_state=seed).fit(X, y)


def _proba_full(model, X) -> np.ndarray:
    proba = model.predict_proba(X)
    full = np.zeros((len(X), 3), dtype=float)
    for j, cls in enumerate(model.classes_):
        full[:, int(cls)] = proba[:, j]
    return full


def run_regression(cfg, processed, work, seed):
    table = pd.read_csv(processed / "train_regression.csv")
    folds = pd.read_csv(processed / "folds.csv")
    table = table.merge(folds, on="compound_id", how="left")
    raw = pd.read_csv(processed / "train_raw.csv")

    X, valid = featurize(table["smiles"].tolist(), int(cfg.split.radius), int(cfg.split.n_bits))
    data = table.iloc[valid].reset_index(drop=True)
    fold = data["fold"].to_numpy()
    n = len(data)
    n_folds = int(fold.max()) + 1

    oof_vals = {ep.key: np.full(n, np.nan) for ep in REGRESSION_ENDPOINTS}
    fold_rows = []
    for k in range(n_folds):
        row = {"fold": k}
        for ep in REGRESSION_ENDPOINTS:
            mask = data[ep.key].notna().to_numpy()
            tr = mask & (fold != k)
            va = mask & (fold == k)
            if va.sum() == 0 or tr.sum() < 10:
                continue
            model = _fit_reg(X[tr], data.loc[tr, ep.key].to_numpy(), seed + k)
            pred_t = model.predict(X[va])
            how = cfg.train.target_transform.get(ep.key, "identity")
            oof_vals[ep.key][va] = inverse_transform(pred_t, how)
            row[f"RAE_{ep.key}"] = float(rae(data.loc[va, ep.key].to_numpy(), pred_t))
        if f"RAE_{REGRESSION_ENDPOINTS[0].key}" not in row:
            continue
        vals = [row[f"RAE_{ep.key}"] for ep in REGRESSION_ENDPOINTS if f"RAE_{ep.key}" in row]
        row["MA_RAE"] = float(np.mean(vals)) if vals else float("nan")
        fold_rows.append(row)

    oof = pd.DataFrame({"compound_id": data["compound_id"].to_numpy()})
    for ep in REGRESSION_ENDPOINTS:
        oof[ep.key] = clip_endpoint(ep.key, pd.Series(oof_vals[ep.key]), cfg).values
    oof.to_csv(work / "baseline_oof_regression.csv", index=False)

    # Final models trained on all rows with a measurement.
    test = pd.read_csv(processed / "test.csv")
    Xte, te_valid = featurize(test["smiles"].tolist(), int(cfg.split.radius), int(cfg.split.n_bits))
    te = test.iloc[te_valid].reset_index(drop=True)
    preds = pd.DataFrame({"compound_id": te["compound_id"].to_numpy()})
    for ep in REGRESSION_ENDPOINTS:
        mask = data[ep.key].notna().to_numpy()
        model = _fit_reg(X[mask], data.loc[mask, ep.key].to_numpy(), seed)
        how = cfg.train.target_transform.get(ep.key, "identity")
        pred = inverse_transform(model.predict(Xte), how)
        preds[ep.key] = clip_endpoint(ep.key, pd.Series(pred), cfg).values

    invalid = test[test["smiles"].isna()]
    if len(invalid):
        pad = pd.DataFrame({"compound_id": invalid["compound_id"].to_numpy()})
        for ep in REGRESSION_ENDPOINTS:
            pad[ep.key] = float(raw[ep.key].median())
        preds = pd.concat([preds, pad], ignore_index=True)
    preds = test[["compound_id"]].merge(preds, on="compound_id", how="left")
    preds.to_csv(work / "baseline_test_regression.csv", index=False)

    mean = {c: float(pd.DataFrame(fold_rows)[c].mean()) for c in pd.DataFrame(fold_rows).columns if c.startswith("RAE") or c == "MA_RAE"} if fold_rows else {}
    return {"folds": fold_rows, "mean": mean}


def run_classification(cfg, processed, work, seed):
    table = pd.read_csv(processed / "train_herg.csv")
    folds = pd.read_csv(processed / "folds.csv")
    table = table.merge(folds, on="compound_id", how="left")
    X, valid = featurize(table["smiles"].tolist(), int(cfg.split.radius), int(cfg.split.n_bits))
    data = table.iloc[valid].reset_index(drop=True)
    y = data["hERG_Tier"].to_numpy().astype(int)
    fold = data["fold"].to_numpy()
    n_folds = int(fold.max()) + 1

    oof = pd.DataFrame({"compound_id": data["compound_id"].to_numpy(), "hERG_Tier": np.nan})
    fold_rows = []
    for k in range(n_folds):
        tr = fold != k
        va = fold == k
        if va.sum() == 0 or tr.sum() < 10:
            continue
        model = _fit_clf(X[tr], y[tr], seed + k)
        tier = _proba_full(model, X[va]).argmax(axis=1)
        oof.loc[va, "hERG_Tier"] = tier
        fold_rows.append({"fold": k, "n": int(va.sum()), "MCC": mcc(y[va], tier)})
    oof.to_csv(work / "baseline_oof_herg.csv", index=False)

    test = pd.read_csv(processed / "test.csv")
    Xte, te_valid = featurize(test["smiles"].tolist(), int(cfg.split.radius), int(cfg.split.n_bits))
    te = test.iloc[te_valid].reset_index(drop=True)
    model = _fit_clf(X, y, seed)
    preds = pd.DataFrame({
        "compound_id": te["compound_id"].to_numpy(),
        "hERG_Tier": _proba_full(model, Xte).argmax(axis=1),
    })
    invalid = test[test["smiles"].isna()]
    if len(invalid):
        mode = int(pd.Series(y).mode().iloc[0])
        pad = pd.DataFrame({"compound_id": invalid["compound_id"].to_numpy(), "hERG_Tier": mode})
        preds = pd.concat([preds, pad], ignore_index=True)
    preds = test[["compound_id"]].merge(preds, on="compound_id", how="left")
    preds.to_csv(work / "baseline_test_herg.csv", index=False)

    mean = {
        "MCC": float(pd.DataFrame(fold_rows)["MCC"].mean()),
        "MCC_std": float(pd.DataFrame(fold_rows)["MCC"].std()),
    } if fold_rows else {}
    return {"folds": fold_rows, "mean": mean}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    ap.add_argument("--track", choices=["regression", "classification", "both"], default="both")
    args = ap.parse_args()
    cfg = load_config(args.config)
    processed = cfg.resolve("paths", "processed_dir")
    work = cfg.resolve("paths", "work_dir")
    work.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.project.seed)

    result = {}
    if args.track in ("regression", "both"):
        result["regression"] = run_regression(cfg, processed, work, seed)
    if args.track in ("classification", "both"):
        result["classification"] = run_classification(cfg, processed, work, seed)

    dest = work / "baseline_cv.json"
    dest.write_text(json.dumps(result, indent=2))
    print(json.dumps(result.get("regression", {}).get("mean", {}), indent=2))
    print(json.dumps(result.get("classification", {}).get("mean", {}), indent=2))
    print(f"Wrote {dest}")


if __name__ == "__main__":
    main()
