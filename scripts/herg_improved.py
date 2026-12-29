#!/usr/bin/env python
"""Improved hERG model: probability/multiplier tuning + continuous-inhibition regression.

Reuses the scaffold folds from data/processed/folds.csv. Evaluates, on OOF
predictions, several ways to turn model scores into tiers and picks the best
by OOF MCC:

  clf_argmax, clf_tuned, clfbal_argmax, clfbal_tuned,
  reg_default (30/70 thresholds), reg_tuned, ens_clf_reg, ens_clfbal_reg

Writes work/herg_improved_report.json, work/test_predictions_herg_improved.csv
and submission/submission_herg_improved.csv (validated). The original
submission/submission_herg.csv is left untouched.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor

from _bootstrap import ROOT, load_config
from admet.descriptors import featurize
from admet.metrics import mcc
from admet.submission import build_classification, validate_classification, write

SEEDS = [42, 43, 44]
CLF_PARAMS = dict(
    n_estimators=600, learning_rate=0.03, num_leaves=31, subsample=0.8,
    subsample_freq=1, colsample_bytree=0.5, min_child_samples=10, reg_lambda=1.0,
    n_jobs=-1, verbosity=-1, objective="multiclass", num_class=3,
)
REG_PARAMS = dict(
    n_estimators=600, learning_rate=0.03, num_leaves=31, subsample=0.8,
    subsample_freq=1, colsample_bytree=0.5, min_child_samples=10, reg_lambda=1.0,
    n_jobs=-1, verbosity=-1,
)


def _proba_full(model, X):
    proba = model.predict_proba(X)
    full = np.zeros((len(X), 3), dtype=float)
    for j, cls in enumerate(model.classes_):
        full[:, int(cls)] = proba[:, j]
    return full


def _fit_predict_proba(Xtr, ytr, Xva, test_X, balanced):
    acc_va = np.zeros((len(Xva), 3))
    acc_te = np.zeros((len(test_X), 3))
    kw = dict(CLF_PARAMS)
    if balanced:
        kw["class_weight"] = "balanced"
    for s in SEEDS:
        m = LGBMClassifier(**kw, random_state=s).fit(Xtr, ytr)
        acc_va += _proba_full(m, Xva)
        acc_te += _proba_full(m, test_X)
    return acc_va / len(SEEDS), acc_te / len(SEEDS)


def _fit_predict_reg(Xtr, ytr, Xva, test_X):
    acc_va = np.zeros(len(Xva))
    acc_te = np.zeros(len(test_X))
    for s in SEEDS:
        m = LGBMRegressor(**REG_PARAMS, random_state=s).fit(Xtr, ytr)
        acc_va += m.predict(Xva)
        acc_te += m.predict(test_X)
    return acc_va / len(SEEDS), acc_te / len(SEEDS)


def _tune_multipliers(proba, y):
    def score(w1, w2):
        pred = np.argmax(proba * np.array([1.0, w1, w2]), axis=1)
        return mcc(y, pred)

    best = (-2.0, 1.0, 1.0)
    for w1 in np.arange(0.5, 4.01, 0.25):
        for w2 in np.arange(0.5, 3.01, 0.25):
            s = score(float(w1), float(w2))
            if s > best[0]:
                best = (s, float(w1), float(w2))
    _, b1, b2 = best
    for w1 in np.arange(max(0.1, b1 - 0.25), b1 + 0.26, 0.05):
        for w2 in np.arange(max(0.1, b2 - 0.25), b2 + 0.26, 0.05):
            s = score(float(w1), float(w2))
            if s > best[0]:
                best = (s, float(w1), float(w2))
    return best[1], best[2], best[0]


def _tune_thresholds(pred_inh, y):
    def to_tier(v, t1, t2):
        return np.where(v < t1, 0, np.where(v < t2, 1, 2))

    best = (-2.0, 30.0, 70.0)
    for t1 in np.arange(10, 51, 2):
        for t2 in np.arange(45, 91, 2):
            if t2 <= t1 + 9:
                continue
            s = mcc(y, to_tier(pred_inh, float(t1), float(t2)))
            if s > best[0]:
                best = (s, float(t1), float(t2))
    return best[1], best[2], best[0]


def _reg_soft_proba(pred_inh, centers, scale=25.0):
    d2 = ((pred_inh[:, None] - np.asarray(centers)[None, :]) / scale) ** 2
    p = np.exp(-d2)
    return p / p.sum(axis=1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    processed = cfg.resolve("paths", "processed_dir")
    work = cfg.resolve("paths", "work_dir")
    work.mkdir(parents=True, exist_ok=True)

    table = pd.read_csv(processed / "train_herg.csv")
    folds = pd.read_csv(processed / "folds.csv")
    table = table.merge(folds, on="compound_id", how="left")

    # Continuous inhibition from the released train file (dropped in processing).
    raw_train = pd.read_csv(cfg.resolve("paths", "raw_dir") / cfg.data.train_file)
    inh = raw_train.set_index(cfg.data.id_column)[cfg.data.columns["hERG_Inhibition"]]
    table["hERG_Inhibition"] = table["compound_id"].map(inh)
    assert table["hERG_Inhibition"].notna().all(), "continuous hERG_Inhibition missing for some rows"
    # Extreme percent values (e.g. -276%) are assay artefacts; they sit far
    # from the 30/70 tier cuts either way.
    y_inh = table["hERG_Inhibition"].clip(-10, 110).to_numpy(dtype=float)

    X, valid = featurize(table["smiles"].tolist(), int(cfg.split.radius), int(cfg.split.n_bits))
    data = table.iloc[valid].reset_index(drop=True)
    y = data["hERG_Tier"].to_numpy().astype(int)
    y_inh = y_inh[valid]
    fold = data["fold"].to_numpy()
    n = len(data)

    test = pd.read_csv(processed / "test.csv")
    Xte, te_valid = featurize(test["smiles"].tolist(), int(cfg.split.radius), int(cfg.split.n_bits))
    assert len(te_valid) == len(test), "unparseable test SMILES need fallback handling"

    oof_clf = np.full((n, 3), np.nan)
    oof_bal = np.full((n, 3), np.nan)
    oof_reg = np.full(n, np.nan)
    te_clf = np.zeros((len(test), 3))
    te_bal = np.zeros((len(test), 3))
    te_reg = np.zeros(len(test))

    for k in sorted(np.unique(fold)):
        tr, va = fold != k, fold == k
        print(f"fold {k}: train {tr.sum()} val {va.sum()}", flush=True)
        oof_clf[va], p = _fit_predict_proba(X[tr], y[tr], X[va], Xte, balanced=False)
        te_clf += p / len(np.unique(fold))
        oof_bal[va], p = _fit_predict_proba(X[tr], y[tr], X[va], Xte, balanced=True)
        te_bal += p / len(np.unique(fold))
        oof_reg[va], p = _fit_predict_reg(X[tr], y_inh[tr], X[va], Xte)
        te_reg += p / len(np.unique(fold))

    centers = [float(y_inh[y == c].mean()) for c in (0, 1, 2)]
    w_clf = _tune_multipliers(oof_clf, y)
    w_bal = _tune_multipliers(oof_bal, y)
    thr = _tune_thresholds(oof_reg, y)

    def from_proba(proba, w):
        return np.argmax(proba * np.array([1.0, w[0], w[1]]), axis=1)

    def from_reg(v, t):
        return np.where(v < t[0], 0, np.where(v < t[1], 1, 2))

    def ens(proba, w, reg_v):
        p = proba * np.array([1.0, w[0], w[1]])
        p = p / p.sum(axis=1, keepdims=True)
        return np.argmax(0.5 * p + 0.5 * _reg_soft_proba(reg_v, centers), axis=1)

    candidates_oof = {
        "clf_argmax": np.argmax(oof_clf, axis=1),
        "clf_tuned": from_proba(oof_clf, w_clf),
        "clfbal_argmax": np.argmax(oof_bal, axis=1),
        "clfbal_tuned": from_proba(oof_bal, w_bal),
        "reg_default": from_reg(oof_reg, (30.0, 70.0)),
        "reg_tuned": from_reg(oof_reg, thr),
        "ens_clf_reg": ens(oof_clf, w_clf, oof_reg),
        "ens_clfbal_reg": ens(oof_bal, w_bal, oof_reg),
    }
    candidates_test = {
        "clf_argmax": np.argmax(te_clf, axis=1),
        "clf_tuned": from_proba(te_clf, w_clf),
        "clfbal_argmax": np.argmax(te_bal, axis=1),
        "clfbal_tuned": from_proba(te_bal, w_bal),
        "reg_default": from_reg(te_reg, (30.0, 70.0)),
        "reg_tuned": from_reg(te_reg, thr),
        "ens_clf_reg": ens(te_clf, w_clf, te_reg),
        "ens_clfbal_reg": ens(te_bal, w_bal, te_reg),
    }
    scores = {name: float(mcc(y, pred)) for name, pred in candidates_oof.items()}
    best_name = max(scores, key=scores.get)
    best_pred = candidates_oof[best_name]

    recall = {}
    for c in (0, 1, 2):
        mask = y == c
        recall[str(c)] = float((best_pred[mask] == c).mean()) if mask.any() else None

    report = {
        "oof_mcc": scores,
        "best_method": best_name,
        "best_oof_mcc": scores[best_name],
        "clf_multipliers_w1_w2": [w_clf[0], w_clf[1]],
        "clfbal_multipliers_w1_w2": [w_bal[0], w_bal[1]],
        "reg_thresholds_t1_t2": [thr[0], thr[1]],
        "reg_tier_centers": centers,
        "best_oof_recall_by_tier": recall,
        "test_tier_counts": {str(k): int(v) for k, v in pd.Series(candidates_test[best_name]).value_counts().sort_index().items()},
        "seeds": SEEDS,
    }
    print(json.dumps(report, indent=2), flush=True)

    pd.DataFrame({
        "compound_id": data["compound_id"].values,
        "hERG_Tier_true": y,
        "pred_clf": np.argmax(oof_clf, axis=1),
        "pred_best": best_pred,
        "p0": oof_clf[:, 0], "p1": oof_clf[:, 1], "p2": oof_clf[:, 2],
        "pred_inhibition": oof_reg,
    }).to_csv(work / "herg_improved_oof.csv", index=False)

    preds = pd.DataFrame({"compound_id": test["compound_id"].values,
                          "hERG_Tier": candidates_test[best_name].astype(int)})
    preds.to_csv(work / "test_predictions_herg_improved.csv", index=False)

    raw_test = pd.read_csv(cfg.resolve("paths", "raw_dir") / cfg.data.test_file).rename(
        columns={cfg.data.id_column: "compound_id", cfg.data.smiles_column: "smiles"})
    built = build_classification(preds, cfg, test_frame=raw_test[["compound_id", "smiles"]])
    expected = pd.read_csv(processed / "test_ids.csv")["compound_id"].astype(str).tolist()
    problems = validate_classification(built, expected, cfg)
    if problems:
        raise SystemExit(f"built submission invalid: {problems}")
    out = cfg.resolve("paths", "submission_dir") / "submission_herg_improved.csv"
    write(built, out)
    print(f"Wrote {out} and {work / 'test_predictions_herg_improved.csv'}")

    (work / "herg_improved_report.json").write_text(json.dumps(report, indent=2))
    print(f"Wrote {work / 'herg_improved_report.json'}")


if __name__ == "__main__":
    main()
