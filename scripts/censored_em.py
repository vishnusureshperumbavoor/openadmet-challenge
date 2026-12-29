#!/usr/bin/env python
"""Censored-aware EM-style LightGBM experiment (CPU).

Uses the raw challenge file's <endpoint>_modifier/bound values that the
exact-value training file discards. Per fold:
  1. Train MAE LightGBM on exact rows only.
  2. Predict censored rows in the training folds; clamp predictions to satisfy
     their bounds (pseudo-labels), weight 0.5.
  3. Retrain on exact + pseudo-labelled censored rows.
Compare OOF RAE (scored scale) vs the exact-only model, same seed/folds.
Outputs work/censored_em_report.json and work/censored_em_oof.csv.
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from _bootstrap import ROOT, load_config
from admet.descriptors import featurize
from admet.metrics import endpoint_rae
from admet.schema import REGRESSION_ENDPOINTS

PARAMS = dict(
    objective="regression_l1", n_estimators=500, learning_rate=0.03,
    num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
    min_child_samples=10, reg_lambda=1.0, n_jobs=-1, verbosity=-1,
)
SEED = 42
CENSOR_W = 0.5


def main() -> None:
    cfg = load_config(ROOT / "configs" / "base.yaml")
    processed = cfg.resolve("paths", "processed_dir")
    work = cfg.resolve("paths", "work_dir")
    reg = pd.read_csv(processed / "train_regression.csv").merge(
        pd.read_csv(processed / "folds.csv"), on="compound_id", how="left")
    rawlin = pd.read_csv(processed / "train_raw.csv").set_index("compound_id")
    challenge_raw = pd.read_csv(
        cfg.resolve("paths", "raw_dir") / "pharebio-challenge-TRAIN_raw.csv"
    ).set_index("Molecule_Name")

    X, valid = featurize(reg["smiles"].tolist(), int(cfg.split.radius), int(cfg.split.n_bits))
    data = reg.iloc[valid].reset_index(drop=True)
    fold = data["fold"].to_numpy()
    ids = data["compound_id"].to_numpy()
    print(f"features {X.shape}", flush=True)

    report = {}
    oof_out = pd.DataFrame({"compound_id": ids})
    for ep in REGRESSION_ENDPOINTS:
        key = ep.key
        y_scored = data[key].to_numpy(dtype=float)
        exact = np.isfinite(y_scored)
        y_lin = np.array([rawlin[key].get(i, np.nan) for i in ids], dtype=float)
        mods = np.array([str(challenge_raw[f"{key}_modifier"].get(i, "") or "") for i in ids])
        bounds_raw = np.array([challenge_raw[key].get(i, np.nan) for i in ids], dtype=float)
        bounds = np.log10(bounds_raw) if ep.scale == "log10" else bounds_raw
        censored = np.isin(mods, ["<", ">"]) & np.isfinite(bounds)

        oof_init = np.full(len(data), np.nan)
        oof_em = np.full(len(data), np.nan)
        for k in sorted(np.unique(fold)):
            tr_exact = exact & (fold != k)
            va = exact & (fold == k)
            m0 = LGBMRegressor(**PARAMS, random_state=SEED + int(k)).fit(X[tr_exact], y_scored[tr_exact])
            oof_init[va] = m0.predict(X[va])
            tr_cens = censored & (fold != k)
            if tr_cens.any():
                pc = m0.predict(X[tr_cens])
                b = bounds[tr_cens]
                md = mods[tr_cens]
                pseudo = np.where(md == "<", np.minimum(pc, b), np.maximum(pc, b))
                X2 = np.vstack([X[tr_exact], X[tr_cens]])
                y2 = np.concatenate([y_scored[tr_exact], pseudo])
                w2 = np.concatenate([np.ones(tr_exact.sum()), np.full(tr_cens.sum(), CENSOR_W)])
                m1 = LGBMRegressor(**PARAMS, random_state=SEED + int(k)).fit(X2, y2, sample_weight=w2)
            else:
                m1 = m0
            oof_em[va] = m1.predict(X[va])

        def fold_mean(oof_scored):
            lin = 10 ** oof_scored if ep.scale == "log10" else oof_scored
            vals = []
            for k in sorted(np.unique(fold)):
                va = exact & (fold == k)
                vals.append(endpoint_rae(y_lin[va], lin[va], ep))
            return float(np.mean(vals)), [float(v) for v in vals]

        ri, fi = fold_mean(oof_init)
        re_, fe = fold_mean(oof_em)
        report[key] = {
            "n_exact": int(exact.sum()), "n_censored": int(censored.sum()),
            "rae_exact_only_foldmean": ri, "rae_censored_em_foldmean": re_,
            "folds_exact": fi, "folds_em": fe,
        }
        oof_out[key] = oof_em
        print(f"{key}: exact-only {ri:.4f} -> censored-EM {re_:.4f} (n_censored={int(censored.sum())})", flush=True)

    report["macro_exact"] = float(np.mean([v["rae_exact_only_foldmean"] for v in report.values() if isinstance(v, dict)]))
    report["macro_em"] = float(np.mean([v["rae_censored_em_foldmean"] for v in report.values() if isinstance(v, dict)]))
    (work / "censored_em_report.json").write_text(json.dumps(report, indent=2))
    oof_out.to_csv(work / "censored_em_oof.csv", index=False)
    print(json.dumps({"macro_exact": report["macro_exact"], "macro_em": report["macro_em"]}, indent=2))


if __name__ == "__main__":
    main()
