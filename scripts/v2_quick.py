#!/usr/bin/env python
"""V2 quick iteration (CPU, no GPU): MAE-objective LightGBM variants + blending.

- Per-endpoint LightGBM (regression_l1) on the scored scale, 2 seeds, fold models.
- Optional logit-target variant for the bounded endpoints (PPB_fu, RPTEC).
- Candidate selected per endpoint by mean per-fold RAE (scored scale).
- 3-way blend (Chemprop GNN / old baseline / v2 model) grid-searched on pooled
  OOF in linear space; nested leave-one-fold-out estimate of the same procedure.
- Scored-space shrinkage calibration toward the median, nested estimate; only
  applied to the final test predictions if the nested estimate improves RAE.
- hERG: nested (leave-one-fold-out) threshold/multiplier tuning audit on the
  saved improved-hERG OOF scores (no retraining).

Outputs (all under work/, submission/ is NOT touched):
  work/v2_oof_regression.csv, work/v2_test_regression.csv,
  work/submission_regression_v2.csv, work/v2_report.json
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from _bootstrap import ROOT, load_config
from admet.data import inverse_transform
from admet.descriptors import featurize
from admet.metrics import endpoint_rae, mcc
from admet.schema import REGRESSION_ENDPOINTS
from admet.submission import build_regression, clip_endpoint, validate_regression

SEEDS = [42, 43]
PARAMS = dict(
    objective="regression_l1", n_estimators=500, learning_rate=0.03,
    num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
    min_child_samples=10, reg_lambda=1.0, n_jobs=-1, verbosity=-1,
)
LOGIT_EPS = {"PPB_fu": ("frac", 1e-4, 0.9999), "RPTEC_Cytotoxicity": ("pct", 0.001, 0.999)}


def scored(x, ep):
    x = np.asarray(x, dtype=float)
    return np.log10(np.clip(x, 1e-12, None)) if ep.scale == "log10" else x


def rae_scored(y_lin, p_lin, ep):
    return endpoint_rae(np.asarray(y_lin, float), np.asarray(p_lin, float), ep)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def main() -> None:
    cfg = load_config(ROOT / "configs" / "base.yaml")
    processed = cfg.resolve("paths", "processed_dir")
    work = cfg.resolve("paths", "work_dir")

    reg = pd.read_csv(processed / "train_regression.csv")          # scored targets
    raw = pd.read_csv(processed / "train_raw.csv")                  # linear truth
    folds = pd.read_csv(processed / "folds.csv")
    test = pd.read_csv(processed / "test.csv")
    reg = reg.merge(folds, on="compound_id", how="left")
    raw_by_id = raw.set_index("compound_id")

    X, valid = featurize(reg["smiles"].tolist(), int(cfg.split.radius), int(cfg.split.n_bits))
    data = reg.iloc[valid].reset_index(drop=True)
    fold = data["fold"].to_numpy()
    Xte, te_valid = featurize(test["smiles"].tolist(), int(cfg.split.radius), int(cfg.split.n_bits))
    print(f"features train={X.shape} test={Xte.shape}", flush=True)

    oof_sel = pd.DataFrame({"compound_id": data["compound_id"].to_numpy()})
    test_sel = pd.DataFrame({"compound_id": test["compound_id"].to_numpy()})
    # fill test positions for unparseable rows later via merge; featurize keeps all here
    test_ids_valid = test.iloc[te_valid]["compound_id"].to_numpy()
    report = {"endpoints": {}}

    for ep in REGRESSION_ENDPOINTS:
        key = ep.key
        how = cfg.train.target_transform.get(key, "identity")
        y_scored_all = data[key].to_numpy(dtype=float)
        mask = np.isfinite(y_scored_all)
        candidates = {}

        # ---- candidate A: MAE on scored scale ----
        oof = np.full(len(data), np.nan)
        test_pred = np.zeros(len(te_valid))
        for k in sorted(np.unique(fold)):
            tr = mask & (fold != k)
            va = fold == k
            pa = []
            for s in SEEDS:
                m = LGBMRegressor(**PARAMS, random_state=s + int(k)).fit(X[tr], y_scored_all[tr])
                pa.append(m.predict(X[va]))
                test_pred += m.predict(Xte) / (len(SEEDS) * len(np.unique(fold)))
            oof[va] = np.mean(pa, axis=0)
        candidates["mae_scored"] = (oof, test_pred)

        # ---- candidate B: MAE on logit scale (bounded endpoints only) ----
        if key in LOGIT_EPS:
            kind, lo, hi = LOGIT_EPS[key]
            raw_vals = data["compound_id"].map(raw_by_id[key]).to_numpy(dtype=float)
            p = np.clip(raw_vals / 100.0, lo, hi) if kind == "pct" else np.clip(raw_vals, lo, hi)
            z = np.log(p / (1 - p))
            oof_z = np.full(len(data), np.nan)
            test_z = np.zeros(len(te_valid))
            for k in sorted(np.unique(fold)):
                tr = mask & (fold != k)
                va = fold == k
                pa = []
                for s in SEEDS:
                    mm = LGBMRegressor(**PARAMS, random_state=s + int(k)).fit(X[tr], z[tr])
                    pa.append(mm.predict(X[va]))
                    test_z += mm.predict(Xte) / (len(SEEDS) * len(np.unique(fold)))
                oof_z[va] = np.mean(pa, axis=0)
            oof_lin = sigmoid(oof_z) * (100.0 if kind == "pct" else 1.0)
            test_lin = sigmoid(test_z) * (100.0 if kind == "pct" else 1.0)
            # store in scored space for uniform handling below
            candidates["mae_logit"] = (scored(oof_lin, ep), scored(test_lin, ep))

        # ---- evaluate candidates (per-fold mean RAE, scored scale) ----
        y_lin = data["compound_id"].map(raw_by_id[key]).to_numpy(dtype=float)
        cand_scores = {}
        for cname, (oof_s, _tp) in candidates.items():
            oof_lin_c = inverse_transform(oof_s, how) if cname == "mae_scored" else unscored_from_scored(oof_s, ep)
            fr = []
            for k in sorted(np.unique(fold)):
                va = (fold == k) & np.isfinite(y_scored_all)
                fr.append(rae_scored(y_lin[va], oof_lin_c[va], ep))
            cand_scores[cname] = {"fold_mean_rae": float(np.mean(fr)), "folds": [float(x) for x in fr]}
        best = min(cand_scores, key=lambda c: cand_scores[c]["fold_mean_rae"])
        oof_s, test_s = candidates[best]
        if best == "mae_scored":
            oof_lin = inverse_transform(oof_s, how)
            test_lin = inverse_transform(test_s, how)
        else:
            oof_lin = unscored_from_scored(oof_s, ep)
            test_lin = unscored_from_scored(test_s, ep)
        oof_sel[key] = clip_endpoint(key, pd.Series(oof_lin), cfg).values
        tmp = pd.DataFrame({"compound_id": test_ids_valid, "v": clip_endpoint(key, pd.Series(test_lin), cfg).values})
        test_sel = test_sel.merge(tmp, on="compound_id", how="left")
        test_sel[key] = test_sel["v"] if "v" in test_sel else test_sel.get(key)
        test_sel = test_sel.drop(columns=["v"], errors="ignore")
        report["endpoints"][key] = {"candidates": cand_scores, "selected": best}
        print(key, "selected", best, cand_scores, flush=True)

    test_sel = test_sel[["compound_id"] + [ep.key for ep in REGRESSION_ENDPOINTS]]
    oof_sel.to_csv(work / "v2_oof_regression.csv", index=False)

    # ---- 3-way blend with existing Chemprop + old baseline ----
    gnn_oof = pd.read_csv(work / "oof_regression.csv")
    base_oof = pd.read_csv(work / "baseline_oof_regression.csv")
    gnn_te = pd.read_csv(work / "test_predictions_regression.csv")
    base_te = pd.read_csv(work / "baseline_test_regression.csv")
    truth = raw.set_index("compound_id")
    fold_by_id = folds.set_index("compound_id")["fold"]

    def grid_weights(y_lin, preds_lin, ep):
        best = (np.inf, (1.0, 0.0, 0.0))
        steps = np.arange(0, 1.01, 0.1)
        for wg in steps:
            for wb in steps:
                wv = 1.0 - wg - wb
                if wv < -1e-9:
                    continue
                p = wg * preds_lin[0] + wb * preds_lin[1] + wv * preds_lin[2]
                r = rae_scored(y_lin, p, ep)
                if r < best[0]:
                    best = (r, (float(wg), float(wb), float(wv)))
        return best

    final_oof = pd.DataFrame({"compound_id": oof_sel["compound_id"]})
    final_test = pd.DataFrame({"compound_id": test_sel["compound_id"]})
    for ep in REGRESSION_ENDPOINTS:
        key = ep.key
        df = (truth[[key]].join(gnn_oof.set_index("compound_id")[key], rsuffix="_g")
              .join(base_oof.set_index("compound_id")[key], rsuffix="_b")
              .join(oof_sel.set_index("compound_id")[key], rsuffix="_v"))
        df.columns = ["y", "g", "b", "v"]
        df["fold"] = df.index.map(fold_by_id)
        m = df[["y", "g", "b", "v"]].notna().all(axis=1)
        d = df[m]
        y = d["y"].to_numpy(float)
        preds = [d[c].to_numpy(float) for c in "gbv"]
        r_pool, w_pool = grid_weights(y, preds, ep)
        # nested estimate: fit weights on other folds, eval held fold (pooled)
        nested_pred = np.full(len(d), np.nan)
        for k in sorted(d["fold"].unique()):
            tr = (d["fold"] != k).to_numpy()
            va = (d["fold"] == k).to_numpy()
            _, w = grid_weights(y[tr], [p[tr] for p in preds], ep)
            nested_pred[va] = w[0] * preds[0][va] + w[1] * preds[1][va] + w[2] * preds[2][va]
        r_nested = rae_scored(y, nested_pred, ep)
        r_v2only = rae_scored(y, preds[2], ep)
        r_gnn = rae_scored(y, preds[0], ep)
        # calibration (shrink toward scored median), nested + pooled
        y_s = scored(y, ep)
        p_s = scored(w_pool[0] * preds[0] + w_pool[1] * preds[1] + w_pool[2] * preds[2], ep)
        med = float(np.median(y_s[np.isfinite(y_s)]))

        def fit_s(yy, pp):
            best = (np.inf, 1.0)
            for s in np.arange(0.4, 1.11, 0.01):
                r = rae_scored(yy, unscored_from_scored(med + s * (pp - med), ep), ep)
                if r < best[0]:
                    best = (r, float(s))
            return best

        _, s_pool = fit_s(y, p_s)
        cal_nested = np.full(len(d), np.nan)
        fold_arr = d["fold"].to_numpy()
        for k in sorted(np.unique(fold_arr)):
            tr = fold_arr != k
            va = fold_arr == k
            _, s_tr = fit_s(y[tr], p_s[tr])
            cal_nested[va] = med + s_tr * (p_s[va] - med)
        r_cal_nested = rae_scored(y, unscored_from_scored(cal_nested, ep), ep)
        apply_cal = bool(r_cal_nested < r_pool)

        blend_lin = w_pool[0] * preds[0] + w_pool[1] * preds[1] + w_pool[2] * preds[2]
        if apply_cal:
            blend_lin = unscored_from_scored(med + s_pool * (p_s - med), ep)
        blend_series = pd.Series(blend_lin, index=d.index)
        final_oof[key] = clip_endpoint(key, final_oof["compound_id"].map(blend_series), cfg).values
        # final test blend
        tg = gnn_te.set_index("compound_id")[key]
        tb = base_te.set_index("compound_id")[key]
        tv = test_sel.set_index("compound_id")[key]
        ids = final_test["compound_id"]
        p_test_lin = w_pool[0] * ids.map(tg) + w_pool[1] * ids.map(tb) + w_pool[2] * ids.map(tv)
        if apply_cal:
            p_test_lin = pd.Series(unscored_from_scored(med + s_pool * (scored(p_test_lin.to_numpy(float), ep) - med), ep), index=ids)
        final_test[key] = clip_endpoint(key, p_test_lin, cfg).values
        report["endpoints"][key].update({
            "rae_gnn_pooled": float(r_gnn), "rae_v2only_pooled": float(r_v2only),
            "rae_blend_pooled_weights": float(r_pool), "weights_gnn_base_v2": list(w_pool),
            "rae_blend_nested": float(r_nested), "calibration": {
                "applied": apply_cal, "s_pooled": float(s_pool),
                "rae_cal_nested": float(r_cal_nested)}},
        )
        print(key, "blend pooled", round(r_pool, 4), "nested", round(r_nested, 4), "weights", w_pool, "cal", apply_cal, flush=True)

    final_test.to_csv(work / "v2_test_regression.csv", index=False)
    macro_pool = float(np.mean([v["rae_blend_pooled_weights"] for v in report["endpoints"].values()]))
    macro_nested = float(np.mean([v["rae_blend_nested"] for v in report["endpoints"].values()]))
    report["macro"] = {"blend_pooled": macro_pool, "blend_nested": macro_nested}

    # ---- hERG nested threshold audit on saved OOF scores ----
    try:
        h = pd.read_csv(work / "herg_improved_oof.csv").merge(folds, on="compound_id", how="left")
        y = h["hERG_Tier_true"].to_numpy(int)
        proba = h[["p0", "p1", "p2"]].to_numpy(float)
        reg = h["pred_inhibition"].to_numpy(float)
        hf = h["fold"].to_numpy()

        def tune_mult(yy, pp):
            best = (-2, 1.0, 1.0)
            for w1 in np.arange(0.5, 4.01, 0.25):
                for w2 in np.arange(0.5, 3.01, 0.25):
                    s = mcc(yy, np.argmax(pp * [1.0, w1, w2], axis=1))
                    if s > best[0]:
                        best = (s, float(w1), float(w2))
            return best[1], best[2]

        def tune_thr(yy, vv):
            best = (-2, 30.0, 70.0)
            for t1 in np.arange(10, 51, 2):
                for t2 in np.arange(45, 91, 2):
                    if t2 <= t1 + 9:
                        continue
                    s = mcc(yy, np.where(vv < t1, 0, np.where(vv < t2, 1, 2)))
                    if s > best[0]:
                        best = (s, float(t1), float(t2))
            return best[1], best[2]

        def soft(v, centers):
            d2 = ((v[:, None] - np.asarray(centers)[None, :]) / 25.0) ** 2
            p = np.exp(-d2)
            return p / p.sum(axis=1, keepdims=True)

        nested = {k: np.full(len(h), -1) for k in ["clf_tuned", "reg_tuned", "ens_clf_reg"]}
        for k in sorted(np.unique(hf)):
            tr, va = hf != k, hf == k
            w1, w2 = tune_mult(y[tr], proba[tr])
            t1, t2 = tune_thr(y[tr], reg[tr])
            centers = [float(reg[tr][y[tr] == c].mean()) for c in (0, 1, 2)]
            nested["clf_tuned"][va] = np.argmax(proba[va] * [1.0, w1, w2], axis=1)
            nested["reg_tuned"][va] = np.where(reg[va] < t1, 0, np.where(reg[va] < t2, 1, 2))
            pp = proba[va] * [1.0, w1, w2]
            pp = pp / pp.sum(axis=1, keepdims=True)
            nested["ens_clf_reg"][va] = np.argmax(0.5 * pp + 0.5 * soft(reg[va], centers), axis=1)
        report["herg_nested"] = {k: float(mcc(y, v)) for k, v in nested.items()}
        print("hERG nested", report["herg_nested"], flush=True)
    except Exception as e:
        report["herg_nested_error"] = str(e)

    # ---- submission candidate (in work/, not submission/) ----
    raw_test = pd.read_csv(cfg.resolve("paths", "raw_dir") / cfg.data.test_file).rename(
        columns={cfg.data.id_column: "compound_id", cfg.data.smiles_column: "smiles"})
    built = build_regression(final_test, cfg, test_frame=raw_test[["compound_id", "smiles"]])
    expected = pd.read_csv(processed / "test_ids.csv")["compound_id"].astype(str).tolist()
    problems = validate_regression(built, expected, cfg)
    report["submission_validation"] = problems
    if not problems:
        built.to_csv(work / "submission_regression_v2.csv", index=False)
    (work / "v2_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"macro": report["macro"], "herg_nested": report.get("herg_nested"),
                      "validation": problems}, indent=2))


def unscored_from_scored(s, ep):
    s = np.asarray(s, dtype=float)
    return 10 ** s if ep.scale == "log10" else s


if __name__ == "__main__":
    main()
