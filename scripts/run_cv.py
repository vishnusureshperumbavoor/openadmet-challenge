#!/usr/bin/env python
"""Scaffold-cluster cross-validation for either track.

For each held-out cluster-fold: train on the rest, predict the fold, score, and
write per-fold + aggregate metrics to work/cv_<track>.json.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from _bootstrap import ROOT, load_config, normalize_preds, parse_predictions

from admet import chemprop_runner as cp
from admet.data import inverse_transform
from admet.metrics import mcc, macro_rae, endpoint_rae
from admet.schema import REGRESSION_ENDPOINTS
from admet.submission import clip_endpoint


def _fold_frames(cfg, track: str, folds: pd.DataFrame):
    processed = cfg.resolve("paths", "processed_dir")
    work = cfg.resolve("paths", "work_dir")
    work.mkdir(parents=True, exist_ok=True)

    if track == "regression":
        table = pd.read_csv(processed / "train_regression.csv")
        targets = list(cfg.train.regression_targets)
    else:
        table = pd.read_csv(processed / "train_herg.csv")
        targets = ["hERG_Tier"]

    table = table.merge(folds, on="compound_id", how="left")
    return table, targets, work


def run_regression(cfg, folds, n_folds: int, dry_run: bool) -> dict:
    table, targets, work = _fold_frames(cfg, "regression", folds)
    raw = pd.read_csv(cfg.resolve("paths", "processed_dir") / "train_raw.csv")
    all_metrics: list[dict] = []
    oof_frames: list[pd.DataFrame] = []

    for k in range(n_folds):
        fold_dir = work / f"cv_regression_fold{k}"
        tr = table[(table["fold"] != k) & table["smiles"].notna()]
        va = table[(table["fold"] == k) & table["smiles"].notna()]
        if len(va) == 0:
            print(f"fold {k}: no parseable validation SMILES, skipping")
            continue
        tr_csv = work / f"cv_regression_train_fold{k}.csv"
        va_csv = work / f"cv_regression_val_fold{k}.csv"
        tr.to_csv(tr_csv, index=False)
        va.to_csv(va_csv, index=False)

        cp.train(tr_csv, fold_dir, cfg, "regression", targets, val_csv=va_csv, dry_run=dry_run)
        preds = cp.predict(va[["compound_id", "smiles"]], fold_dir, work / f"cv_regression_pred_fold{k}.csv", cfg, dry_run=dry_run)
        if dry_run:
            continue

        preds = normalize_preds(preds, targets)
        preds = preds.merge(raw, on="compound_id", how="left", suffixes=("", "_true"))
        row = {"fold": k, "n": int(len(va))}
        y_true, y_pred = {}, {}
        oof = pd.DataFrame({"compound_id": preds["compound_id"].to_numpy()})
        for ep in REGRESSION_ENDPOINTS:
            how = cfg.train.target_transform.get(ep.key, "identity")
            linear = clip_endpoint(
                ep.key,
                pd.Series(inverse_transform(parse_predictions(preds, ep.key, "regression"), how)),
                cfg,
            )
            y_true[ep.key] = preds[ep.key + "_true"].to_numpy() if ep.key + "_true" in preds else preds[ep.key].to_numpy()
            y_pred[ep.key] = linear.to_numpy()
            oof[ep.key] = linear.to_numpy()
            row[f"RAE_{ep.key}"] = endpoint_rae(y_true[ep.key], y_pred[ep.key], ep)
        row["MA_RAE"] = macro_rae(y_true, y_pred)
        all_metrics.append(row)
        oof_frames.append(oof)
        print(json.dumps(row, indent=2))

    if oof_frames:
        pd.concat(oof_frames, ignore_index=True).to_csv(work / "oof_regression.csv", index=False)

    agg = {}
    if all_metrics:
        df = pd.DataFrame(all_metrics)
        agg = {c: float(df[c].mean()) for c in df.columns if c.startswith("RAE") or c == "MA_RAE"}
        agg["fold_std_MA_RAE"] = float(df["MA_RAE"].std())
    return {"folds": all_metrics, "mean": agg}


def run_classification(cfg, folds, n_folds: int, dry_run: bool) -> dict:
    table, targets, work = _fold_frames(cfg, "classification", folds)
    task_type = cfg.train.get("herg_task_type", "multiclass")
    all_metrics: list[dict] = []
    oof_frames: list[pd.DataFrame] = []
    for k in range(n_folds):
        fold_dir = work / f"cv_herg_fold{k}"
        tr = table[(table["fold"] != k) & table["smiles"].notna()]
        va = table[(table["fold"] == k) & table["smiles"].notna()]
        if len(va) == 0:
            print(f"fold {k}: no parseable validation SMILES, skipping")
            continue
        tr_csv = work / f"cv_herg_train_fold{k}.csv"
        va_csv = work / f"cv_herg_val_fold{k}.csv"
        tr.to_csv(tr_csv, index=False)
        va.to_csv(va_csv, index=False)
        cp.train(tr_csv, fold_dir, cfg, task_type, targets, val_csv=va_csv, dry_run=dry_run)
        preds = cp.predict(va[["compound_id", "smiles"]], fold_dir, work / f"cv_herg_pred_fold{k}.csv", cfg, dry_run=dry_run)
        if dry_run:
            continue
        tier_pred = parse_predictions(preds, "hERG_Tier", "classification")
        truth = va.set_index("compound_id").loc[preds["compound_id"], "hERG_Tier"].to_numpy()
        acc = float((tier_pred.to_numpy().astype(int) == truth.astype(int)).mean())
        row = {"fold": k, "n": int(len(va)), "MCC": mcc(truth, tier_pred), "accuracy": acc}
        all_metrics.append(row)
        oof_frames.append(pd.DataFrame({
            "compound_id": preds["compound_id"].to_numpy(),
            "hERG_Tier": tier_pred.astype(int).to_numpy(),
        }))
        print(json.dumps(row, indent=2))

    if oof_frames:
        pd.concat(oof_frames, ignore_index=True).to_csv(work / "oof_herg.csv", index=False)

    agg = {}
    if all_metrics:
        df = pd.DataFrame(all_metrics)
        agg = {"MCC": float(df["MCC"].mean()), "accuracy": float(df["accuracy"].mean()), "MCC_std": float(df["MCC"].std())}
    return {"folds": all_metrics, "mean": agg}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    ap.add_argument("--track", choices=["regression", "classification", "both"], default="both")
    ap.add_argument("--folds", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true", help="Print commands only")
    args = ap.parse_args()
    cfg = load_config(args.config)

    folds_path = cfg.resolve("paths", "processed_dir") / "folds.csv"
    if not folds_path.exists():
        raise SystemExit("Run scripts/prepare_data.py first.")
    folds = pd.read_csv(folds_path)
    n_folds = args.folds or int(cfg.split.n_folds)

    result = {}
    if args.track in ("regression", "both"):
        result["regression"] = run_regression(cfg, folds, n_folds, args.dry_run)
    if args.track in ("classification", "both"):
        result["classification"] = run_classification(cfg, folds, n_folds, args.dry_run)

    if not args.dry_run:
        dest = cfg.resolve("paths", "work_dir") / f"cv_{args.track}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(result, indent=2))
        print(f"\nWrote {dest}")


if __name__ == "__main__":
    main()
