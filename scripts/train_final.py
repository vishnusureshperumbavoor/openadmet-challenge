#!/usr/bin/env python
"""Train final models on all usable training data for one or both tracks."""

from __future__ import annotations

import argparse

import pandas as pd

from _bootstrap import ROOT, load_config

from admet import chemprop_runner as cp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    ap.add_argument("--track", choices=["regression", "classification", "both"], default="both")
    args = ap.parse_args()
    cfg = load_config(args.config)

    processed = cfg.resolve("paths", "processed_dir")
    work = cfg.resolve("paths", "work_dir")

    if args.track in ("regression", "both"):
        table = pd.read_csv(processed / "train_regression.csv")
        targets = list(cfg.train.regression_targets)
        # Keep only rows with at least one measured target.
        table = table[table[targets].notna().any(axis=1)]
        cp.train(table_path(table, work / "final_regression_train.csv"), work / "model_regression", cfg, "regression", targets)

    if args.track in ("classification", "both"):
        table = pd.read_csv(processed / "train_herg.csv")
        task_type = cfg.train.get("herg_task_type", "multiclass")
        cp.train(table_path(table, work / "final_herg_train.csv"), work / "model_herg", cfg, task_type, ["hERG_Tier"])


def table_path(table: pd.DataFrame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    main()
