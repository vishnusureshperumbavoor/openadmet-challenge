#!/usr/bin/env python
"""Load the released CSVs, clean them, and write model-ready artefacts.

Outputs (under paths.processed_dir):
  train_raw.csv        canonical SMILES + raw endpoint values
  train_regression.csv canonical SMILES + transformed regression targets
  train_herg.csv       canonical SMILES + integer tier
  test.csv             canonical SMILES for every test compound
  folds.csv            scaffold-cluster fold assignment
  test_ids.csv         ids in submission order
  report.json          counts, invalid SMILES, coverage
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from _bootstrap import ROOT, load_config

from admet.data import prepare, transform
from admet.schema import REGRESSION_ENDPOINTS
from admet.splits import scaffold_folds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    args = ap.parse_args()
    cfg = load_config(args.config)

    data = prepare(cfg)
    out = cfg.resolve("paths", "processed_dir")
    out.mkdir(parents=True, exist_ok=True)

    train = data.train
    test = data.test

    # Raw table, model-facing ids.
    keep = ["compound_id", "smiles", *[ep.key for ep in REGRESSION_ENDPOINTS], "hERG_Tier"]
    train[keep].to_csv(out / "train_raw.csv", index=False)

    # Regression table with targets on the scored scale.
    reg = train.loc[train["smiles"].notna(), ["compound_id", "smiles"]].copy()
    for ep in REGRESSION_ENDPOINTS:
        how = cfg.train.target_transform.get(ep.key, "identity")
        reg[ep.key] = transform(train.loc[train["smiles"].notna(), ep.key], how)
    reg.to_csv(out / "train_regression.csv", index=False)

    # hERG classification table (tier must be an integer class).
    herg_mask = train["smiles"].notna() & train["hERG_Tier"].notna()
    herg = train.loc[herg_mask, ["compound_id", "smiles", "hERG_Tier"]].copy()
    herg["hERG_Tier"] = herg["hERG_Tier"].astype(int)
    herg.to_csv(out / "train_herg.csv", index=False)

    # Test table: keep every row, even ones with unparseable SMILES.
    test[["compound_id", "smiles"]].to_csv(out / "test.csv", index=False)
    test[["compound_id"]].to_csv(out / "test_ids.csv", index=False)

    # Scaffold folds over the training set.
    fold_of = scaffold_folds(train["smiles"].fillna("").tolist(), cfg)
    pd.DataFrame({"compound_id": train["compound_id"], "fold": fold_of}).to_csv(
        out / "folds.csv", index=False
    )

    report = {
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "invalid_train_smiles": data.invalid_train_smiles,
        "invalid_test_smiles": data.invalid_test_smiles,
        "coverage": {
            ep.key: int(train[ep.key].notna().sum()) for ep in REGRESSION_ENDPOINTS
        },
        "herg_tier_counts": {
            str(k): int(v) for k, v in train["hERG_Tier"].value_counts().sort_index().items()
        },
        "fold_sizes": {str(k): int(v) for k, v in pd.Series(fold_of).value_counts().sort_index().items()},
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))

    print(json.dumps(report, indent=2))
    if data.invalid_test_smiles:
        print(
            f"\nWARNING: {len(data.invalid_test_smiles)} test SMILES failed to parse; "
            "predictions for them must be filled with training-set fallbacks."
        )


if __name__ == "__main__":
    main()
