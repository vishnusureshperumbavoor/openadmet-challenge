#!/usr/bin/env python
"""Assemble and validate the two submission files.

Reads work/test_predictions_{regression,herg}.csv (written by scripts/predict.py),
writes the configured submission CSVs, and refuses to emit a file that fails
validation.
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from _bootstrap import ROOT, load_config

from admet.submission import (
    build_classification,
    build_regression,
    validate_classification,
    validate_regression,
    write,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    ap.add_argument("--allow-invalid", action="store_true", help="Write even if validation fails")
    ap.add_argument("--suffix", default="", help="e.g. '_blend' to use work/test_predictions_*_blend.csv")
    args = ap.parse_args()
    cfg = load_config(args.config)

    processed = cfg.resolve("paths", "processed_dir")
    work = cfg.resolve("paths", "work_dir")
    out_dir = cfg.resolve("paths", "submission_dir")
    expected = pd.read_csv(processed / "test_ids.csv")["compound_id"].astype(str).tolist()
    # Prefer the released test file's exact SMILES/IDs; fall back to processed.
    raw_test = cfg.resolve("paths", "raw_dir") / cfg.data.test_file
    if raw_test.exists():
        test_frame = pd.read_csv(raw_test).rename(
            columns={cfg.data.id_column: "compound_id", cfg.data.smiles_column: "smiles"}
        )[["compound_id", "smiles"]]
    else:
        test_frame = pd.read_csv(processed / "test.csv")

    ok = True

    reg_path = work / f"test_predictions_regression{args.suffix}.csv"
    if reg_path.exists():
        preds = pd.read_csv(reg_path)
        preds["compound_id"] = preds["compound_id"].astype(str)
        reg = build_regression(preds, cfg, test_frame=test_frame)
        problems = validate_regression(reg, expected, cfg)
        if problems:
            ok = False
            print("Regression submission problems:")
            for p in problems:
                print(f"  - {p}")
        else:
            write(reg, out_dir / cfg.submission.regression_file)
            print(f"Wrote {out_dir / cfg.submission.regression_file}")
    else:
        print(f"Skip regression: {reg_path} not found")

    herg_path = work / f"test_predictions_herg{args.suffix}.csv"
    if herg_path.exists():
        preds = pd.read_csv(herg_path)
        preds["compound_id"] = preds["compound_id"].astype(str)
        herg = build_classification(preds, cfg, test_frame=test_frame)
        problems = validate_classification(herg, expected, cfg)
        if problems:
            ok = False
            print("hERG submission problems:")
            for p in problems:
                print(f"  - {p}")
        else:
            write(herg, out_dir / cfg.submission.classification_file)
            print(f"Wrote {out_dir / cfg.submission.classification_file}")
    else:
        print(f"Skip hERG: {herg_path} not found")

    if not ok and not args.allow_invalid:
        print("\nRefusing to finalise: fix the problems above (or pass --allow-invalid).")
        sys.exit(1)


if __name__ == "__main__":
    main()
