#!/usr/bin/env python
"""Validate an existing submission file against the test template."""

from __future__ import annotations

import argparse

import pandas as pd

from _bootstrap import ROOT, load_config

from admet.submission import validate_classification, validate_regression


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("file", help="Submission CSV to check")
    ap.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    ap.add_argument("--track", choices=["regression", "classification"], required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    ids_path = cfg.resolve("paths", "processed_dir") / "test_ids.csv"
    if not ids_path.exists():
        raise SystemExit("Run scripts/prepare_data.py first (needs test_ids.csv).")
    expected = pd.read_csv(ids_path)["compound_id"].astype(str).tolist()

    df = pd.read_csv(args.file)
    if "compound_id" in df.columns:
        df["compound_id"] = df["compound_id"].astype(str)

    validator = validate_regression if args.track == "regression" else validate_classification
    problems = validator(df, expected, cfg)
    if problems:
        print(f"FAIL: {len(problems)} problem(s)")
        for p in problems:
            print(f"  - {p}")
        raise SystemExit(1)
    print(f"OK: {args.file} ({len(df)} rows) passes {args.track} validation")


if __name__ == "__main__":
    main()
