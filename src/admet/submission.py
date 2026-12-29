"""Submission assembly and validation for both tracks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .schema import REGRESSION_ENDPOINTS


def clip_endpoint(name: str, values: pd.Series, cfg: Config) -> pd.Series:
    rails = (cfg.submission.get("clip", {}) or {}).get(name)
    if rails:
        lo, hi = rails
        values = values.clip(lower=lo, upper=hi)
    return values


def _add_identifiers(out: pd.DataFrame, test_frame: pd.DataFrame | None) -> pd.DataFrame:
    """Attach the portal-required SMILES + Molecule_Name identifier columns."""
    if test_frame is None:
        return out
    meta = test_frame[["compound_id", "smiles"]].copy()
    meta["compound_id"] = meta["compound_id"].astype(str)
    out = out.copy()
    out["compound_id"] = out["compound_id"].astype(str)
    merged = meta.merge(out, on="compound_id", how="left", validate="one_to_one")
    merged = merged.rename(columns={"compound_id": "Molecule_Name", "smiles": "SMILES"})
    return merged[["Molecule_Name", "SMILES", *[c for c in out.columns if c != "compound_id"]]]


def build_regression(
    preds: pd.DataFrame, cfg: Config, test_frame: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Assemble the regression-track submission in linear units."""
    id_col = "compound_id"
    out = pd.DataFrame({id_col: preds[id_col].values})
    for ep in REGRESSION_ENDPOINTS:
        col = cfg.submission.regression_columns.get(ep.key, ep.key)
        if ep.key not in preds.columns:
            raise KeyError(f"Missing prediction column {ep.key}; have {list(preds.columns)}")
        out[col] = clip_endpoint(ep.key, preds[ep.key].astype(float), cfg)
    return _add_identifiers(out, test_frame)


def build_classification(
    preds: pd.DataFrame, cfg: Config, test_frame: pd.DataFrame | None = None
) -> pd.DataFrame:
    col = cfg.submission.classification_column
    if "hERG_Tier" in preds.columns:
        tiers = preds["hERG_Tier"]
    else:
        raise KeyError(f"Missing hERG_Tier column; have {list(preds.columns)}")
    out = pd.DataFrame({
        "compound_id": preds["compound_id"].values,
        col: np.rint(tiers).astype(int).clip(0, 2),
    })
    return _add_identifiers(out, test_frame)


def validate_regression(df: pd.DataFrame, expected_ids: list[str], cfg: Config) -> list[str]:
    problems: list[str] = []
    id_col = "compound_id" if "compound_id" in df.columns else "Molecule_Name"
    if id_col not in df.columns:
        return [f"Missing id column {id_col}"]
    if "Molecule_Name" in df.columns and "SMILES" not in df.columns:
        problems.append("Missing required identifier column SMILES")
    if len(df) != len(expected_ids):
        problems.append(f"Row count {len(df)} != expected {len(expected_ids)}")
    if set(df[id_col].astype(str)) != set(expected_ids):
        missing = len(set(expected_ids) - set(df[id_col].astype(str)))
        extra = len(set(df[id_col].astype(str)) - set(expected_ids))
        problems.append(f"ID mismatch: {missing} missing, {extra} unexpected")
    if df[id_col].duplicated().any():
        problems.append("Duplicate compound IDs")

    for ep in REGRESSION_ENDPOINTS:
        col = cfg.submission.regression_columns.get(ep.key, ep.key)
        if col not in df.columns:
            problems.append(f"Missing column {col}")
            continue
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.isna().any():
            problems.append(f"{col}: {int(vals.isna().sum())} non-numeric/NaN values")
        if not np.isfinite(vals.dropna()).all():
            problems.append(f"{col}: non-finite values")
        if ep.scale == "log10" and (vals.dropna() <= 0).any():
            problems.append(f"{col}: must be > 0 (log10-scored endpoint)")
        if ep.key == "PPB_fu" and (vals.dropna() > 1).any():
            problems.append(f"{col}: fu must be <= 1")
        if ep.key == "RPTEC_Cytotoxicity" and (vals.dropna() > 100).any():
            problems.append(f"{col}: percent cell death must be <= 100")
    return problems


def validate_classification(df: pd.DataFrame, expected_ids: list[str], cfg: Config) -> list[str]:
    problems: list[str] = []
    col = cfg.submission.classification_column
    id_col = "compound_id" if "compound_id" in df.columns else "Molecule_Name"
    if id_col not in df.columns:
        return [f"Missing {id_col} column"]
    if "Molecule_Name" in df.columns and "SMILES" not in df.columns:
        problems.append("Missing required identifier column SMILES")
    if len(df) != len(expected_ids):
        problems.append(f"Row count {len(df)} != expected {len(expected_ids)}")
    if set(df[id_col].astype(str)) != set(expected_ids):
        problems.append("ID set does not match the test template")
    if df[id_col].duplicated().any():
        problems.append("Duplicate compound IDs")
    if col not in df.columns:
        problems.append(f"Missing column {col}")
    else:
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.isna().any():
            problems.append(f"{col}: {int(vals.isna().sum())} non-numeric values")
        elif not vals.isin([0, 1, 2]).all():
            problems.append(f"{col}: values must be integers in {{0,1,2}}")
    return problems


def write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
