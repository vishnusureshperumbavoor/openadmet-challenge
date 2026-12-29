"""Loading, schema detection, cleaning and transform helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from .config import Config
from .schema import REGRESSION_ENDPOINTS, derive_tier

RDLogger.DisableLog("rdApp.*")

ID_CANDIDATES = (
    "compound_id", "Compound ID", "compound", "molecule_id", "Molecule ID",
    "id", "ID", "name", "Name", "Molecule Name", "smiles_name", "CID",
)
SMILES_CANDIDATES = (
    "smiles", "SMILES", "canonical_smiles", "Canonical SMILES", "isomeric_smiles",
    "structure", "mol", "SMILES_str",
)


def detect_column(df: pd.DataFrame, candidates: tuple[str, ...], role: str) -> str:
    for name in candidates:
        if name in df.columns:
            return name
    lowered = {str(c).strip().lower(): c for c in df.columns}
    for name in candidates:
        if name.lower() in lowered:
            return lowered[name.lower()]
    raise KeyError(
        f"Could not auto-detect {role} column. Columns present: {list(df.columns)}. "
        f"Set data.{role}_column in the config."
    )


def canonicalize(smiles: str) -> str | None:
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def to_numeric(series: pd.Series, censored_tokens: list[str]) -> pd.Series:
    """Coerce an assay column to float, treating censored/ND/NC entries as NaN."""
    tokens = {str(t).strip().lower() for t in censored_tokens}
    text = series.astype("string").str.strip()
    censored = text.str.lower().isin(tokens)
    # Values like ">100", "<0.1" carry a bound rather than a measurement.
    censored |= text.str.match(r"^[<>]").fillna(False)
    numeric = pd.to_numeric(text, errors="coerce")
    numeric[censored] = np.nan
    return numeric.astype(float)


@dataclass
class PreparedData:
    train: pd.DataFrame
    test: pd.DataFrame
    id_column: str
    smiles_column: str
    endpoint_columns: dict[str, str]
    invalid_train_smiles: list[str] = field(default_factory=list)
    invalid_test_smiles: list[str] = field(default_factory=list)


def load_raw(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = cfg.resolve("paths", "raw_dir")
    train_path = raw / cfg.data.train_file
    test_path = raw / cfg.data.test_file
    if not train_path.exists():
        raise FileNotFoundError(
            f"Missing training file {train_path}. Drop the released CSVs into "
            f"{raw} and update paths/data filenames in the config."
        )
    if not test_path.exists():
        raise FileNotFoundError(f"Missing test file {test_path}.")
    return pd.read_csv(train_path), pd.read_csv(test_path)


def prepare(cfg: Config) -> PreparedData:
    train, test = load_raw(cfg)
    censored = list(cfg.data.get("censored_tokens", []))

    id_col = cfg.data.get("id_column") or detect_column(train, ID_CANDIDATES, "id")
    smiles_col = cfg.data.get("smiles_column") or detect_column(train, SMILES_CANDIDATES, "smiles")

    # Normalise identifiers so joins/order survive regardless of header case.
    for df in (train, test):
        df.rename(columns={id_col: "compound_id", smiles_col: "smiles"}, inplace=True)

    train["smiles"] = train["smiles"].map(canonicalize)
    test["smiles"] = test["smiles"].map(canonicalize)
    invalid_train = train.loc[train["smiles"].isna(), "compound_id"].astype(str).tolist()
    invalid_test = test.loc[test["smiles"].isna(), "compound_id"].astype(str).tolist()

    configured = cfg.data.get("columns", {})
    endpoint_columns: dict[str, str] = {}
    for ep in REGRESSION_ENDPOINTS:
        source = configured.get(ep.key)
        if source is None or source not in train.columns:
            # Fall back to the canonical key if present.
            if ep.key in train.columns:
                source = ep.key
            else:
                raise KeyError(
                    f"Endpoint column for {ep.key} not found. Present: {list(train.columns)}"
                )
        endpoint_columns[ep.key] = source
        train[ep.key] = to_numeric(train[source], censored)

    # hERG: prefer an explicit tier, otherwise derive from percent inhibition.
    herg_tier_src = configured.get("hERG_Tier")
    herg_inh_src = configured.get("hERG_Inhibition")
    if herg_tier_src in train.columns:
        train["hERG_Tier"] = to_numeric(train[herg_tier_src], censored)
    elif herg_inh_src in train.columns:
        inh = to_numeric(train[herg_inh_src], censored)
        train["hERG_Tier"] = inh.map(lambda v: np.nan if pd.isna(v) else derive_tier(v))
    elif "hERG_Tier" in train.columns:
        train["hERG_Tier"] = to_numeric(train["hERG_Tier"], censored)
    else:
        train["hERG_Tier"] = np.nan

    return PreparedData(
        train=train,
        test=test,
        id_column="compound_id",
        smiles_column="smiles",
        endpoint_columns=endpoint_columns,
        invalid_train_smiles=invalid_train,
        invalid_test_smiles=invalid_test,
    )


def transform(values: pd.Series, how: str) -> pd.Series:
    if how == "log10":
        out = np.log10(values.where(values > 0))
        return pd.Series(out, index=values.index, dtype=float)
    return values.astype(float)


def inverse_transform(values, how: str):
    arr = np.asarray(values, dtype=float)
    if how == "log10":
        return np.power(10.0, arr)
    return arr
