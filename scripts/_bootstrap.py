"""Shared helpers for the runnable scripts (sys.path + prediction parsing)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from admet.config import load_config  # noqa: E402

__all__ = ["ROOT", "SRC", "load_config", "normalize_preds", "parse_predictions"]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def normalize_preds(preds: pd.DataFrame, targets: list[str]) -> pd.DataFrame:
    """Map Chemprop's output columns onto the requested target names.

    Handles three layouts seen across Chemprop v2 releases:
      * target names directly (``HLM_CLint``),
      * positional ``pred_0`` / ``pred_1`` columns,
      * per-model ``<target>_model_0`` columns.
    """
    if all(t in preds.columns for t in targets):
        return preds

    out = preds.copy()
    pred_cols = [c for c in preds.columns if c.startswith("pred_")]
    if len(pred_cols) == len(targets):
        for target, col in zip(targets, pred_cols):
            out[target] = out[col]
        return out

    offset = 0
    for target in targets:
        cols = [c for c in preds.columns if c.startswith(f"{target}_model_")]
        if not cols:
            break
        out[target] = out[cols].mean(axis=1)
        offset += 1
    if offset == len(targets):
        return out

    raise KeyError(
        f"Could not map predictions onto {targets}. Columns present: {list(preds.columns)}"
    )


def _prob_matrix(values: pd.Series) -> np.ndarray:
    """Turn per-class probabilities into a 2-D array.

    Chemprop's multiclass head can emit either separate columns or one
    ``<target>_prob`` column holding ``"p0,p1,p2"`` strings.
    """
    first = values.iloc[0] if len(values) else None
    if isinstance(first, str) and ("," in first or first.strip().startswith("[")):
        rows = []
        for s in values:
            s = str(s).strip().strip("[]")
            rows.append([float(x) for x in s.split(",")])
        return np.asarray(rows, dtype=float)
    return values.to_numpy(dtype=float).reshape(-1, 1)


def parse_predictions(preds: pd.DataFrame, target: str, task_type: str) -> pd.Series:
    """Return a single prediction column from a Chemprop predictions frame.

    Regression: the target column itself (or a positional ``pred_i``).
    Multiclass: argmax over separate probability columns, a packed
    ``<target>_prob`` column, or the already-decoded class column.
    """
    if task_type == "regression":
        return normalize_preds(preds, [target])[target].astype(float)

    prob_col = f"{target}_prob"
    if prob_col in preds.columns:
        probs = _prob_matrix(preds[prob_col])
        return pd.Series(np.argmax(probs, axis=1), index=preds.index)

    class_cols = [
        c for c in preds.columns
        if c != target and (c.startswith(target + "_") or c.startswith(target + "-"))
    ]
    if class_cols:
        probs = preds[class_cols].to_numpy(dtype=float)
        return pd.Series(np.argmax(probs, axis=1), index=preds.index)

    pred_cols = [c for c in preds.columns if c.startswith("pred_")]
    if len(pred_cols) >= 2:
        probs = preds[pred_cols].to_numpy(dtype=float)
        return pd.Series(np.argmax(probs, axis=1), index=preds.index)

    if target in preds.columns:
        vals = preds[target]
        if np.issubdtype(vals.dtype, np.floating) and not np.allclose(vals, np.rint(vals)):
            return pd.Series((vals >= 0.5).astype(int), index=preds.index)
        return vals.astype(int)

    raise KeyError(f"No usable prediction columns for {target}: {list(preds.columns)}")
