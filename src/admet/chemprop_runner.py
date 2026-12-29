"""Thin, version-tolerant wrapper around the Chemprop v2 command line.

Verified against the Chemprop 2.2.x CLI reference:
  * training accepts 1, 2 or 3 positional data files via ``--data-path``
    (1 = split internally, 2 = trainval + test, 3 = train + val + test);
    there is no ``--val-path`` flag.
  * prediction takes ``--model-path`` (not ``--checkpoint-dir``) and
    ``--preds-path``; a single model may cause Chemprop to append ``_0`` to the
    output filename, so we resolve the file defensively.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pandas as pd

from .config import Config


def _require_chemprop(dry_run: bool = False) -> str:
    exe = shutil.which("chemprop")
    if exe is None:
        if dry_run:
            return "chemprop"
        raise RuntimeError(
            "The `chemprop` command was not found. Create an isolated env and "
            "install requirements.txt, e.g.\n"
            "  python -m venv .venv && . .venv/bin/activate\n"
            "  pip install -r requirements.txt"
        )
    return exe


def _run(cmd: list[str], dry_run: bool = False) -> None:
    print("$ " + " ".join(cmd), flush=True)
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def train(
    train_csv: Path,
    out_dir: Path,
    cfg: Config,
    task_type: str,
    targets: list[str],
    val_csv: Path | None = None,
    dry_run: bool = False,
) -> None:
    exe = _require_chemprop(dry_run)
    t = cfg.train

    data_paths = [str(train_csv)]
    if val_csv is not None:
        # 3 files = explicit train / val / test. We reuse the val file as the
        # test slot; its test metrics are irrelevant to the scaffold CV score.
        data_paths += [str(val_csv), str(val_csv)]
        # Explicit 3-file mode is incompatible with the internal split; the
        # val file drives early stopping via its val metrics.
    cmd = [
        exe, "train",
        "--data-path", *data_paths,
        "--output-dir", str(out_dir),
        "--task-type", task_type,
        "--target-columns", *targets,
        "--smiles-columns", "smiles",
        "--epochs", str(t.epochs),
        "--batch-size", str(t.batch_size),
        "--ensemble-size", str(t.ensemble_size),
        "--message-hidden-dim", str(t.message_hidden_dim),
        "--depth", str(t.depth),
        "--dropout", str(t.dropout),
        "--data-seed", str(cfg.project.seed),
    ]
    extra = t.get("extra_args", []) or []
    cmd += [str(a) for a in extra]
    out_dir.mkdir(parents=True, exist_ok=True)
    _run(cmd, dry_run=dry_run)


def _resolve_preds_file(preds_csv: Path) -> Path:
    if preds_csv.exists():
        return preds_csv
    suffix = preds_csv.suffix
    candidates = [
        p for p in sorted(preds_csv.parent.glob(preds_csv.stem + "*" + suffix))
        if not p.stem.endswith("_input") and "_individual" not in p.stem
    ]
    if candidates:
        return candidates[0]
    raise FileNotFoundError(
        f"Chemprop did not write {preds_csv} (or a *_0 variant) in {preds_csv.parent}."
    )


def predict(
    test_frame: pd.DataFrame,
    checkpoint_dir: Path,
    preds_csv: Path,
    cfg: Config,
    dry_run: bool = False,
) -> pd.DataFrame:
    """Predict a frame with at least ``compound_id`` and ``smiles`` columns.

    Chemprop may not echo arbitrary id columns, so the id is re-attached by row
    order when absent. Callers must pass rows in the order they want back.
    """
    exe = _require_chemprop(dry_run)
    preds_csv.parent.mkdir(parents=True, exist_ok=True)
    test_csv = preds_csv.with_name(preds_csv.stem + "_input.csv")
    test_frame.to_csv(test_csv, index=False)
    cmd = [
        exe, "predict",
        "--test-path", str(test_csv),
        "--model-path", str(checkpoint_dir),
        "--smiles-columns", "smiles",
        "--preds-path", str(preds_csv),
    ]
    extra = cfg.get("predict", {}).get("extra_args", []) or []
    cmd += [str(a) for a in extra]
    _run(cmd, dry_run=dry_run)
    if dry_run:
        return pd.DataFrame()

    preds = pd.read_csv(_resolve_preds_file(preds_csv))
    if "compound_id" not in preds.columns:
        if len(preds) != len(test_frame):
            raise ValueError(
                f"Prediction rows ({len(preds)}) != input rows ({len(test_frame)}); "
                "cannot re-attach compound_id by order."
            )
        preds.insert(0, "compound_id", test_frame["compound_id"].values)
    return preds
