#!/usr/bin/env python
"""One-command end-to-end smoke test, intended for a fresh GPU instance.

Runs: synthetic data -> prepare -> 1-fold CV -> final train -> predict -> submit.
Overrides the config to 2 epochs and a single model so it finishes in minutes.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def make_smoke_config() -> Path:
    base = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text())
    base["train"]["epochs"] = 4  # must exceed Chemprop's 2 warmup epochs
    base["train"]["batch_size"] = 16
    base["train"]["ensemble_size"] = 1
    base["train"]["message_hidden_dim"] = 64
    base["train"]["depth"] = 2
    base["split"]["n_folds"] = 2
    dest = ROOT / "work" / "smoke.yaml"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(yaml.safe_dump(base))
    return dest


def run(*args: str) -> None:
    cmd = [PY, *args]
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    cfg = make_smoke_config()
    run("scripts/make_synthetic.py")
    run("scripts/prepare_data.py", "--config", str(cfg))
    run("scripts/run_cv.py", "--track", "both", "--folds", "1", "--config", str(cfg))
    run("scripts/train_final.py", "--track", "both", "--config", str(cfg))
    run("scripts/predict.py", "--track", "both", "--config", str(cfg))
    run("scripts/make_submission.py", "--config", str(cfg))
    print("\nSMOKE TEST PASSED: prepare -> CV -> train -> predict -> submit")


if __name__ == "__main__":
    main()
