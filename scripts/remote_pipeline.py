#!/usr/bin/env python
"""Full remote training pipeline (run on a JarvisLabs GPU instance).

Stages, each flushed to the run log with timings:
  1. smoke: 1-fold Chemprop CV (regression) to verify the installed CLI flags
  2. CV: 5-fold scaffold CV, both tracks (ensemble_size=1, 80 epochs)
  3. final: train on all data (ensemble_size=5, 120 epochs from base config)
  4. predict test set
  5. hERG threshold/inhibition-regression improvement (CPU, multi-seed LightGBM)
  6. blend GNN + descriptor baseline per endpoint (OOF-weighted)
  7. assemble + validate submission files from the blend

Outputs land in work/ and submission/ on the instance; download them before
starting another `jl run` of this folder (a re-sync deletes remote outputs).
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def stage(name, *args):
    print(f"\n=== STAGE {name} : {' '.join(args)} ===", flush=True)
    t0 = time.time()
    subprocess.run([PY, *args], cwd=ROOT, check=True)
    print(f"=== STAGE {name} DONE in {(time.time() - t0) / 60:.1f} min ===", flush=True)


def make_config(name, epochs, ensemble):
    base = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text())
    base["train"]["epochs"] = epochs
    base["train"]["ensemble_size"] = ensemble
    dest = ROOT / "work" / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(yaml.safe_dump(base))
    return str(dest)


def main():
    cv_cfg = make_config("cv.yaml", epochs=80, ensemble=1)
    final_cfg = make_config("final.yaml", epochs=120, ensemble=5)

    stage("smoke_cv", "scripts/run_cv.py", "--track", "regression", "--folds", "1", "--config", cv_cfg)
    stage("cv_both", "scripts/run_cv.py", "--track", "both", "--folds", "5", "--config", cv_cfg)
    stage("train_final", "scripts/train_final.py", "--track", "both", "--config", final_cfg)
    stage("predict", "scripts/predict.py", "--track", "both", "--config", final_cfg)
    stage("herg_improved", "scripts/herg_improved.py")
    stage("blend", "scripts/blend.py")
    stage("make_submission", "scripts/make_submission.py", "--suffix", "_blend")
    print("\nPIPELINE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
