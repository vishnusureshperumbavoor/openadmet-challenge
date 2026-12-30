#!/usr/bin/env python
"""V3 GPU experiment: Chemprop CV with configs/v3.yaml (bigger/longer).

Runs 5-fold scaffold CV for regression only, prints/compares CV to the v1
Chemprop CV (work/cv_both.json mean MA-RAE 0.753) and writes
work/v3_cv_summary.json. Does NOT train final or touch submissions --
decide from CV first, then optionally run train_final/predict manually.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def main() -> None:
    r = subprocess.run(
        [PY, str(ROOT / "scripts/run_cv.py"), "--track", "regression",
         "--folds", "5", "--config", str(ROOT / "configs/v3.yaml")],
        cwd=ROOT, check=False,
    )
    summary: dict = {"run_cv_exit": r.returncode}
    cv_path = ROOT / "work/cv_regression.json"
    if cv_path.exists():
        cv = json.loads(cv_path.read_text())
        summary["v3_cv_mean"] = cv.get("regression", {}).get("mean", {})
        v1 = ROOT / "work/cv_both.json"
        if v1.exists():
            old = json.loads(v1.read_text())
            summary["v1_chemprop_cv_mean"] = old.get("regression", {}).get("mean", {}).get("MA_RAE")
        new = summary["v3_cv_mean"].get("MA_RAE")
        oldv = summary.get("v1_chemprop_cv_mean")
        if new is not None and oldv is not None:
            summary["delta_vs_v1"] = float(new) - float(oldv)
    (ROOT / "work/v3_cv_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    print("V3_CV_DONE", flush=True)


if __name__ == "__main__":
    main()
