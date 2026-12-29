#!/usr/bin/env python
"""Generate a tiny synthetic dataset so the pipeline can be smoke-tested.

This is NOT challenge data. It exists to exercise every stage (prepare ->
train -> predict -> submit) with the real Chemprop stack. Writes to
``data/raw/train.csv`` and ``data/raw/test.csv``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

# Valid, varied SMILES spanning several scaffolds.
SMILES = [
    "CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "CCN(CC)CCNC(=O)c1ccccc1",
    "Clc1ccc(cc1)C(c1ccccc1)N1CCN(CC1)CCO", "O=C(O)c1ccccc1O",
    "CC(=O)Nc1ccc(O)cc1", "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "COc1ccc2[nH]cc(CCNC(C)C)c2c1", "CC(C)NCC(O)COc1ccccc1",
    "NCCc1ccc(O)c(O)c1", "OC(=O)CCc1ccccc1",
    "c1ccc2ccccc2c1", "CCO", "CCN", "c1ccncc1", "O=C(N)c1ccccc1",
    "CN(C)CCN1C(=O)c2ccccc2C1=O", "CC(=O)Nc1ccc(S(N)(=O)=O)cc1",
    "COc1ccc(CCN)cc1", "O=C(O)c1ccncc1", "CCc1ccccc1O",
    "CCCCO", "CC(C)O", "Nc1ccccc1", "O=C1NC(=O)C(=O)N1",
    "c1ccc(cc1)-c1ccccc1", "C1CCCCC1", "CC(=O)CC(=O)C",
    "O=C(O)CN(CC(=O)O)CC(=O)O", "CCN(CC)CCOC(=O)c1ccccc1N",
]


def main() -> None:
    rng = np.random.default_rng(7)
    raw = ROOT / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    rows = []
    for i in range(120):
        rows.append({
            "compound_id": f"SYN{i:04d}",
            "SMILES": SMILES[i % len(SMILES)],
            "HLM_CLint": rng.lognormal(0, 1) if rng.random() > 0.08 else "ND",
            "MDCK-MDR1_Papp": rng.lognormal(1, 1) if rng.random() > 0.08 else ">100",
            "PPB_fu": float(np.clip(rng.beta(1, 3), 0.001, 0.99)),
            "RPTEC_Cytotoxicity": float(np.clip(rng.normal(30, 20), 0, 100)),
            "hERG_Inhibition": float(rng.uniform(0, 100)),
        })
    train = pd.DataFrame(rows)

    test = pd.DataFrame({
        "compound_id": [f"SYNT{i:04d}" for i in range(20)],
        "SMILES": [SMILES[i % len(SMILES)] for i in range(20)],
    })
    test.loc[5, "SMILES"] = "not-a-smiles"

    train.to_csv(raw / "train.csv", index=False)
    test.to_csv(raw / "test.csv", index=False)
    print(f"Wrote synthetic {raw/'train.csv'} ({len(train)}) and {raw/'test.csv'} ({len(test)})")


if __name__ == "__main__":
    main()
