#!/usr/bin/env python
"""External exact-assay transfer + Chemprop scaffold CV (GPU).

Downloads public TDC ADME datasets (Clearance_Microsome_AZ -> HLM,
Caco2_Wang -> MDCK permeability, PPBR_AZ -> PPB), decontaminates them against
all Phare train+test compounds by connectivity InChIKey, then trains Chemprop
per fold on Phare-train-folds + all external rows (other endpoints NaN) and
evaluates on the held-out Phare fold. Compares to v1 Chemprop CV (0.753).

Outputs work/transfer_oof_regression.csv, work/transfer_cv_report.json.
Does not touch submission/.
"""

from __future__ import annotations

import json
import subprocess
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")
from _bootstrap import ROOT, load_config  # noqa: E402
from admet import chemprop_runner as cp  # noqa: E402
from admet.data import inverse_transform  # noqa: E402
from admet.metrics import endpoint_rae  # noqa: E402
from admet.schema import REGRESSION_ENDPOINTS  # noqa: E402
from admet.submission import clip_endpoint  # noqa: E402

TARGETS = [ep.key for ep in REGRESSION_ENDPOINTS]


def conn_key(smiles: str) -> str | None:
    try:
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors

        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            return None
        return rdMolDescriptors.CalcMolFormula(mol) and Chem.MolToInchiKey(mol).split("-")[0]
    except Exception:
        return None


def main() -> None:
    cfg = load_config(ROOT / "configs" / "base.yaml")
    proc = cfg.resolve("paths", "processed_dir")
    work = cfg.resolve("paths", "work_dir")
    work.mkdir(parents=True, exist_ok=True)

    # External exact-assay data via scikit-fingerprints HF mirrors of TDC
    # (PyTDC's own Dataverse download fails in this environment).
    # Caco2_Wang Y is already log10(Papp in cm/s); Phare MDCK is scored as
    # log10(Papp in 1e-6 cm/s) = Y + 6.
    import io
    import urllib.request

    ext_rows = []
    specs = [
        ("TDC_clearance_microsome_az", "HLM_CLint",
         lambda y: np.log10(np.clip(y, 1e-6, None))),
        ("TDC_caco2_wang", "MDCK-MDR1_Papp", lambda y: y + 6.0),
        ("TDC_ppbr_az", "PPB_fu",
         lambda y: np.log10(np.clip(1.0 - np.clip(y, 0, 99.9) / 100.0, 1e-4, None))),
    ]
    for ds_name, col, fn in specs:
        try:
            fname = ds_name.lower() + ".csv"
            url = f"https://huggingface.co/datasets/scikit-fingerprints/{ds_name}/resolve/main/{fname}"
            df = pd.read_csv(io.BytesIO(urllib.request.urlopen(url, timeout=120).read()))
            print(ds_name, "rows", len(df), list(df.columns), flush=True)
            smi_col = "SMILES" if "SMILES" in df.columns else "Drug"
            edf = pd.DataFrame({"smiles": df[smi_col].astype(str)})
            edf["compound_id"] = [f"EXT-{ds_name}-{i}" for i in range(len(edf))]
            for t in TARGETS:
                edf[t] = np.nan
            edf[col] = fn(pd.to_numeric(df["Y"], errors="coerce").to_numpy(float))
            ext_rows.append(edf.dropna(subset=["smiles", col]))
        except Exception as e:
            print(f"WARN external {ds_name} failed: {e}", flush=True)

    external = pd.concat(ext_rows, ignore_index=True) if ext_rows else pd.DataFrame(
        columns=["compound_id", "smiles"] + TARGETS)
    print("external rows before decontamination:", len(external), flush=True)

    # Decontaminate: drop external compounds matching any Phare train/test
    # compound at connectivity-InChIKey level.
    phare = pd.read_csv(proc / "train_regression.csv")
    test_ids = pd.read_csv(proc / "test.csv")
    phare_smiles = list(phare["smiles"].astype(str)) + list(test_ids["smiles"].astype(str))
    blocked = {k for s in phare_smiles if (k := conn_key(s))}
    if len(external):
        keys = [conn_key(s) for s in external["smiles"]]
        keep = [k is not None and k not in blocked for k in keys]
        external = external.loc[np.array(keep)].reset_index(drop=True)
    print("external rows after decontamination:", len(external), flush=True)
    print(external[TARGETS].notna().sum().to_dict(), flush=True)

    folds = pd.read_csv(proc / "folds.csv")
    table = phare.merge(folds, on="compound_id", how="left")
    raw = pd.read_csv(proc / "train_raw.csv").set_index("compound_id")

    oof_frames = []
    fold_rows = []
    for k in sorted(table["fold"].dropna().unique()):
        tr_phare = table[(table["fold"] != k) & table["smiles"].notna()]
        va = table[(table["fold"] == k) & table["smiles"].notna()].copy()
        train_df = pd.concat([tr_phare[["compound_id", "smiles"] + TARGETS], external], ignore_index=True)
        tr_csv = work / f"transfer_train_fold{int(k)}.csv"
        va_csv = work / f"transfer_val_fold{int(k)}.csv"
        train_df.to_csv(tr_csv, index=False)
        va.to_csv(va_csv, index=False)
        fold_dir = work / f"transfer_fold{int(k)}"
        cp.train(tr_csv, fold_dir, cfg, "regression", TARGETS, val_csv=va_csv)
        preds = cp.predict(va[["compound_id", "smiles"]], fold_dir,
                           work / f"transfer_pred_fold{int(k)}.csv", cfg)
        from _bootstrap import normalize_preds, parse_predictions

        preds = normalize_preds(preds, TARGETS)
        oof = pd.DataFrame({"compound_id": preds["compound_id"].to_numpy()})
        row = {"fold": int(k)}
        for ep in REGRESSION_ENDPOINTS:
            how = cfg.train.target_transform.get(ep.key, "identity")
            lin = clip_endpoint(ep.key, pd.Series(
                inverse_transform(parse_predictions(preds, ep.key, "regression"), how)), cfg).to_numpy()
            oof[ep.key] = lin
            y_true = np.array([raw[ep.key].get(i, np.nan) for i in preds["compound_id"]], float)
            row[f"RAE_{ep.key}"] = float(endpoint_rae(y_true, lin, ep))
        row["MA_RAE"] = float(np.mean([row[f"RAE_{e.key}"] for e in REGRESSION_ENDPOINTS]))
        fold_rows.append(row)
        oof_frames.append(oof)
        print(json.dumps(row), flush=True)

    oof_all = pd.concat(oof_frames, ignore_index=True)
    oof_all.to_csv(work / "transfer_oof_regression.csv", index=False)
    report = {
        "n_external_after_decontamination": int(len(external)),
        "external_coverage": {t: int(external[t].notna().sum()) for t in TARGETS},
        "folds": fold_rows,
        "macro_fold_mean": float(np.mean([r["MA_RAE"] for r in fold_rows])),
        "v1_chemprop_cv_macro": 0.7532487771475831,
    }
    report["delta_vs_v1"] = report["macro_fold_mean"] - report["v1_chemprop_cv_macro"]
    (work / "transfer_cv_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    print("TRANSFER_CV_DONE", flush=True)


if __name__ == "__main__":
    main()
