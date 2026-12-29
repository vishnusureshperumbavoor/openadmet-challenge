#!/usr/bin/env python
"""GPU MLP heads on MoLFormer embeddings + Morgan/descriptor features.

Multitask regression (4 endpoints, scored scale) with masked MAE loss.
5-fold scaffold CV; test predictions averaged over fold models.
Outputs work/gpu_mlp_oof_regression.csv, work/gpu_mlp_test_regression.csv,
work/gpu_mlp_report.json. Run this on JarvisLabs (see scripts/embed_molformer.py
for the embeddings in work/embeddings_{train,test}.npz).
"""

from __future__ import annotations

import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from _bootstrap import ROOT, load_config
from admet.descriptors import featurize
from admet.metrics import endpoint_rae
from admet.schema import REGRESSION_ENDPOINTS
from admet.submission import clip_endpoint

EPOCHS = 60
BS = 64
HIDDEN = 512


class Net(nn.Module):
    def __init__(self, d_in: int, d_out: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, HIDDEN), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(HIDDEN, HIDDEN), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(HIDDEN, d_out),
        )

    def forward(self, x):
        return self.net(x)


def main() -> None:
    t0 = time.time()
    cfg = load_config(ROOT / "configs" / "base.yaml")
    proc = cfg.resolve("paths", "processed_dir")
    work = cfg.resolve("paths", "work_dir")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, flush=True)

    reg = pd.read_csv(proc / "train_regression.csv").merge(
        pd.read_csv(proc / "folds.csv"), on="compound_id", how="left")
    raw = pd.read_csv(proc / "train_raw.csv").set_index("compound_id")
    test = pd.read_csv(proc / "test.csv")

    # Embeddings only (768-d MoLFormer). Morgan/descriptor featurisation was
    # removed: it dominated runtime/memory on the instance while GPU idled.
    data = reg.reset_index(drop=True)
    test_ids_valid = test["compound_id"].to_numpy()
    test_all_ids = test["compound_id"].to_numpy()

    etr = np.load(work / "embeddings_train.npz", allow_pickle=True)
    ete = np.load(work / "embeddings_test.npz", allow_pickle=True)
    emb_tr = etr["emb"]  # load once: NpzFile.__getitem__ re-decompresses per access
    emb_te = ete["emb"]
    emap = {i: j for j, i in enumerate(etr["ids"])}
    tmap = {i: j for j, i in enumerate(ete["ids"])}
    X = np.array([emb_tr[emap[i]] for i in data["compound_id"]], dtype=np.float32)
    Xte = np.array([emb_te[tmap[i]] for i in test_ids_valid], dtype=np.float32)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    X = (X - mu) / sd
    Xte = (Xte - mu) / sd
    print(f"embeddings train={X.shape} test={Xte.shape}", flush=True)

    keys = [ep.key for ep in REGRESSION_ENDPOINTS]
    Y = data[keys].to_numpy(dtype=np.float32)  # scored scale, NaN = unmeasured
    fold = data["fold"].to_numpy()
    folds = sorted(np.unique(fold))

    oof_scored = np.full_like(Y, np.nan)
    test_scored = np.zeros((len(Xte), len(keys)), dtype=np.float64)

    Xt = torch.tensor(X, device=device)
    Xtet = torch.tensor(Xte, device=device)
    Yt = torch.tensor(np.nan_to_num(Y), device=device)
    Mt = torch.tensor(np.isfinite(Y).astype(np.float32), device=device)

    for k in folds:
        tr = np.where(fold != k)[0]
        va = np.where(fold == k)[0]
        torch.manual_seed(42 + int(k))
        model = Net(X.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        loss_fn = nn.L1Loss(reduction="none")
        ds = TensorDataset(torch.arange(len(tr), device=device))
        dl = DataLoader(ds, batch_size=BS, shuffle=True)
        tr_t = torch.tensor(tr, device=device)
        va_t = torch.tensor(va, device=device)
        best = (np.inf, None)
        for epoch in range(EPOCHS):
            model.train()
            for (idx,) in dl:
                rows = tr_t[idx]
                pred = model(Xt[rows])
                loss = (loss_fn(pred, Yt[rows]) * Mt[rows]).sum() / Mt[rows].sum().clamp(min=1)
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                vp = model(Xt[va_t]).cpu().numpy()
            scores = []
            for j, ep in enumerate(REGRESSION_ENDPOINTS):
                ylin = np.array([raw[ep.key].get(i, np.nan) for i in data["compound_id"].to_numpy()[va]], float)
                plin = 10 ** vp[:, j] if ep.scale == "log10" else vp[:, j]
                scores.append(endpoint_rae(ylin, plin, ep))
            macro = float(np.mean(scores))
            if macro < best[0]:
                best = (macro, {n: p.detach().clone() for n, p in model.state_dict().items()})
        model.load_state_dict(best[1]); model.eval()
        with torch.no_grad():
            oof_scored[va] = model(Xt[va_t]).cpu().numpy()
            test_scored += model(Xtet).cpu().numpy() / len(folds)
        print(f"fold {k} best macro {best[0]:.4f} ({time.time()-t0:.0f}s)", flush=True)

    def to_linear(scored_arr):
        out = np.zeros_like(scored_arr, dtype=float)
        for j, ep in enumerate(REGRESSION_ENDPOINTS):
            out[:, j] = 10 ** scored_arr[:, j] if ep.scale == "log10" else scored_arr[:, j]
        return out

    oof_df = pd.DataFrame({"compound_id": data["compound_id"].to_numpy()})
    test_df = pd.DataFrame({"compound_id": test_ids_valid})
    report = {"endpoints": {}}
    oof_lin = to_linear(oof_scored)
    test_lin = to_linear(test_scored)
    for j, ep in enumerate(REGRESSION_ENDPOINTS):
        ylin = np.array([raw[ep.key].get(i, np.nan) for i in data["compound_id"].to_numpy()], float)
        fr = [endpoint_rae(ylin[(fold == k) & np.isfinite(Y[:, j])], oof_lin[(fold == k) & np.isfinite(Y[:, j]), j], ep)
              for k in folds]
        report["endpoints"][ep.key] = {"fold_mean_rae": float(np.mean(fr)), "folds": [float(x) for x in fr]}
        oof_df[ep.key] = clip_endpoint(ep.key, pd.Series(oof_lin[:, j]), cfg).values
        test_df[ep.key] = clip_endpoint(ep.key, pd.Series(test_lin[:, j]), cfg).values
        print(ep.key, round(float(np.mean(fr)), 4), flush=True)
    report["macro_fold_mean"] = float(np.mean([v["fold_mean_rae"] for v in report["endpoints"].values()]))

    oof_df.to_csv(work / "gpu_mlp_oof_regression.csv", index=False)
    full_test = pd.DataFrame({"compound_id": test_all_ids}).merge(test_df, on="compound_id", how="left")
    for ep in REGRESSION_ENDPOINTS:
        full_test[ep.key] = full_test[ep.key].fillna(float(raw[ep.key].median()))
    full_test.to_csv(work / "gpu_mlp_test_regression.csv", index=False)
    (work / "gpu_mlp_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    print("GPU_MLP_DONE", flush=True)


if __name__ == "__main__":
    main()
