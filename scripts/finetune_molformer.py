#!/usr/bin/env python
"""Fine-tune MoLFormer-XL encoder + multitask heads on Phare regression.

5-fold scaffold CV, masked MAE loss on per-fold-standardised scored targets,
early stopping on validation macro-RAE. Test predictions averaged over fold
best checkpoints. Outputs work/ft_molformer_oof_regression.csv,
work/ft_molformer_test_regression.csv, work/ft_molformer_report.json.
Run on JarvisLabs GPU (embeddings script is scripts/embed_molformer.py).
"""

from __future__ import annotations

import json
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from _bootstrap import ROOT, load_config
from admet.metrics import endpoint_rae
from admet.schema import REGRESSION_ENDPOINTS
from admet.submission import clip_endpoint

MODEL_ID = "ibm-research/MoLFormer-XL-both-10pct"
EPOCHS = 5
BS = 64
ENC_LR = 1e-5
HEAD_LR = 1e-3


class SmilesDS(Dataset):
    def __init__(self, encs, y=None):
        self.encs = encs
        self.y = y

    def __len__(self):
        return len(self.encs)

    def __getitem__(self, i):
        item = {"input_ids": self.encs[i]["input_ids"], "attention_mask": self.encs[i]["attention_mask"]}
        if self.y is not None:
            item["y"] = self.y[i]
        return item


def collate(batch, pad_id):
    maxlen = max(len(b["input_ids"]) for b in batch)
    input_ids, attn = [], []
    for b in batch:
        n = len(b["input_ids"])
        input_ids.append(b["input_ids"] + [pad_id] * (maxlen - n))
        attn.append(b["attention_mask"] + [0] * (maxlen - n))
    out = {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attn, dtype=torch.long),
    }
    if "y" in batch[0]:
        out["y"] = torch.tensor(np.array([b["y"] for b in batch]), dtype=torch.float32)
    return out


class Net(nn.Module):
    def __init__(self, encoder, hidden: int, n_out: int = 4):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(hidden, n_out))

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.head(pooled)


def main() -> None:
    t0 = time.time()
    cfg = load_config(ROOT / "configs" / "base.yaml")
    proc = cfg.resolve("paths", "processed_dir")
    work = cfg.resolve("paths", "work_dir")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, flush=True)

    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError:
        import subprocess as _sp
        _sp.check_call([sys.executable, "-m", "pip", "install", "transformers", "safetensors"])
        from transformers import AutoModel, AutoTokenizer

    reg = pd.read_csv(proc / "train_regression.csv").merge(
        pd.read_csv(proc / "folds.csv"), on="compound_id", how="left")
    raw = pd.read_csv(proc / "train_raw.csv").set_index("compound_id")
    test = pd.read_csv(proc / "test.csv")
    keys = [ep.key for ep in REGRESSION_ENDPOINTS]
    Y = reg[keys].to_numpy(dtype=np.float32)
    fold = reg["fold"].to_numpy()
    folds = sorted(np.unique(fold))
    y_lin = {k: np.array([raw[k].get(i, np.nan) for i in reg["compound_id"]], float) for k in keys}

    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    pad_id = tok.pad_token_id or 0
    print("tokenising...", flush=True)
    tr_enc = tok(reg["smiles"].astype(str).tolist(), truncation=True, max_length=512)["input_ids"]
    te_enc_ids = tok(test["smiles"].astype(str).tolist(), truncation=True, max_length=512)["input_ids"]
    tr_encs = [{"input_ids": list(map(int, ids)), "attention_mask": [1] * len(ids)} for ids in tr_enc]
    te_encs = [{"input_ids": list(map(int, ids)), "attention_mask": [1] * len(ids)} for ids in te_enc_ids]
    print(f"tokenised train={len(tr_encs)} test={len(te_encs)} ({time.time()-t0:.0f}s)", flush=True)

    base_model = AutoModel.from_pretrained(MODEL_ID, trust_remote_code=True)
    hidden = base_model.config.hidden_size if hasattr(base_model.config, "hidden_size") else 768

    oof_scored = np.full_like(Y, np.nan, dtype=float)
    test_scored = np.zeros((len(te_encs), len(keys)))
    report = {"endpoints": {}}

    for k in folds:
        tr = np.where(fold != k)[0]
        va = np.where(fold == k)[0]
        mu = np.nanmean(Y[tr], axis=0)
        sd = np.nanstd(Y[tr], axis=0) + 1e-6
        Yz = (np.nan_to_num(Y) - mu) / sd
        M = np.isfinite(Y).astype(np.float32)

        torch.manual_seed(42 + int(k))
        import copy
        encoder = copy.deepcopy(base_model)
        model = Net(encoder, hidden).to(device)
        params = [
            {"params": model.encoder.parameters(), "lr": ENC_LR},
            {"params": model.head.parameters(), "lr": HEAD_LR},
        ]
        opt = torch.optim.AdamW(params, weight_decay=0.01)
        train_ds = SmilesDS([tr_encs[i] for i in tr], Yz[tr])
        # attach masks via y-index trick: store mask alongside by index mapping in collate step below
        dl = DataLoader(train_ds, batch_size=BS, shuffle=True,
                        collate_fn=lambda b: collate(b, pad_id))
        mask_tr = torch.tensor(M[tr], device=device)
        # NOTE: DataLoader shuffles; mask alignment handled by carrying indices instead:
        # simpler path -- rebuild loader with index dataset
        idx_ds = torch.utils.data.TensorDataset(torch.arange(len(tr)))
        dl = DataLoader(idx_ds, batch_size=BS, shuffle=True)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * max(1, len(dl)))
        loss_fn = nn.L1Loss(reduction="none")
        tr_t = torch.tensor(tr, device=device)

        def predict_rows(rows_idx):
            model.eval()
            ds = SmilesDS([tr_encs[i] for i in rows_idx])
            dl2 = DataLoader(ds, batch_size=128, shuffle=False,
                             collate_fn=lambda b: collate(b, pad_id))
            preds = []
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                for b in dl2:
                    preds.append(model(b["input_ids"].to(device), b["attention_mask"].to(device)).float().cpu().numpy())
            return np.vstack(preds) * sd + mu

        best = (np.inf, None)
        for epoch in range(EPOCHS):
            model.train()
            for (local_idx,) in dl:
                rows = tr_t[local_idx.to(device)]
                # build batch tensors on the fly from tr_encs
                items = [tr_encs[i] for i in rows.cpu().numpy().tolist()]
                batch = collate(items, pad_id)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    pred = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
                    loss = (loss_fn(pred.float(), torch.tensor(Yz[rows.cpu().numpy()], device=device)) * mask_tr[local_idx.to(device)]).sum() / mask_tr[local_idx.to(device)].sum().clamp(min=1)
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step()
            vp = predict_rows(va.tolist())
            scores = []
            for j, ep in enumerate(REGRESSION_ENDPOINTS):
                plin = 10 ** vp[:, j] if ep.scale == "log10" else vp[:, j]
                scores.append(endpoint_rae(y_lin[ep.key][va], plin, ep))
            macro = float(np.mean(scores))
            if macro < best[0]:
                best = (macro, {n: p.detach().clone() for n, p in model.state_dict().items()})
            print(f"fold {k} epoch {epoch} val macro {macro:.4f} best {best[0]:.4f} ({time.time()-t0:.0f}s)", flush=True)
        model.load_state_dict(best[1])
        oof_scored[va] = predict_rows(va.tolist())

        # test predictions with best checkpoint (need test encoder items)
        model.eval()
        ds_te = SmilesDS(te_encs)
        dl_te = DataLoader(ds_te, batch_size=128, shuffle=False, collate_fn=lambda b: collate(b, pad_id))
        preds = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            for b in dl_te:
                preds.append(model(b["input_ids"].to(device), b["attention_mask"].to(device)).float().cpu().numpy())
        test_scored += (np.vstack(preds) * sd + mu) / len(folds)
        print(f"fold {k} done best {best[0]:.4f}", flush=True)

    def to_linear(arr):
        out = np.zeros_like(arr, dtype=float)
        for j, ep in enumerate(REGRESSION_ENDPOINTS):
            out[:, j] = 10 ** arr[:, j] if ep.scale == "log10" else arr[:, j]
        return out

    oof_lin = to_linear(oof_scored)
    test_lin = to_linear(test_scored)
    oof_df = pd.DataFrame({"compound_id": reg["compound_id"].to_numpy()})
    test_df = pd.DataFrame({"compound_id": test["compound_id"].to_numpy()})
    for j, ep in enumerate(REGRESSION_ENDPOINTS):
        fr = [endpoint_rae(y_lin[ep.key][(fold == kk) & np.isfinite(Y[:, j])],
                           oof_lin[(fold == kk) & np.isfinite(Y[:, j]), j], ep) for kk in folds]
        report["endpoints"][ep.key] = {"fold_mean_rae": float(np.mean(fr)), "folds": [float(x) for x in fr]}
        oof_df[ep.key] = clip_endpoint(ep.key, pd.Series(oof_lin[:, j]), cfg).values
        test_df[ep.key] = clip_endpoint(ep.key, pd.Series(test_lin[:, j]), cfg).values
    report["macro_fold_mean"] = float(np.mean([v["fold_mean_rae"] for v in report["endpoints"].values()]))
    oof_df.to_csv(work / "ft_molformer_oof_regression.csv", index=False)
    test_df.to_csv(work / "ft_molformer_test_regression.csv", index=False)
    (work / "ft_molformer_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    print("FT_DONE", flush=True)


if __name__ == "__main__":
    main()
