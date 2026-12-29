#!/usr/bin/env python
"""Embed train/test SMILES with a pretrained MoLFormer-XL encoder (GPU).

Outputs work/embeddings_train.npz and work/embeddings_test.npz with
(ids, emb) mean-pooled embeddings for downstream LightGBM/Chemprop-blend CV.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import torch
    from transformers import AutoModel, AutoTokenizer
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "transformers", "safetensors"])
    import torch
    from transformers import AutoModel, AutoTokenizer

MODEL_ID = "ibm-research/MoLFormer-XL-both-10pct"
ROOT = Path(__file__).resolve().parent.parent
BATCH = 64


def embed(smiles: list[str], tok, model, device) -> np.ndarray:
    out = []
    for i in range(0, len(smiles), BATCH):
        batch = smiles[i:i + BATCH]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        with torch.no_grad():
            h = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        out.append(pooled.float().cpu().numpy())
        if (i // BATCH) % 20 == 0:
            print(f"{i + len(batch)}/{len(smiles)}", flush=True)
    return np.vstack(out).astype(np.float32)


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModel.from_pretrained(MODEL_ID, trust_remote_code=True).to(device).eval()

    proc = ROOT / "data" / "processed"
    work = ROOT / "work"
    work.mkdir(exist_ok=True)
    for split in ("train", "test"):
        df = pd.read_csv(proc / ("train_raw.csv" if split == "train" else "test.csv"))
        id_col = "compound_id"
        emb = embed(df["smiles"].astype(str).tolist(), tok, model, device)
        np.savez_compressed(work / f"embeddings_{split}.npz", ids=df[id_col].to_numpy(), emb=emb)
        print(split, emb.shape, f"{time.time()-t0:.0f}s", flush=True)
    print("EMBED_DONE", flush=True)


if __name__ == "__main__":
    main()
