"""Frozen sentence-embedding encoder (all-MiniLM-L6-v2)."""
from __future__ import annotations

import os

import numpy as np

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAX_LEN = 128


def build_embeddings(texts, batch_size: int = 64, max_len: int = MAX_LEN,
                     cache: bool = True) -> np.ndarray:
    """Encode `texts` -> (N, 384) float32 array of L2-normalised embeddings."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    from .paths import CACHE

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).eval()
    texts = list(texts)
    out = np.empty((len(texts), 384), dtype=np.float32)
    order = np.argsort([len(t) for t in texts])
    with torch.inference_mode():
        for s in range(0, len(order), batch_size):
            idx = order[s : s + batch_size]
            batch = [texts[i] for i in idx]
            enc = tok(batch, padding=True, truncation=True, max_length=max_len,
                      return_tensors="pt")
            hs = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hs * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            out[idx] = pooled.numpy()
    if cache:
        np.save(CACHE / "embeddings.npy", out.astype(np.float16))
    return out
