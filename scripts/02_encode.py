#!/usr/bin/env python3
"""
02_encode.py -- Frozen sentence-embedding pass over the whole DIFrauD corpus.

Backbone: sentence-transformers/all-MiniLM-L6-v2 (6-layer, 384-dim), used
frozen.  We implement mean-pooling + L2 normalisation directly on top of
`transformers` rather than pulling in `sentence-transformers`, so the whole
dependency chain is torch + transformers.

The execution environment caps every shell call at 45 seconds and does not
persist background processes, so this script is *resumable*: work is split into
blocks of `BLOCK` rows, each block is written to its own `.npy`, and a run
stops cleanly when it approaches a wall-clock budget.  Re-run until it prints
ALL_DONE.

Usage:  python3 02_encode.py [budget_seconds]
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
CACHE = HERE / "cache"
EMB = CACHE / "emb"
EMB.mkdir(parents=True, exist_ok=True)

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAX_LEN = 128          # tokens; documented truncation, see report limitations
BLOCK = 2000           # rows per checkpoint file
BATCH = 64


def main() -> int:
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 36.0
    t0 = time.time()

    df = pd.read_parquet(CACHE / "difraud.parquet", columns=["text"])
    n = len(df)
    n_blocks = (n + BLOCK - 1) // BLOCK

    def valid(b: int) -> bool:
        f = EMB / f"b{b:04d}.npy"
        if not f.exists():
            return False
        lo, hi = b * BLOCK, min((b + 1) * BLOCK, n)
        try:
            a = np.load(f)
        except Exception:
            return False
        return a.shape == (hi - lo, 384)

    todo = [b for b in range(n_blocks) if not valid(b)]
    if not todo:
        # stitch
        out = np.concatenate(
            [np.load(EMB / f"b{b:04d}.npy") for b in range(n_blocks)], axis=0
        )
        assert out.shape[0] == n, (out.shape, n)
        np.save(CACHE / "embeddings.npy", out)
        print(f"ALL_DONE shape={out.shape} dtype={out.dtype}")
        return 0

    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).eval()

    texts_all = df["text"].tolist()
    done_this_run = 0
    for b in todo:
        if time.time() - t0 > budget:
            break
        lo, hi = b * BLOCK, min((b + 1) * BLOCK, n)
        chunk = texts_all[lo:hi]
        # length-sorted batching: big speedup with dynamic padding
        order = np.argsort([len(t) for t in chunk])
        sorted_texts = [chunk[i] for i in order]
        vecs = np.empty((len(chunk), 384), dtype=np.float32)
        with torch.inference_mode():
            for s in range(0, len(sorted_texts), BATCH):
                batch = sorted_texts[s : s + BATCH]
                enc = tok(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=MAX_LEN,
                    return_tensors="pt",
                )
                out = model(**enc).last_hidden_state          # (B, L, 384)
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                vecs[s : s + len(batch)] = pooled.numpy()
        unsorted = np.empty_like(vecs)
        unsorted[order] = vecs
        np.save(EMB / f"b{b:04d}.npy", unsorted.astype(np.float16))
        done_this_run += 1
        print(
            f"block {b+1}/{n_blocks} rows {lo}:{hi} "
            f"t={time.time()-t0:.1f}s",
            flush=True,
        )

    remaining = len([b for b in range(n_blocks) if not (EMB / f"b{b:04d}.npy").exists()])
    print(f"PROGRESS done_this_run={done_this_run} remaining_blocks={remaining}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
