#!/usr/bin/env python3
"""
04_leakage_embed.py -- Embedding-based near-duplicate train/test leakage.

Exact-hash leakage (03) only catches texts identical up to case/whitespace.
Real contamination hides in paraphrases and boilerplate variants.  For each
domain we take the frozen MiniLM embeddings and, for every test/validation
row, find its nearest train neighbour by cosine similarity.  Rows whose nearest
train neighbour exceeds a high threshold are near-duplicate leaks: a model can
memorise the train copy and "solve" them for free.

We report, per domain and per threshold, the fraction of the held-out set that
is near-duplicated in train, and how often the leaked neighbour shares the same
label (an even bigger problem: free correct answers).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
CACHE = HERE / "cache"
RESULTS = HERE / "results"

DOMAINS = [
    "phishing", "fake_news", "political_statements", "product_reviews",
    "job_scams", "sms", "twitter_rumours",
]
THRESHOLDS = [0.99, 0.97, 0.95]


def main() -> int:
    df = pd.read_parquet(CACHE / "difraud.parquet")
    E = np.load(CACHE / "embeddings.npy").astype(np.float32)  # already L2-normed
    df = df.reset_index(drop=True)

    recs = []
    examples = []
    for dom in DOMAINS:
        idx = df.index[df.domain == dom].to_numpy()
        sub = df.loc[idx]
        tr_mask = (sub.split == "train").to_numpy()
        tr_idx = idx[tr_mask]
        Etr = E[tr_idx]
        ytr = sub.label.to_numpy()[tr_mask]
        for split in ("test", "validation"):
            sp_mask = (sub.split == split).to_numpy()
            sp_idx = idx[sp_mask]
            Esp = E[sp_idx]
            ysp = sub.label.to_numpy()[sp_mask]
            # cosine = dot (rows are unit norm); block over held-out rows
            best_sim = np.empty(len(sp_idx), dtype=np.float32)
            best_lab = np.empty(len(sp_idx), dtype=np.int64)
            B = 512
            for s in range(0, len(sp_idx), B):
                sims = Esp[s : s + B] @ Etr.T            # (b, n_train)
                am = sims.argmax(1)
                best_sim[s : s + B] = sims[np.arange(len(am)), am]
                best_lab[s : s + B] = ytr[am]
            for th in THRESHOLDS:
                leak = best_sim >= th
                same = leak & (best_lab == ysp)
                recs.append({
                    "domain": dom, "split": split, "threshold": th,
                    "n_heldout": len(sp_idx),
                    "near_dup_n": int(leak.sum()),
                    "near_dup_pct": round(100 * leak.mean(), 3),
                    "same_label_pct": round(100 * same.mean(), 3),
                })
            # keep 1 high-sim example for the report
            if split == "test":
                j = int(best_sim.argmax())
                # find its neighbour
                sims_j = Esp[j] @ Etr.T
                k = int(sims_j.argmax())
                examples.append({
                    "domain": dom,
                    "cosine": round(float(best_sim[j]), 4),
                    "test_label": int(ysp[j]),
                    "train_label": int(ytr[k]),
                    "test_text": df.loc[sp_idx[j], "text"][:200],
                    "train_text": df.loc[tr_idx[k], "text"][:200],
                })
        print(f"  {dom} done", flush=True)

    out = pd.DataFrame(recs)
    out.to_csv(RESULTS / "04_near_dup_leakage.csv", index=False)
    pd.DataFrame(examples).to_csv(RESULTS / "04_near_dup_examples.csv", index=False)
    # compact print
    piv = out[out.split == "test"].pivot(index="domain", columns="threshold",
                                         values="near_dup_pct")
    print("test-set near-dup % of held-out with a train neighbour >= threshold:")
    print(piv.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
