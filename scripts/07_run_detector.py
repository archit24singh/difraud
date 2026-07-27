#!/usr/bin/env python3
"""
07_run_detector.py -- Main PU + SSL experiment sweep.

Resumable: appends one result row per (domain, c, seed, method, prior) to
results/07_pu_results.csv and skips combinations already present.  Re-invoke
with a wall-clock budget until it prints ALL_DONE.

  python3 07_run_detector.py [budget_seconds]

Design choices tied to the critiques:
* PR-AUC is the headline metric (imbalance-robust); F1 (deceptive=positive) is
  reported for comparability with Paper 2 Table 2; recall@FPR=10% for security.
* 3 seeds per cell; the analysis script reports mean +/- std and never claims a
  win inside noise.
* Class prior is ESTIMATED (Elkan-Noto) for the honest setting; an oracle-prior
  ablation is run separately (08).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "scripts"))
CACHE = HERE / "cache"
RESULTS = HERE / "results"
OUT = RESULTS / "07_pu_results.csv"

import pu_lib as pu

FOCUS = ["job_scams", "phishing", "sms"]
CS = [0.05, 0.10, 0.25, 0.50]
SEEDS = [0, 1, 2]
METHODS = ["naive_pn", "elkan_noto", "nnpu", "nnpu_ssl", "oracle"]


def load():
    df = pd.read_parquet(CACHE / "difraud.parquet").reset_index(drop=True)
    E = np.load(CACHE / "embeddings.npy").astype(np.float32)
    return df, E


def split_arrays(df, E, dom):
    if dom == "pooled":
        m = np.ones(len(df), dtype=bool)
    else:
        m = (df.domain == dom).to_numpy()
    sub = df[m]; Es = E[m]
    tr = (sub.split == "train").to_numpy()
    va = (sub.split == "validation").to_numpy()
    te = (sub.split == "test").to_numpy()
    y = sub.label.to_numpy()
    return (Es[tr], y[tr]), (Es[va], y[va]), (Es[te], y[te])


def run_cell(df, E, dom, c, seed):
    (Xtr, ytr), (Xva, yva), (Xte, yte) = split_arrays(df, E, dom)
    labeled = pu.make_pu(ytr, c, seed)
    val_labeled_pos = pu.make_pu(yva, c, seed) if (yva == 1).any() else np.zeros(len(yva), bool)
    pi_hat = pu.estimate_prior_en(Xtr, labeled, seed)
    pi_true = float(ytr.mean())

    # scale epochs / batch to train size so a single pooled cell fits the cap
    n_tr = len(Xtr)
    ep = int(max(12, min(40, 400000 // n_tr)))
    bs_u = 1024 if n_tr <= 40000 else 4096

    rows = []
    base = dict(domain=dom, c=c, seed=seed, pi_true=round(pi_true, 4),
                pi_hat=round(pi_hat, 4), epochs=ep)

    # naive PN
    m = pu.train_naive_pn(Xtr, labeled, seed, epochs=ep)
    e = pu.evaluate(pu._proba(m, Xte), yte, pu._proba(m, Xva), yva)
    rows.append({**base, "method": "naive_pn", "prior": "n/a", **e})

    # Elkan-Noto
    g, cc = pu.elkan_noto(Xtr, labeled, Xva, val_labeled_pos, seed)
    st = np.clip(g.predict_proba(Xte)[:, 1] / cc, 0, 1)
    sv = np.clip(g.predict_proba(Xva)[:, 1] / cc, 0, 1)
    e = pu.evaluate(st, yte, sv, yva)
    rows.append({**base, "method": "elkan_noto", "prior": "en_c", **e})

    # nnPU (estimated prior)
    m = pu.train_nnpu(Xtr, labeled, pi_hat, seed, ssl=False, epochs=ep, bs_u=bs_u)
    e = pu.evaluate(pu._proba(m, Xte), yte, pu._proba(m, Xva), yva)
    rows.append({**base, "method": "nnpu", "prior": "est", **e})

    # nnPU + SSL (estimated prior)
    m = pu.train_nnpu(Xtr, labeled, pi_hat, seed, ssl=True, epochs=ep, bs_u=bs_u)
    e = pu.evaluate(pu._proba(m, Xte), yte, pu._proba(m, Xva), yva)
    rows.append({**base, "method": "nnpu_ssl", "prior": "est", **e})

    # oracle upper bound
    m = pu.train_oracle(Xtr, ytr, seed, epochs=ep)
    e = pu.evaluate(pu._proba(m, Xte), yte, pu._proba(m, Xva), yva)
    rows.append({**base, "method": "oracle", "prior": "true_labels", **e})
    return rows


def done_keys():
    if not OUT.exists():
        return set()
    d = pd.read_csv(OUT)
    return set(zip(d.domain, d.c, d.seed))


def main():
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 38.0
    t0 = time.time()
    df, E = load()
    done = done_keys()
    domains = FOCUS + ["pooled"]
    todo = [(d, c, s) for d in domains for c in CS for s in SEEDS
            if (d, c, s) not in done]
    if not todo:
        print("ALL_DONE")
        return 0
    n_new = 0
    for (d, c, s) in todo:
        if time.time() - t0 > budget:
            break
        rows = run_cell(df, E, d, c, s)
        hdr = not OUT.exists()
        pd.DataFrame(rows).to_csv(OUT, mode="a", header=hdr, index=False)
        n_new += 1
        print(f"cell {d} c={c} seed={s} t={time.time()-t0:.1f}s", flush=True)
    left = len([1 for (d, c, s) in
                [(d, c, s) for d in domains for c in CS for s in SEEDS]
                if (d, c, s) not in done_keys()])
    print(f"PROGRESS new={n_new} remaining_cells={left}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
