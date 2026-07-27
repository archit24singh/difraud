#!/usr/bin/env python3
"""
08_ablations.py -- Two ablations, resumable.

  prior : nnPU on job_scams at c=0.10, class prior in {oracle true, estimated,
          true*0.8, true*1.2}.  Tests sensitivity to prior misestimation -- the
          honest weak point of PU learning.
  xdom  : train nnPU+SSL on job_scams PU (c=0.25) and test on EVERY domain's
          test set (cross-domain transfer), addressing Paper 2 Limitation 3
          (no out-of-domain test data).  MiniLM space is shared across domains
          so scores are comparable.

Usage: python3 08_ablations.py prior   |   python3 08_ablations.py xdom
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "scripts"))
CACHE = HERE / "cache"
RESULTS = HERE / "results"
import pu_lib as pu

DOMAINS = ["phishing", "fake_news", "political_statements", "product_reviews",
           "job_scams", "sms", "twitter_rumours"]
SEEDS = [0, 1, 2]


def load():
    df = pd.read_parquet(CACHE / "difraud.parquet").reset_index(drop=True)
    E = np.load(CACHE / "embeddings.npy").astype(np.float32)
    return df, E


def arrays(df, E, dom, split):
    m = (df.domain == dom).to_numpy()
    sub = df[m]; Es = E[m]
    sp = (sub.split == split).to_numpy()
    return Es[sp], sub.label.to_numpy()[sp]


def prior_ablation(df, E):
    dom, c = "job_scams", 0.10
    Xtr, ytr = arrays(df, E, dom, "train")
    Xva, yva = arrays(df, E, dom, "validation")
    Xte, yte = arrays(df, E, dom, "test")
    pi_true = float(ytr.mean())
    rows = []
    for seed in SEEDS:
        labeled = pu.make_pu(ytr, c, seed)
        pi_hat = pu.estimate_prior_en(Xtr, labeled, seed)
        settings = {
            "oracle_true": pi_true,
            "estimated": pi_hat,
            "true_x0.8": pi_true * 0.8,
            "true_x1.2": pi_true * 1.2,
        }
        for name, pi in settings.items():
            m = pu.train_nnpu(Xtr, labeled, float(np.clip(pi, 0.005, 0.99)),
                              seed, ssl=False, epochs=36)
            e = pu.evaluate(pu._proba(m, Xte), yte, pu._proba(m, Xva), yva)
            rows.append({"domain": dom, "c": c, "seed": seed,
                         "prior_setting": name, "pi_used": round(float(pi), 4),
                         "pi_true": round(pi_true, 4), **e})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "08_prior_ablation.csv", index=False)
    print(out.groupby("prior_setting")[["prauc", "f1"]].mean().round(4).to_string())


def xdom(df, E):
    src, c = "job_scams", 0.25
    Xtr, ytr = arrays(df, E, src, "train")
    Xva, yva = arrays(df, E, src, "validation")
    rows = []
    for seed in SEEDS:
        labeled = pu.make_pu(ytr, c, seed)
        pi_hat = pu.estimate_prior_en(Xtr, labeled, seed)
        m = pu.train_nnpu(Xtr, labeled, pi_hat, seed, ssl=True, epochs=36)
        for tgt in DOMAINS:
            Xte, yte = arrays(df, E, tgt, "test")
            e = pu.evaluate(pu._proba(m, Xte), yte, pu._proba(m, Xva), yva)
            rows.append({"src": src, "c": c, "seed": seed, "target": tgt,
                         "target_prevalence": round(float(yte.mean()), 4), **e})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "08_crossdomain.csv", index=False)
    agg = out.groupby("target")[["prauc", "f1"]].agg(["mean", "std"]).round(4)
    print(agg.to_string())


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "prior"
    df, E = load()
    if which == "prior":
        prior_ablation(df, E)
    elif which == "xdom":
        xdom(df, E)
    return 0


if __name__ == "__main__":
    sys.exit(main())
