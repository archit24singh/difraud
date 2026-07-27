#!/usr/bin/env python3
"""
06_geometry.py -- Domain geometry of DIFrauD in MiniLM space.

Three questions, tied to the Paper 1 / Paper 2 critiques:

1. Inter-domain similarity: mean-pooled centroid cosine between every pair of
   domains.  If domains sit in disjoint regions, a model pooling them is doing
   multi-task routing, not learning a universal deception signal.

2. Domain identifiability: a 7-way logistic classifier predicting *which
   domain* a text came from.  If it is near-perfect, the domains are trivially
   separable by surface features, reinforcing (1): "domain-independent" pooled
   training mostly lets the model tell the domains apart and apply a
   per-domain rule.

3. Label separability floor: per-domain linear-probe (logistic on frozen
   embeddings) F1 / PR-AUC -- how much of each task is trivially linearly
   separable, the "floor" both papers' headline numbers should be read against.

Also writes a 2-D PCA scatter per domain (colored by label) as a light-weight
stand-in for UMAP (avoids the umap-learn dependency).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
CACHE = HERE / "cache"
RESULTS = HERE / "results"
FIGS = HERE / "figs"
FIGS.mkdir(exist_ok=True)

DOMAINS = [
    "phishing", "fake_news", "political_statements", "product_reviews",
    "job_scams", "sms", "twitter_rumours",
]


def main() -> int:
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    df = pd.read_parquet(CACHE / "difraud.parquet").reset_index(drop=True)
    E = np.load(CACHE / "embeddings.npy").astype(np.float32)

    if which in ("all", "sim"):
        cents = {}
        for dom in DOMAINS:
            m = (df.domain == dom).to_numpy()
            c = E[m].mean(0)
            cents[dom] = c / (np.linalg.norm(c) + 1e-9)
        M = np.zeros((7, 7))
        for i, a in enumerate(DOMAINS):
            for j, b in enumerate(DOMAINS):
                M[i, j] = float(cents[a] @ cents[b])
        sim = pd.DataFrame(np.round(M, 3), index=DOMAINS, columns=DOMAINS)
        sim.to_csv(RESULTS / "06_interdomain_cosine.csv")
        print("== inter-domain centroid cosine =="); print(sim.to_string())

    if which in ("all", "domainid"):
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, f1_score
        tr = (df.split == "train").to_numpy()
        te = (df.split == "test").to_numpy()
        dom_code = {d: i for i, d in enumerate(DOMAINS)}
        yd = df.domain.map(dom_code).to_numpy()
        clf = LogisticRegression(max_iter=500, C=1.0, multi_class="multinomial",
                                 n_jobs=4)
        clf.fit(E[tr], yd[tr])
        pred = clf.predict(E[te])
        acc = accuracy_score(yd[te], pred)
        f1m = f1_score(yd[te], pred, average="macro")
        # majority-class baseline
        maj = pd.Series(yd[tr]).value_counts(normalize=True).iloc[0]
        pd.DataFrame([{
            "domain_id_test_acc": round(acc, 4),
            "domain_id_macro_f1": round(f1m, 4),
            "majority_baseline_acc": round(float(maj), 4),
        }]).to_csv(RESULTS / "06_domain_id.csv", index=False)
        print(f"domain-ID test acc={acc:.4f} macroF1={f1m:.4f} "
              f"(majority baseline {maj:.4f})")

    if which in ("all", "probe"):
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import average_precision_score, f1_score
        recs = []
        for dom in DOMAINS:
            m = (df.domain == dom).to_numpy()
            sub = df[m]; Es = E[m]
            tr = (sub.split == "train").to_numpy()
            va = (sub.split == "validation").to_numpy()
            te = (sub.split == "test").to_numpy()
            y = sub.label.to_numpy()
            clf = LogisticRegression(max_iter=2000, C=1.0,
                                     class_weight="balanced")
            clf.fit(Es[tr], y[tr])
            sv = clf.predict_proba(Es[va])[:, 1]
            st = clf.predict_proba(Es[te])[:, 1]
            # tune F1 threshold on val
            best_t, best_f = 0.5, -1
            for t in np.unique(sv):
                f = f1_score(y[va], (sv >= t).astype(int), zero_division=0)
                if f > best_f:
                    best_f, best_t = f, t
            f1 = f1_score(y[te], (st >= best_t).astype(int), zero_division=0)
            pr = average_precision_score(y[te], st)
            recs.append({"domain": dom, "probe_f1": round(f1, 4),
                         "probe_prauc": round(pr, 4)})
        pd.DataFrame(recs).to_csv(RESULTS / "06_linear_probe.csv", index=False)
        print("== linear-probe (frozen MiniLM) =="); print(pd.DataFrame(recs).to_string(index=False))

    if which in ("all", "scatter"):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.decomposition import PCA
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        for ax, dom in zip(axes.ravel(), DOMAINS):
            m = (df.domain == dom).to_numpy()
            Es = E[m]; y = df.label.to_numpy()[m]
            # subsample for speed
            if len(Es) > 3000:
                sel = np.random.default_rng(0).choice(len(Es), 3000, replace=False)
                Es, y = Es[sel], y[sel]
            p = PCA(n_components=2).fit_transform(Es)
            ax.scatter(p[y == 0, 0], p[y == 0, 1], s=3, alpha=0.3, label="truthful")
            ax.scatter(p[y == 1, 0], p[y == 1, 1], s=3, alpha=0.3, label="deceptive")
            ax.set_title(dom); ax.set_xticks([]); ax.set_yticks([])
        axes.ravel()[-1].axis("off")
        axes.ravel()[0].legend(markerscale=4, fontsize=8)
        fig.suptitle("DIFrauD per-domain PCA(2) of frozen MiniLM embeddings, by label")
        fig.tight_layout()
        fig.savefig(FIGS / "06_pca_by_domain.png", dpi=110)
        print("wrote figs/06_pca_by_domain.png")

    return 0


if __name__ == "__main__":
    sys.exit(main())
