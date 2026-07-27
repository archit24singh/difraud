#!/usr/bin/env python3
"""10_figs.py -- report figures from the result CSVs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
RESULTS = HERE / "results"
FIGS = HERE / "figs"
FIGS.mkdir(exist_ok=True)


def fig_prauc_vs_c():
    d = pd.read_csv(RESULTS / "07_pu_results.csv")
    domains = ["job_scams", "phishing", "sms", "pooled"]
    methods = ["naive_pn", "elkan_noto", "nnpu", "nnpu_ssl", "oracle"]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2), sharey=False)
    for ax, dom in zip(axes, domains):
        sub = d[d.domain == dom]
        for meth in methods:
            m = sub[sub.method == meth].groupby("c").prauc.agg(["mean", "std"])
            ax.errorbar(m.index, m["mean"], yerr=m["std"], marker="o",
                        capsize=3, label=meth)
        ax.set_title(dom); ax.set_xlabel("labeled-positive fraction c")
        ax.set_ylabel("PR-AUC"); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("PU detector PR-AUC vs label budget (mean±std over 3 seeds)")
    fig.tight_layout()
    fig.savefig(FIGS / "10_prauc_vs_c.png", dpi=110)
    print("wrote 10_prauc_vs_c.png")


def fig_quality():
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    # near-dup leakage at 0.99
    nd = pd.read_csv(RESULTS / "04_near_dup_leakage.csv")
    nd = nd[(nd.split == "test") & (nd.threshold == 0.99)].set_index("domain")
    nd["near_dup_pct"].sort_values().plot.barh(ax=axes[0], color="#c0392b")
    axes[0].set_title("Test rows near-duplicated in train (cosine≥0.99), %")
    axes[0].set_xlabel("% of test set")
    # label noise flagged
    ln = pd.read_csv(RESULTS / "05_label_noise_summary.csv").set_index("domain")
    ln["flagged_pct"].sort_values().plot.barh(ax=axes[1], color="#e67e22")
    axes[1].set_title("Cleanlab-flagged labels (residual), %")
    axes[1].set_xlabel("% of domain")
    # trivial vs tfidf vs oracle floor
    tb = pd.read_csv(RESULTS / "03d_trivial_baselines.csv").set_index("domain")
    lp = pd.read_csv(RESULTS / "06_linear_probe.csv").set_index("domain")
    comp = pd.DataFrame({
        "all-positive F1": tb["f1_all_pos"],
        "TF-IDF F1": tb["f1_tfidf"],
        "MiniLM probe F1": lp["probe_f1"],
    })
    comp.plot.barh(ax=axes[2])
    axes[2].set_title("Trivial vs shallow separability (F1)")
    axes[2].set_xlabel("test F1"); axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "10_quality.png", dpi=110)
    print("wrote 10_quality.png")


if __name__ == "__main__":
    fig_prauc_vs_c()
    fig_quality()
