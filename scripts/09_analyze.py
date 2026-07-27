#!/usr/bin/env python3
"""
09_analyze.py -- Aggregate the PU sweep: mean +/- std over seeds, and a paired
bootstrap on the headline comparison (nnpu_ssl vs naive_pn) per domain at the
scarcest label budget (c=0.05), so we never claim a win inside noise.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
RESULTS = HERE / "results"


def main():
    d = pd.read_csv(RESULTS / "07_pu_results.csv")

    # mean +/- std over seeds for each (domain, c, method)
    g = d.groupby(["domain", "c", "method"]).agg(
        prauc_mean=("prauc", "mean"), prauc_std=("prauc", "std"),
        f1_mean=("f1", "mean"), f1_std=("f1", "std"),
        rec_mean=("recall_at_fpr10", "mean"),
    ).round(4).reset_index()
    g.to_csv(RESULTS / "09_summary_mean_std.csv", index=False)

    # headline table: PR-AUC mean(std) wide by method, one row per (domain,c)
    def fmt(row):
        return f"{row.prauc_mean:.3f}±{row.prauc_std:.3f}"
    g["cell"] = g.apply(fmt, axis=1)
    wide = g.pivot_table(index=["domain", "c"], columns="method",
                         values="cell", aggfunc="first")
    order = ["naive_pn", "elkan_noto", "nnpu", "nnpu_ssl", "oracle"]
    wide = wide[[c for c in order if c in wide.columns]]
    wide.to_csv(RESULTS / "09_prauc_wide.csv")
    print("== PR-AUC mean±std (rows: domain,c ; cols: method) ==")
    print(wide.to_string())

    # paired bootstrap: nnpu_ssl vs naive_pn, per domain, pooling seeds at c=0.05
    print("\n== paired bootstrap nnpu_ssl - naive_pn (PR-AUC, c=0.05) ==")
    rng = np.random.default_rng(0)
    for dom in d.domain.unique():
        a = d[(d.domain == dom) & (d.c == 0.05) & (d.method == "nnpu_ssl")].prauc.values
        b = d[(d.domain == dom) & (d.c == 0.05) & (d.method == "naive_pn")].prauc.values
        n = min(len(a), len(b))
        if n == 0:
            continue
        diff = a[:n] - b[:n]
        boot = [rng.choice(diff, n, replace=True).mean() for _ in range(2000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        sig = "" if (lo <= 0 <= hi) else "  *"
        print(f"  {dom:22s} Δ={diff.mean():+.4f}  95%CI[{lo:+.4f},{hi:+.4f}]{sig}")

    # SSL effect across all cells
    piv = d.pivot_table(index=["domain", "c", "seed"], columns="method",
                        values="prauc")
    ssl_gain = (piv["nnpu_ssl"] - piv["nnpu"]).describe().round(4)
    print("\n== nnpu_ssl - nnpu PR-AUC gain across all cells ==")
    print(ssl_gain.to_string())
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
