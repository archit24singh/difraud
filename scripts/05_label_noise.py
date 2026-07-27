#!/usr/bin/env python3
"""
05_label_noise.py -- Cleanlab confident-learning re-audit of DIFrauD.

The dataset card states every domain "has been cleaned using Cleanlab" with
problematic samples manually examined.  We turn the same tool back on the
released data: fit a cheap logistic classifier on the frozen MiniLM embeddings
with 5-fold cross-validation to get out-of-sample predicted probabilities, then
run Cleanlab's confident learning (`find_label_issues`) to estimate how many
labels still look wrong.

A non-trivial residual flag rate does NOT prove the labels are wrong -- it
means the cleaning the card advertises did not drive confident-learning
disagreement to zero, which is the honest, checkable claim.  We surface the
per-domain flagged rate and dump the highest-confidence flagged examples for
manual inspection (especially product_reviews and sms, per the handoff).

Runs one domain per invocation (arg) so it fits the wall-clock cap; writes a
per-domain CSV and a JSONL of examples, then a combined summary when all seven
are present.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
CACHE = HERE / "cache"
RESULTS = HERE / "results"
ND = RESULTS / "05_noise"
ND.mkdir(parents=True, exist_ok=True)

DOMAINS = [
    "phishing", "fake_news", "political_statements", "product_reviews",
    "job_scams", "sms", "twitter_rumours",
]


def audit_domain(dom: str) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    from cleanlab.filter import find_label_issues

    df = pd.read_parquet(CACHE / "difraud.parquet").reset_index(drop=True)
    E = np.load(CACHE / "embeddings.npy").astype(np.float32)
    idx = df.index[df.domain == dom].to_numpy()
    X = E[idx]
    y = df.label.to_numpy()[idx]

    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
    proba = cross_val_predict(clf, X, y, cv=5, method="predict_proba", n_jobs=4)

    issues = find_label_issues(
        labels=y, pred_probs=proba, return_indices_ranked_by="self_confidence",
        filter_by="prune_by_noise_rate",
    )
    # rank quality scores for reporting
    from cleanlab.rank import get_label_quality_scores
    q = get_label_quality_scores(labels=y, pred_probs=proba)

    n = len(y)
    flagged = len(issues)
    # of flagged, how many are pos vs neg given labels
    lab_flag = y[issues]
    rec = {
        "domain": dom,
        "n": int(n),
        "prevalence": round(float(y.mean()), 4),
        "flagged": int(flagged),
        "flagged_pct": round(100 * flagged / n, 3),
        "flagged_pos": int((lab_flag == 1).sum()),
        "flagged_neg": int((lab_flag == 0).sum()),
        "mean_quality": round(float(q.mean()), 4),
    }
    pd.DataFrame([rec]).to_csv(ND / f"{dom}.csv", index=False)

    # top-20 lowest-quality flagged examples for manual inspection
    ex = []
    order = issues[:20]
    for i in order:
        ex.append({
            "domain": dom,
            "given_label": int(y[i]),
            "p_deceptive": round(float(proba[i, 1]), 4),
            "quality": round(float(q[i]), 4),
            "text": df.loc[idx[i], "text"][:300],
        })
    with (ND / f"{dom}_examples.jsonl").open("w", encoding="utf-8") as fh:
        for e in ex:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    return rec


def combine() -> None:
    rows = []
    for dom in DOMAINS:
        f = ND / f"{dom}.csv"
        if f.exists():
            rows.append(pd.read_csv(f))
    if len(rows) == len(DOMAINS):
        out = pd.concat(rows, ignore_index=True)
        out.to_csv(RESULTS / "05_label_noise_summary.csv", index=False)
        print("ALL_DOMAINS_DONE")
        print(out.to_string(index=False))


def main() -> int:
    arg = sys.argv[1] if len(sys.argv) > 1 else "combine"
    if arg == "combine":
        combine()
        return 0
    rec = audit_domain(arg)
    print(rec)
    combine()
    return 0


if __name__ == "__main__":
    sys.exit(main())
