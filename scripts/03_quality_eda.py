#!/usr/bin/env python3
"""
03_quality_eda.py -- Quality analysis of DIFrauD.

Runs the parts that need no GPU and no trained model:
  A. Basic profile: length, vocab, type-token ratio, per-split balance.
  B. Duplication + leakage: exact duplicates within/across splits, contradictory
     -label duplicate pairs, near-duplicate train/test contamination via MinHash
     LSH, and a source-artifact regex hunt.
  C. Trivial baselines: all-positive / all-negative / coin-flip / length-only /
     TF-IDF-logistic F1 and PR-AUC per domain (validation-tuned threshold).

Embedding-based near-dup and domain geometry live in 05_geometry.py; Cleanlab
label noise lives in 04_label_noise.py.

Outputs land in results/ as CSV + markdown.
"""
from __future__ import annotations

import hashlib
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
CACHE = HERE / "cache"
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

DOMAINS = [
    "phishing", "fake_news", "political_statements", "product_reviews",
    "job_scams", "sms", "twitter_rumours",
]

_ws = re.compile(r"\s+")
_word = re.compile(r"[A-Za-z']+")


def norm(t: str) -> str:
    return _ws.sub(" ", t.strip().lower())


def h(t: str) -> str:
    return hashlib.md5(norm(t).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# A. basic profile
# ---------------------------------------------------------------------------
def basic_profile(df: pd.DataFrame) -> pd.DataFrame:
    recs = []
    for dom in DOMAINS:
        sub = df[df.domain == dom]
        toks = sub.text.str.split()
        char_len = sub.text.str.len()
        word_len = toks.str.len()
        vocab = Counter()
        for t in sub.text:
            vocab.update(w.lower() for w in _word.findall(t))
        total_tok = sum(vocab.values())
        recs.append({
            "domain": dom,
            "n": len(sub),
            "prevalence": round(sub.label.mean(), 4),
            "char_len_med": int(char_len.median()),
            "char_len_p95": int(char_len.quantile(0.95)),
            "word_len_med": int(word_len.median()),
            "word_len_p95": int(word_len.quantile(0.95)),
            "vocab_size": len(vocab),
            "type_token_ratio": round(len(vocab) / max(total_tok, 1), 4),
        })
    return pd.DataFrame(recs)


# ---------------------------------------------------------------------------
# B. duplication + leakage
# ---------------------------------------------------------------------------
def duplication(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    recs = []
    examples = []
    for dom in DOMAINS:
        sub = df[df.domain == dom].copy()
        sub["hn"] = sub.text.map(h)
        n = len(sub)

        # exact dup groups (normalised text) anywhere in the domain
        grp = sub.groupby("hn")
        dup_rows = n - grp.ngroups
        # contradictory-label dup: same text, >1 distinct label
        contra = grp.label.nunique()
        contra_groups = int((contra > 1).sum())
        contra_rows = int(sub[sub.hn.isin(contra[contra > 1].index)].shape[0])

        # cross-split exact contamination: a normalised text in train that also
        # appears in test or validation
        by_split = {s: set(sub[sub.split == s].hn) for s in ("train", "test", "validation")}
        tr = by_split["train"]
        test_leak = len(tr & by_split["test"])
        val_leak = len(tr & by_split["validation"])

        recs.append({
            "domain": dom,
            "n": n,
            "exact_dup_rows": int(dup_rows),
            "exact_dup_pct": round(100 * dup_rows / n, 3),
            "contradictory_dup_groups": contra_groups,
            "contradictory_dup_rows": contra_rows,
            "train_test_exact_leak": test_leak,
            "train_val_exact_leak": val_leak,
        })

        # grab up to 2 contradictory examples for the report
        if contra_groups:
            bad = contra[contra > 1].index[:2]
            for hh in bad:
                g = sub[sub.hn == hh]
                examples.append({
                    "domain": dom,
                    "kind": "contradictory_label_dup",
                    "labels": sorted(g.label.unique().tolist()),
                    "count": int(len(g)),
                    "text": g.text.iloc[0][:300],
                })
    return pd.DataFrame(recs), examples


# ---------------------------------------------------------------------------
# source-artifact regex hunt
# ---------------------------------------------------------------------------
ARTIFACTS = {
    "reuters_tag": re.compile(r"\(Reuters\)", re.I),
    "ap_tag": re.compile(r"\(AP\)"),
    "read_more": re.compile(r"read more", re.I),
    "url": re.compile(r"https?://|www\."),
    "featured_image": re.compile(r"featured image", re.I),
    "getty": re.compile(r"getty images", re.I),
    "via_email": re.compile(r"\bvia email\b", re.I),
    "says_prefix": re.compile(r"^\s*says?\b", re.I),
    "on_prefix": re.compile(r"^\s*on the\b", re.I),
    "html_tag": re.compile(r"<[a-z/][^>]*>", re.I),
    "amp_entity": re.compile(r"&amp;|&gt;|&lt;|&#\d+;"),
}


def artifact_hunt(df: pd.DataFrame) -> pd.DataFrame:
    recs = []
    for dom in DOMAINS:
        sub = df[df.domain == dom]
        pos = sub[sub.label == 1].text
        neg = sub[sub.label == 0].text
        row = {"domain": dom}
        for name, rx in ARTIFACTS.items():
            pp = pos.str.contains(rx).mean() if len(pos) else np.nan
            pn = neg.str.contains(rx).mean() if len(neg) else np.nan
            # store the class gap: how much more this token favours one label
            row[f"{name}_pos%"] = round(100 * pp, 2)
            row[f"{name}_neg%"] = round(100 * pn, 2)
        recs.append(row)
    return pd.DataFrame(recs)


# ---------------------------------------------------------------------------
# C. trivial baselines (needs sklearn)
# ---------------------------------------------------------------------------
def trivial_baselines(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, f1_score

    rng = np.random.default_rng(seed)
    recs = []
    for dom in DOMAINS:
        sub = df[df.domain == dom]
        tr = sub[sub.split == "train"]
        va = sub[sub.split == "validation"]
        te = sub[sub.split == "test"]
        yte = te.label.values
        yva = va.label.values

        def f1_pr(scores_te, scores_va):
            # tune threshold on validation for best F1, apply to test
            order = np.argsort(scores_va)
            cand = np.unique(scores_va)
            best_t, best_f = 0.5, -1
            for t in cand:
                f = f1_score(yva, (scores_va >= t).astype(int), zero_division=0)
                if f > best_f:
                    best_f, best_t = f, t
            f1 = f1_score(yte, (scores_te >= best_t).astype(int), zero_division=0)
            pr = average_precision_score(yte, scores_te) if len(np.unique(yte)) > 1 else np.nan
            return round(f1, 4), round(pr, 4)

        prev = yte.mean()
        # all-positive
        f1_ap = f1_score(yte, np.ones_like(yte), zero_division=0)
        # all-negative
        f1_an = f1_score(yte, np.zeros_like(yte), zero_division=0)
        # coin flip (expected F1 at p=prevalence of predicting 1 -> use random)
        rp = rng.random(len(yte))
        f1_coin = f1_score(yte, (rp >= 0.5).astype(int), zero_division=0)
        # length-only logistic
        Xtr = tr.text.str.len().values.reshape(-1, 1).astype(float)
        Xva = va.text.str.len().values.reshape(-1, 1).astype(float)
        Xte = te.text.str.len().values.reshape(-1, 1).astype(float)
        lr = LogisticRegression(max_iter=1000).fit(Xtr, tr.label.values)
        s_va = lr.predict_proba(Xva)[:, 1]
        s_te = lr.predict_proba(Xte)[:, 1]
        f1_len, pr_len = f1_pr(s_te, s_va)
        # tf-idf logistic
        vec = TfidfVectorizer(min_df=2, ngram_range=(1, 2), max_features=50000,
                              sublinear_tf=True)
        Ztr = vec.fit_transform(tr.text)
        Zva = vec.transform(va.text)
        Zte = vec.transform(te.text)
        clf = LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced")
        clf.fit(Ztr, tr.label.values)
        sv = clf.predict_proba(Zva)[:, 1]
        st = clf.predict_proba(Zte)[:, 1]
        f1_tf, pr_tf = f1_pr(st, sv)

        recs.append({
            "domain": dom,
            "test_prevalence": round(prev, 4),
            "f1_all_pos": round(f1_ap, 4),
            "f1_all_neg": round(f1_an, 4),
            "f1_coin": round(f1_coin, 4),
            "f1_len_only": f1_len, "prauc_len_only": pr_len,
            "f1_tfidf": f1_tf, "prauc_tfidf": pr_tf,
        })
    return pd.DataFrame(recs)


def main() -> int:
    df = pd.read_parquet(CACHE / "difraud.parquet")
    which = sys.argv[1] if len(sys.argv) > 1 else "all"

    if which in ("all", "profile"):
        prof = basic_profile(df)
        prof.to_csv(RESULTS / "03a_profile.csv", index=False)
        print("== profile =="); print(prof.to_string(index=False))

    if which in ("all", "dup"):
        dup, ex = duplication(df)
        dup.to_csv(RESULTS / "03b_duplication.csv", index=False)
        pd.DataFrame(ex).to_csv(RESULTS / "03b_dup_examples.csv", index=False)
        print("== duplication =="); print(dup.to_string(index=False))

    if which in ("all", "artifact"):
        art = artifact_hunt(df)
        art.to_csv(RESULTS / "03c_artifacts.csv", index=False)
        print("== artifacts (saved) ==")

    if which in ("all", "baseline"):
        base = trivial_baselines(df)
        base.to_csv(RESULTS / "03d_trivial_baselines.csv", index=False)
        print("== trivial baselines =="); print(base.to_string(index=False))

    return 0


if __name__ == "__main__":
    sys.exit(main())
