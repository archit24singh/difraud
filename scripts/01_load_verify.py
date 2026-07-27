#!/usr/bin/env python3
"""
01_load_verify.py -- Download DIFrauD from the Hugging Face Hub and verify it
against the counts published on the dataset card.

The `difraud/difraud` repo ships a loading script, which modern `datasets`
versions refuse to execute, and the HF dataset viewer is disabled for the same
reason.  We therefore pull the raw JSONL files directly from the hub, which is
also the honest thing to do for an audit: we look at the bytes the authors
actually released, not at whatever a loader would synthesise.

Outputs
-------
cache/difraud.parquet    one row per sample: domain, split, text, label
results/01_verification.csv
results/01_verification.md
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent.parent
CACHE = HERE / "cache"
RESULTS = HERE / "results"
RAW = CACHE / "raw"
for d in (CACHE, RESULTS, RAW):
    d.mkdir(parents=True, exist_ok=True)

REPO = "difraud/difraud"
DOMAINS = [
    "phishing",
    "fake_news",
    "political_statements",
    "product_reviews",
    "job_scams",
    "sms",
    "twitter_rumours",
]
SPLITS = ["train", "test", "validation"]

# ---------------------------------------------------------------------------
# Ground truth as published on the dataset card (https://huggingface.co/
# datasets/difraud/difraud), transcribed 2026-07-27.  `None` where the card is
# silent.
# ---------------------------------------------------------------------------
CARD_TOTALS = {
    # domain: (total, deceptive, non_deceptive)
    "phishing": (15272, 6074, 9198),
    "fake_news": (20456, 8832, 11624),
    "political_statements": (12497, 8042, 4455),
    "product_reviews": (20971, 10492, 10479),
    "job_scams": (14295, 599, 13696),
    "sms": (6574, 1274, 5300),
    "twitter_rumours": (5789, 1969, 3820),
}
CARD_SPLITS = {
    # domain: (train, validation, test); card gives no split sizes for job_scams
    "fake_news": (16364, 2064, 2064),
    "phishing": (12217, 1527, 1528),
    "political_statements": (9997, 1250, 1250),
    "product_reviews": (16776, 2097, 2098),
    "sms": (5259, 657, 658),
    "twitter_rumours": (4631, 579, 579),
    "job_scams": None,
}
CARD_GRAND_TOTAL = (95854, 37282, 58572)


def fetch() -> pd.DataFrame:
    from huggingface_hub import hf_hub_download

    rows = []
    for dom in DOMAINS:
        for split in SPLITS:
            local = RAW / f"{dom}__{split}.jsonl"
            if not local.exists():
                p = hf_hub_download(
                    repo_id=REPO,
                    filename=f"{dom}/{split}.jsonl",
                    repo_type="dataset",
                )
                local.write_bytes(Path(p).read_bytes())
            with local.open(encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    o = json.loads(line)
                    rows.append((dom, split, o["text"], int(o["label"])))
            print(f"  loaded {dom}/{split}", flush=True)
    return pd.DataFrame(rows, columns=["domain", "split", "text", "label"])


def main() -> int:
    pq = CACHE / "difraud.parquet"
    if pq.exists():
        df = pd.read_parquet(pq)
        print(f"reusing cached {pq} ({len(df)} rows)")
    else:
        df = fetch()
        df.to_parquet(pq, index=False)
        print(f"wrote {pq} ({len(df)} rows)")

    recs = []
    for dom in DOMAINS:
        sub = df[df.domain == dom]
        n, pos = len(sub), int(sub.label.sum())
        neg = n - pos
        c_n, c_pos, c_neg = CARD_TOTALS[dom]
        splits = {s: int((sub.split == s).sum()) for s in SPLITS}
        card_sp = CARD_SPLITS[dom]
        rec = {
            "domain": dom,
            "n_observed": n,
            "n_card": c_n,
            "n_delta": n - c_n,
            "pos_observed": pos,
            "pos_card": c_pos,
            "pos_delta": pos - c_pos,
            "neg_observed": neg,
            "neg_card": c_neg,
            "neg_delta": neg - c_neg,
            "prevalence": round(pos / n, 6),
            "train_obs": splits["train"],
            "val_obs": splits["validation"],
            "test_obs": splits["test"],
            "train_card": card_sp[0] if card_sp else None,
            "val_card": card_sp[1] if card_sp else None,
            "test_card": card_sp[2] if card_sp else None,
            "train_frac": round(splits["train"] / n, 4),
            "val_frac": round(splits["validation"] / n, 4),
            "test_frac": round(splits["test"] / n, 4),
        }
        # stratification check: max absolute deviation of per-split prevalence
        # from the domain prevalence
        p = pos / n
        devs = {}
        for s in SPLITS:
            ss = sub[sub.split == s]
            devs[s] = abs(ss.label.mean() - p) if len(ss) else float("nan")
        rec["max_strat_dev"] = round(max(devs.values()), 5)
        recs.append(rec)

    ver = pd.DataFrame(recs)
    ver.to_csv(RESULTS / "01_verification.csv", index=False)

    tot_n, tot_p = len(df), int(df.label.sum())
    lines = [
        "# 01 -- Dataset verification",
        "",
        f"Grand total observed: {tot_n} samples, {tot_p} deceptive, "
        f"{tot_n - tot_p} non-deceptive.",
        f"Card claims: {CARD_GRAND_TOTAL[0]} / {CARD_GRAND_TOTAL[1]} / "
        f"{CARD_GRAND_TOTAL[2]}.",
        f"Delta: {tot_n - CARD_GRAND_TOTAL[0]} / {tot_p - CARD_GRAND_TOTAL[1]} / "
        f"{(tot_n - tot_p) - CARD_GRAND_TOTAL[2]}.",
        "",
        ver.to_markdown(index=False),
        "",
        "## Card-internal arithmetic check",
        "",
    ]
    for dom, sp in CARD_SPLITS.items():
        if sp is None:
            lines.append(f"- `{dom}`: card gives no split sizes.")
            continue
        s = sum(sp)
        flag = "" if s == CARD_TOTALS[dom][0] else "  <-- INCONSISTENT"
        lines.append(
            f"- `{dom}`: card splits sum to {s}, card total is "
            f"{CARD_TOTALS[dom][0]}.{flag}"
        )
    (RESULTS / "01_verification.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:8]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
