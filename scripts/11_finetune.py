#!/usr/bin/env python3
"""11_finetune.py -- Scoped high-capacity probe: fine-tune BERT-base under the PU / SSL objectives a..."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "src"))

from difraud_pu import load_corpus, pu
from difraud_pu import finetune as ft
from difraud_pu.paths import RESULTS

OUT = RESULTS / "11_finetune_results.csv"

FOCUS = ["job_scams", "phishing", "sms"]
CS = [0.10, 0.50]
METHODS = ["naive_pn", "nnpu", "nnpu_ssl", "oracle"]
SEEDS = [0, 1]

MODEL = os.environ.get("DIFRAUD_FT_MODEL", ft.DEFAULT_MODEL)
MAXLEN = int(os.environ.get("DIFRAUD_FT_MAXLEN", "256"))
EPOCHS = int(os.environ.get("DIFRAUD_FT_EPOCHS", "3"))
BATCH = int(os.environ.get("DIFRAUD_FT_BATCH", "16"))
DEVICE = os.environ.get("DIFRAUD_FT_DEVICE") or None


def domain_texts(df, dom):
    sub = df[df.domain == dom]
    def part(sp):
        s = sub[sub.split == sp]
        return s.text.tolist(), s.label.to_numpy()
    return part("train"), part("validation"), part("test")


def done_keys():
    if not OUT.exists():
        return set()
    d = pd.read_csv(OUT)
    return set(zip(d.domain, d.c, d.seed, d.method))


def run_cell(df, dom, c, seed):
    (tr_x, tr_y), (va_x, va_y), (te_x, te_y) = domain_texts(df, dom)
    labeled = pu.make_pu(tr_y, c, seed)
    pi = float(tr_y.mean())
    rows = []
    base = dict(domain=dom, c=c, seed=seed, backbone=MODEL, max_len=MAXLEN,
                pi_used=round(pi, 4))
    done = done_keys()
    for method in METHODS:
        if (dom, c, seed, method) in done:
            continue
        t0 = time.time()
        m = ft.train_finetune(tr_x, tr_y, labeled, method, pi, seed,
                              model_name=MODEL, epochs=EPOCHS, batch=BATCH,
                              max_len=MAXLEN, device=DEVICE)
        st = ft.score_texts(m, te_x, max_len=MAXLEN)
        sv = ft.score_texts(m, va_x, max_len=MAXLEN)
        e = pu.evaluate(st, te_y, sv, va_y)
        row = {**base, "method": method, "train_sec": round(time.time() - t0, 1), **e}
        rows.append(row)
        pd.DataFrame([row]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
        print(f"  {dom} c={c} seed={seed} {method}: PR-AUC={e['prauc']} "
              f"F1={e['f1']} ({row['train_sec']}s)", flush=True)
        del m
    return rows


def summary():
    if not OUT.exists():
        print("no results yet"); return
    d = pd.read_csv(OUT)
    g = d.groupby(["domain", "c", "method"]).agg(
        prauc_mean=("prauc", "mean"), prauc_std=("prauc", "std"),
        f1_mean=("f1", "mean")).round(4).reset_index()
    g.to_csv(RESULTS / "11_finetune_summary.csv", index=False)
    print(g.to_string(index=False))
    fz = RESULTS / "09_summary_mean_std.csv"
    if fz.exists():
        f = pd.read_csv(fz)
        print("\nFrozen vs fine-tuned PR-AUC (nnpu_ssl vs naive_pn, per domain/c):")
        for dom in FOCUS:
            for c in CS:
                def get(src, meth):
                    if src == "ft":
                        r = g[(g.domain == dom) & (g.c == c) & (g.method == meth)]
                        return r.prauc_mean.iloc[0] if len(r) else float("nan")
                    r = f[(f.domain == dom) & (f.c == c) & (f.method == meth)]
                    return r.prauc_mean.iloc[0] if len(r) else float("nan")
                print(f"  {dom:10s} c={c}: "
                      f"frozen naive={get('fz','naive_pn'):.3f} nnpu_ssl={get('fz','nnpu_ssl'):.3f} | "
                      f"ft naive={get('ft','naive_pn'):.3f} nnpu_ssl={get('ft','nnpu_ssl'):.3f}")


def _parse_domains(argv):
    """--domains sms or --domains sms,phishing (default: all FOCUS)."""
    for i, a in enumerate(argv):
        if a == "--domains" and i + 1 < len(argv):
            picks = [d.strip() for d in argv[i + 1].split(",") if d.strip()]
            bad = [d for d in picks if d not in FOCUS]
            if bad:
                raise SystemExit(f"unknown domain(s) {bad}; choose from {FOCUS}")
            return picks
    return list(FOCUS)


def main():
    if "--summary" in sys.argv:
        summary(); return 0
    domains = _parse_domains(sys.argv)
    print(f"backbone={MODEL} max_len={MAXLEN} epochs={EPOCHS} batch={BATCH} "
          f"device={ft.get_device(DEVICE)} domains={domains}")
    df = load_corpus()
    todo = [(d, c, s) for d in domains for c in CS for s in SEEDS]
    for (d, c, s) in todo:
        run_cell(df, d, c, s)
    summary()
    print("ALL_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
