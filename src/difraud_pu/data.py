"""Data access helpers for DIFrauD.

``load_corpus`` prefers the cached parquet (fast, offline).  If it is missing it
downloads the raw per-domain JSONL files straight from the Hugging Face Hub --
the ``difraud/difraud`` repo ships a loading script that current ``datasets``
refuses to execute and whose viewer is disabled, so we read the released bytes
directly.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import CACHE

REPO = "difraud/difraud"
DOMAINS = [
    "phishing", "fake_news", "political_statements", "product_reviews",
    "job_scams", "sms", "twitter_rumours",
]
SPLITS = ["train", "test", "validation"]


def _download() -> pd.DataFrame:
    from huggingface_hub import hf_hub_download

    raw = CACHE / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    rows = []
    for dom in DOMAINS:
        for split in SPLITS:
            local = raw / f"{dom}__{split}.jsonl"
            if not local.exists():
                p = hf_hub_download(repo_id=REPO,
                                    filename=f"{dom}/{split}.jsonl",
                                    repo_type="dataset")
                local.write_bytes(Path(p).read_bytes())
            with local.open(encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        o = json.loads(line)
                        rows.append((dom, split, o["text"], int(o["label"])))
    return pd.DataFrame(rows, columns=["domain", "split", "text", "label"])


def load_corpus(force_download: bool = False) -> pd.DataFrame:
    """Return the whole corpus as a DataFrame [domain, split, text, label]."""
    pq = CACHE / "difraud.parquet"
    if pq.exists() and not force_download:
        return pd.read_parquet(pq)
    df = _download()
    df.to_parquet(pq, index=False)
    return df


def load_embeddings() -> np.ndarray:
    """Return the frozen MiniLM embedding matrix (N, 384), float32, L2-normed.

    Raises a helpful error if the cache is absent (run scripts/02_encode.py).
    """
    f = CACHE / "embeddings.npy"
    if not f.exists():
        raise FileNotFoundError(
            f"{f} not found. Generate it with `python scripts/02_encode.py` "
            "(resumable) or difraud_pu.encode.build_embeddings()."
        )
    return np.load(f).astype(np.float32)


def domain_split(df: pd.DataFrame, E: np.ndarray, domain: str):
    """Return ((Xtr,ytr),(Xva,yva),(Xte,yte)) for a domain, or 'pooled'."""
    df = df.reset_index(drop=True)
    m = np.ones(len(df), bool) if domain == "pooled" else (df.domain == domain).to_numpy()
    sub = df[m]; Es = E[m]
    out = []
    for sp in ("train", "validation", "test"):
        s = (sub.split == sp).to_numpy()
        out.append((Es[s], sub.label.to_numpy()[s]))
    return tuple(out)
