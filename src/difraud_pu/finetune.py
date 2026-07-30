"""finetune.py -- High-capacity probe: end-to-end fine-tuning of BERT-base under the same PU / semi-..."""
from __future__ import annotations

import os

import numpy as np

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from . import pu

DEFAULT_MODEL = "bert-base-uncased"


def get_device(prefer: str | None = None):
    import torch
    if prefer:
        return torch.device(prefer)
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class BertPU:
    """BERT encoder + mean-pooling + dropout + single-logit head."""

    def __init__(self, model_name=DEFAULT_MODEL, dropout=0.1, device=None):
        import torch
        import torch.nn as nn
        from transformers import AutoModel, AutoTokenizer

        self.device = device or get_device()
        try:
            self.tok = AutoTokenizer.from_pretrained(model_name)
        except Exception:
            self.tok = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        self.bert = AutoModel.from_pretrained(model_name)
        h = self.bert.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(h, 1)
        self.bert.to(self.device)
        self.drop.to(self.device)
        self.head.to(self.device)

    def parameters(self):
        import itertools
        return itertools.chain(self.bert.parameters(), self.head.parameters())

    def train(self):
        self.bert.train(); self.drop.train(); self.head.train()

    def eval(self):
        self.bert.eval(); self.drop.eval(); self.head.eval()

    def logits(self, input_ids, attention_mask):
        import torch
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return self.head(self.drop(pooled)).squeeze(-1)


def _tokenize(tok, texts, max_len):
    enc = tok(list(texts), padding=True, truncation=True, max_length=max_len,
              return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"]


def score_texts(m: BertPU, texts, batch=32, max_len=256) -> np.ndarray:
    import torch
    m.eval()
    ids, att = _tokenize(m.tok, texts, max_len)
    out = np.empty(len(texts), dtype=np.float32)
    with torch.inference_mode():
        for s in range(0, len(texts), batch):
            bi = ids[s : s + batch].to(m.device)
            ba = att[s : s + batch].to(m.device)
            out[s : s + batch] = torch.sigmoid(m.logits(bi, ba)).float().cpu().numpy()
    return out


def _set_seed(seed):
    import torch
    np.random.seed(seed); torch.manual_seed(seed)


def train_finetune(texts_tr, y_tr, labeled, method, pi, seed,
                   model_name=DEFAULT_MODEL, epochs=3, lr=2e-5, batch=16,
                   max_len=256, device=None, lam_cons=1.0, lam_pl=0.5,
                   pl_hi=0.8, pl_lo=0.2, warmup_frac=0.34):
    """Fine-tune BERT-base under one objective."""
    import torch
    import torch.nn.functional as F

    _set_seed(seed)
    m = BertPU(model_name=model_name, device=device)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2)
    ids, att = _tokenize(m.tok, texts_tr, max_len)
    n = len(texts_tr)
    rng = np.random.default_rng(seed)
    dev = m.device

    def batch_logits(idx):
        return m.logits(ids[idx].to(dev), att[idx].to(dev))

    if method in ("naive_pn", "oracle"):
        target = (labeled.astype(np.float32) if method == "naive_pn"
                  else y_tr.astype(np.float32))
        y = torch.from_numpy(target)
        pos = max(1.0, float((y == 0).sum()) / max(1.0, float((y == 1).sum())))
        pos_w = torch.tensor(pos, device=dev)
        for _ in range(epochs):
            m.train()
            perm = rng.permutation(n)
            for s in range(0, n, batch):
                bidx = perm[s : s + batch]
                opt.zero_grad()
                g = batch_logits(bidx)
                loss = F.binary_cross_entropy_with_logits(
                    g, y[bidx].to(dev), pos_weight=pos_w)
                loss.backward(); opt.step()
        return m

    p_idx = np.where(labeled)[0]
    u_idx = np.where(~labeled)[0]
    warmup = int(round(warmup_frac * epochs))
    for ep in range(epochs):
        m.train()
        perm = rng.permutation(len(u_idx))
        for s in range(0, len(u_idx), batch):
            ubatch = u_idx[perm[s : s + batch]]
            pbatch = rng.choice(p_idx, size=min(batch, len(p_idx)), replace=False)
            opt.zero_grad()
            g_p = batch_logits(pbatch)
            g_u = batch_logits(ubatch)
            loss = pu.nnpu_loss(g_p, g_u, pi)
            if method == "nnpu_ssl" and ep >= warmup:
                g_u2 = batch_logits(ubatch)
                cons = ((torch.sigmoid(g_u) - torch.sigmoid(g_u2)) ** 2).mean()
                with torch.no_grad():
                    conf = torch.sigmoid(g_u)
                hi = conf >= pl_hi
                lo = conf <= pl_lo
                pl = torch.zeros((), device=dev)
                if hi.any():
                    pl = pl + F.binary_cross_entropy_with_logits(
                        g_u[hi], torch.ones(int(hi.sum()), device=dev))
                if lo.any():
                    pl = pl + F.binary_cross_entropy_with_logits(
                        g_u[lo], torch.zeros(int(lo.sum()), device=dev))
                loss = loss + lam_cons * cons + lam_pl * pl
            loss.backward(); opt.step()
    return m
