#!/usr/bin/env python3
"""
pu_lib.py -- Positive-Unlabeled + semi-supervised deception detection on frozen
MiniLM embeddings.

Methods
-------
* naive_pn   : treat all Unlabeled as Negative, train a standard classifier
               (the standard PU strawman).
* elkan_noto : classic two-step PU (Elkan & Noto 2008).  Train the
               "nontraditional" classifier g(x)=p(labeled|x); calibrate by
               c = mean_{x in val-positives} g(x); recover p(y=1|x)=g(x)/c.
* nnpu       : non-negative PU risk estimator (Kiryo et al. 2017) with a
               logistic surrogate, minibatch non-negative correction.
* nnpu_ssl   : nnPU + semi-supervised regularisation on U --
                 (i) R-Drop dropout-consistency, and
                 (ii) class-balanced confidence pseudo-labelling.

Class prior pi can be supplied (oracle) or estimated (Elkan-Noto c-estimator).

All models are small MLP heads over the 384-dim frozen embeddings, so an entire
(method x seed) run is a few CPU-seconds.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_curve


# ---------------------------------------------------------------------------
# PU construction (SCAR): keep fraction c of positives as labeled P.
# ---------------------------------------------------------------------------
def make_pu(y: np.ndarray, c: float, seed: int) -> np.ndarray:
    """Return boolean array `labeled`: True where sample is a labeled positive.
    SCAR = Selected Completely At Random: each positive is labeled i.i.d. w.p. c.
    """
    rng = np.random.default_rng(seed)
    labeled = np.zeros(len(y), dtype=bool)
    pos = np.where(y == 1)[0]
    k = max(1, int(round(c * len(pos))))
    chosen = rng.choice(pos, size=k, replace=False)
    labeled[chosen] = True
    return labeled


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, d_in: int = 384, hidden: int = 256, p: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(p),
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(p),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class LinearHead(nn.Module):
    def __init__(self, d_in: int = 384):
        super().__init__()
        self.w = nn.Linear(d_in, 1)

    def forward(self, x):
        return self.w(x).squeeze(-1)


def _set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# losses
# ---------------------------------------------------------------------------
def _logistic(pos_logits):
    # surrogate loss l(g, +1) = softplus(-g); l(g,-1) = softplus(g)
    return pos_logits


def nnpu_loss(g_p, g_u, pi, beta=0.0, gamma=1.0):
    """Kiryo et al. (2017) non-negative PU risk with logistic surrogate."""
    # risk of positives labeled positive / negative
    r_p_pos = F.softplus(-g_p).mean() if len(g_p) else torch.tensor(0.0)
    r_p_neg = F.softplus(g_p).mean() if len(g_p) else torch.tensor(0.0)
    r_u_neg = F.softplus(g_u).mean() if len(g_u) else torch.tensor(0.0)
    pos_risk = pi * r_p_pos
    neg_risk = r_u_neg - pi * r_p_neg
    if neg_risk.item() >= -beta:
        return pos_risk + neg_risk
    # non-negative correction: gradient ascent on the negative part
    return gamma * (-neg_risk)


# ---------------------------------------------------------------------------
# trainers
# ---------------------------------------------------------------------------
def _train_loop(model, opt, batches, loss_fn, epochs):
    model.train()
    for _ in range(epochs):
        for batch in batches():
            opt.zero_grad()
            loss = loss_fn(model, batch)
            loss.backward()
            opt.step()


def _proba(model, X):
    model.eval()
    with torch.inference_mode():
        return torch.sigmoid(model(torch.from_numpy(X))).numpy()


def train_nnpu(Xtr, labeled, pi, seed, epochs=40, ssl=False,
               lam_cons=1.0, lam_pl=0.5, pl_hi=0.8, pl_lo=0.2, warmup=None,
               bs_u=1024):
    _set_seed(seed)
    if warmup is None:
        warmup = max(3, epochs // 3)
    model = MLP(d_in=Xtr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    Xp = torch.from_numpy(Xtr[labeled])
    Xu = torch.from_numpy(Xtr[~labeled])
    n_u = len(Xu)
    bs_u = min(bs_u, n_u)
    rng = np.random.default_rng(seed)

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n_u)
        for s in range(0, n_u, bs_u):
            ui = perm[s : s + bs_u]
            xu = Xu[ui]
            opt.zero_grad()
            # cap the positive forward per step for speed on large P sets
            if len(Xp) > 4096:
                pi_idx = rng.choice(len(Xp), 4096, replace=False)
                g_p = model(Xp[pi_idx])
            else:
                g_p = model(Xp)
            g_u = model(xu)
            loss = nnpu_loss(g_p, g_u, pi)
            if ssl and ep >= warmup:
                # (i) R-Drop consistency: two dropout passes on U
                g_u2 = model(xu)
                p1, p2 = torch.sigmoid(g_u), torch.sigmoid(g_u2)
                cons = ((p1 - p2) ** 2).mean()
                # (ii) class-balanced confidence pseudo-labelling
                with torch.no_grad():
                    pu = torch.sigmoid(model(xu))
                hi = pu >= pl_hi
                lo = pu <= pl_lo
                pl = torch.tensor(0.0)
                if hi.any():
                    pl = pl + F.binary_cross_entropy_with_logits(
                        g_u[hi], torch.ones(int(hi.sum())))
                if lo.any():
                    pl = pl + F.binary_cross_entropy_with_logits(
                        g_u[lo], torch.zeros(int(lo.sum())))
                loss = loss + lam_cons * cons + lam_pl * pl
            loss.backward()
            opt.step()
    return model


def train_naive_pn(Xtr, labeled, seed, epochs=40, bs=2048):
    """Treat unlabeled as negative -> standard weighted BCE."""
    _set_seed(seed)
    model = MLP(d_in=Xtr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    y = torch.from_numpy(labeled.astype(np.float32))
    X = torch.from_numpy(Xtr)
    # class weight: positives are rare
    pos_w = torch.tensor(max(1.0, (len(y) - y.sum()) / max(1.0, y.sum().item())))
    n = len(X)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, bs):
            i = perm[s : s + bs]
            opt.zero_grad()
            g = model(X[i])
            loss = F.binary_cross_entropy_with_logits(g, y[i], pos_weight=pos_w)
            loss.backward(); opt.step()
    return model


def train_oracle(Xtr, ytr, seed, epochs=40, bs=2048):
    """Fully supervised upper bound using TRUE labels."""
    _set_seed(seed)
    model = MLP(d_in=Xtr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    y = torch.from_numpy(ytr.astype(np.float32)); X = torch.from_numpy(Xtr)
    pos_w = torch.tensor(max(1.0, (len(y) - y.sum()) / max(1.0, y.sum().item())))
    n = len(X)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, bs):
            i = perm[s : s + bs]
            opt.zero_grad()
            g = model(X[i])
            loss = F.binary_cross_entropy_with_logits(g, y[i], pos_weight=pos_w)
            loss.backward(); opt.step()
    return model


def elkan_noto(Xtr, labeled, Xval, val_labeled_pos_mask, seed):
    """Classic two-step PU. Returns a scorer that maps X -> p(y=1|x)."""
    from sklearn.linear_model import LogisticRegression
    g = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
    g.fit(Xtr, labeled.astype(int))
    # c = E[g(x) | x is a labeled positive], estimated on validation positives
    if val_labeled_pos_mask.any():
        c = float(g.predict_proba(Xval[val_labeled_pos_mask])[:, 1].mean())
    else:
        c = float(g.predict_proba(Xtr[labeled])[:, 1].mean())
    c = max(c, 1e-3)
    return g, c


def estimate_prior_en(Xtr, labeled, seed):
    """Elkan-Noto c-estimator -> class-prior estimate pi_hat.
    p(s=1) = c * pi  =>  pi = p(s=1)/c, with p(s=1) = |P|/N.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(Xtr))
    tr, va = train_test_split(idx, test_size=0.3, random_state=seed,
                              stratify=labeled)
    g = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
    g.fit(Xtr[tr], labeled[tr].astype(int))
    vp = va[labeled[va]]
    if len(vp) == 0:
        vp = tr[labeled[tr]]
    c = float(g.predict_proba(Xtr[vp])[:, 1].mean())
    c = max(c, 1e-3)
    p_s = labeled.mean()
    pi_hat = min(0.99, max(0.01, p_s / c))
    return pi_hat


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------
def _best_f1_threshold(scores, y):
    """Threshold on `scores` maximising F1 wrt binary labels y, vectorised."""
    y = np.asarray(y)
    order = np.argsort(-scores, kind="mergesort")   # descending
    s_sorted = scores[order]
    y_sorted = y[order]
    P = y.sum()
    if P == 0:
        return float(scores.max() + 1)              # predict all negative
    tp = np.cumsum(y_sorted)                         # predicting top-k as positive
    fp = np.cumsum(1 - y_sorted)
    k = np.arange(1, len(y) + 1)
    precision = tp / k
    recall = tp / P
    f1 = np.where((precision + recall) > 0,
                  2 * precision * recall / (precision + recall + 1e-12), 0.0)
    best = int(f1.argmax())
    return float(s_sorted[best])


def evaluate(scores_te, y_te, scores_va, y_va, fpr_target=0.10):
    """PR-AUC (threshold-free), F1 at val-tuned threshold, recall@FPR."""
    prauc = average_precision_score(y_te, scores_te) if len(np.unique(y_te)) > 1 else float("nan")
    # tune F1 threshold on validation TRUE labels (documented oracle threshold).
    # Vectorised: sort by score once, sweep all thresholds in O(n log n).
    best_t = _best_f1_threshold(scores_va, y_va)
    f1 = f1_score(y_te, (scores_te >= best_t).astype(int), zero_division=0)
    # recall at fixed FPR on test
    rec_at = float("nan")
    if len(np.unique(y_te)) > 1:
        fpr, tpr, _ = roc_curve(y_te, scores_te)
        ok = fpr <= fpr_target
        rec_at = float(tpr[ok].max()) if ok.any() else 0.0
    return {"prauc": round(prauc, 4), "f1": round(f1, 4),
            "recall_at_fpr10": round(rec_at, 4), "threshold": round(float(best_t), 4)}
