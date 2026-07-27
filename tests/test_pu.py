"""Unit tests for the PU library -- fast, no dataset required."""
import numpy as np
import pytest

from difraud_pu import pu


def test_make_pu_scar():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    lab = pu.make_pu(y, c=0.5, seed=0)
    # only positives may be labeled
    assert set(np.unique(y[lab])) <= {1}
    # roughly c fraction of positives labeled (>=1 guaranteed)
    assert 1 <= lab.sum() <= (y == 1).sum()


def test_make_pu_reproducible():
    y = (np.arange(200) % 3 == 0).astype(int)
    a = pu.make_pu(y, 0.3, seed=7)
    b = pu.make_pu(y, 0.3, seed=7)
    assert np.array_equal(a, b)


def test_best_f1_threshold_perfect_separation():
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    y = np.array([0, 0, 1, 1])
    t = pu._best_f1_threshold(scores, y)
    pred = (scores >= t).astype(int)
    assert np.array_equal(pred, y)


def test_nnpu_loss_nonneg_correction():
    import torch
    g_p = torch.randn(16)
    g_u = torch.randn(64)
    loss = pu.nnpu_loss(g_p, g_u, pi=0.3)
    assert torch.isfinite(loss)


def test_train_nnpu_learns_on_toy():
    # two Gaussian blobs; positives around +1, negatives around -1
    rng = np.random.default_rng(0)
    n = 400
    Xpos = rng.normal(1.0, 0.5, size=(n, 8)).astype(np.float32)
    Xneg = rng.normal(-1.0, 0.5, size=(n, 8)).astype(np.float32)
    X = np.vstack([Xpos, Xneg])
    y = np.array([1] * n + [0] * n)
    labeled = pu.make_pu(y, c=0.3, seed=0)
    model = pu.train_nnpu(X, labeled, pi=0.5, seed=0, epochs=15)
    s = pu._proba(model, X)
    # positives should score higher on average than negatives
    assert s[:n].mean() > s[n:].mean()


def test_evaluate_keys():
    rng = np.random.default_rng(1)
    st = rng.random(100); sv = rng.random(100)
    yt = (st > 0.5).astype(int); yv = (sv > 0.5).astype(int)
    m = pu.evaluate(st, yt, sv, yv)
    assert set(m) == {"prauc", "f1", "recall_at_fpr10", "threshold"}
