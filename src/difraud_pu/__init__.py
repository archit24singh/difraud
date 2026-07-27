"""
difraud_pu -- Quality analysis and a Positive-Unlabeled / semi-supervised
deception detector for the DIFrauD benchmark.

Public API re-exports the reusable pieces so a notebook can do:

    from difraud_pu import load_corpus, load_embeddings, pu
    df = load_corpus()
    E = load_embeddings()
    labeled = pu.make_pu(y_train, c=0.1, seed=0)
    model = pu.train_nnpu(X_train, labeled, pi=0.1, seed=0, ssl=True)
    metrics = pu.evaluate(scores_te, y_te, scores_va, y_va)
"""
from . import pu
from .data import load_corpus, load_embeddings, domain_split
from .paths import ROOT, CACHE, RESULTS, FIGS

__all__ = [
    "pu",
    "load_corpus",
    "load_embeddings",
    "domain_split",
    "ROOT",
    "CACHE",
    "RESULTS",
    "FIGS",
]

__version__ = "1.0.0"
