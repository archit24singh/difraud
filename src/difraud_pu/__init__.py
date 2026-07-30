"""difraud_pu -- Quality analysis and a Positive-Unlabeled / semi-supervised deception detector for..."""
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
