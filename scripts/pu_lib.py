"""Compatibility shim.

The numbered pipeline scripts historically did ``import pu_lib``.  The library
now lives in the installable package at ``difraud_pu.pu``; this shim keeps the
standalone scripts runnable from a checkout without installing the package by
adding ``src/`` to the path and re-exporting everything.
"""
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from difraud_pu.pu import *  # noqa: F401,F403,E402
from difraud_pu.pu import (  # noqa: E402
    make_pu, MLP, LinearHead, nnpu_loss, train_nnpu, train_naive_pn,
    train_oracle, elkan_noto, estimate_prior_en, evaluate, _proba,
    _best_f1_threshold,
)
