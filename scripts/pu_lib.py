"""Compatibility shim."""
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from difraud_pu.pu import *
from difraud_pu.pu import (
    make_pu, MLP, LinearHead, nnpu_loss, train_nnpu, train_naive_pn,
    train_oracle, elkan_noto, estimate_prior_en, evaluate, _proba,
    _best_f1_threshold,
)
