"""Project path resolution.

The repository root is located by walking up from this file until a directory
containing ``pyproject.toml`` is found; an explicit override is available via
the ``DIFRAUD_ROOT`` environment variable (useful in notebooks running from an
arbitrary working directory).
"""
from __future__ import annotations

import os
from pathlib import Path


def _find_root() -> Path:
    env = os.environ.get("DIFRAUD_ROOT")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    # fallback: two levels up from src/difraud_pu/
    return here.parents[2]


ROOT = _find_root()
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
FIGS = ROOT / "figs"

for _d in (CACHE, RESULTS, FIGS):
    _d.mkdir(parents=True, exist_ok=True)
