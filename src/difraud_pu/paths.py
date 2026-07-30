"""Project path resolution."""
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
    return here.parents[2]


ROOT = _find_root()
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
FIGS = ROOT / "figs"

for _d in (CACHE, RESULTS, FIGS):
    _d.mkdir(parents=True, exist_ok=True)
