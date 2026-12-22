"""Put the repo root and the InterPLM submodule on sys.path.

Imported first by every real script so `python scripts/x.py` works regardless of
cwd / site-machinery quirks (Homebrew's Python ships a sitecustomize that shadows
venv site hooks, and editable .pth handling proved unreliable here).
"""
import pathlib
import sys

_root = pathlib.Path(__file__).resolve().parent.parent
# scripts/plots too, so analysis scripts can import the plot modules (and vice
# versa: plots import analysis modules from scripts/, which `python scripts/plots/x.py`
# would not put on sys.path by itself).
for _p in (_root, _root / "InterPLM", _root / "scripts", _root / "scripts" / "plots"):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)
