"""`import _bootstrap` from scripts/plots/ runs scripts/_bootstrap.py, the real one.

`python scripts/plots/x.py` puts scripts/plots/ (not scripts/) first on sys.path, so the
plots' `import _bootstrap` lands here; this forwards to the shared bootstrap, which puts
the repo root, InterPLM, scripts/ and scripts/plots/ on sys.path.
"""
import runpy
import pathlib

runpy.run_path(str(pathlib.Path(__file__).resolve().parent.parent / "_bootstrap.py"))
