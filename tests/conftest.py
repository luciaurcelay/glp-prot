"""Make the repo root importable so `import glp_plm` works without installation."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# scripts/ too: the phase CLIs `import _bootstrap` as a top-level module (README.md —
# they are run as scripts, not as a package), so importing one from a test needs the
# same path it would have had on the command line.
for _p in (ROOT, ROOT / "InterPLM", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
