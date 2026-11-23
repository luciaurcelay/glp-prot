"""The Luo et al. Table 5 port: orientation and the concept checks on top proteins."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location(
    "maxex", Path(__file__).resolve().parents[1] / "scripts" / "autointerp_max_examples.py")
maxex = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(maxex)


def _corpus():
    # three proteins of length 4; only protein 1 carries the concept, at residue 2
    spans = pd.DataFrame({"start": [0, 4, 8], "end": [4, 8, 12],
                          "sequence": ["AAAA", "CCKC", "GGGG"]})
    meta = pd.DataFrame({"Entry": ["P0", "P1", "P2"]})
    y = np.zeros(12, dtype=bool)
    y[6] = True
    return spans, meta, y


def test_orientation_recovers_a_negative_tail_unit():
    spans, meta, y = _corpus()
    v = np.zeros(12, dtype=np.float32)
    v[6] = -5.0          # the concept lives in the negative tail
    v[0] = 1.0           # an unrelated positive max elsewhere
    assert maxex.orientation(v, y) == -1
    kw = dict(spans=spans, meta=meta, sd=np.zeros(12), n_top=1, n_res_top=2, window=3)
    raw = maxex.top_proteins(v, y, **kw)
    assert raw[0]["accession"] == "P0" and not raw[0]["carries_concept"]
    oriented = maxex.top_proteins(-v, y, **kw)
    t = oriented[0]
    assert t["accession"] == "P1" and t["carries_concept"] and t["peak_on_concept"]
    assert t["peak_position_1idx"] == 3 and t["peak_residue"] == "K"
    assert t["top_residues_on_concept"] == 1


def test_orientation_defaults_positive_without_contrast():
    v = np.arange(5, dtype=np.float32)
    assert maxex.orientation(v, np.zeros(5, dtype=bool)) == 1
    assert maxex.orientation(v, np.ones(5, dtype=bool)) == 1
