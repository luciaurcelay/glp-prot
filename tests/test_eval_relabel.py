"""Eval columns must land on the POOL's channels, decided by the pool's table."""
from __future__ import annotations

import numpy as np
from scipy import sparse

from glp_plm.data.aa_concepts import concept_table
from glp_plm.data.concept_dataset import ConceptSelection
from glp_plm.data.eval_relabel import column_to_output, project_labels

POOL = ["Repeat_WD 1", "Repeat_WD 2", "Domain_SH2", "Domain_Rare", "Region_Foo 7",
        "Domain_any", "Mutagenesis"]
COUNTS = [100, 100, 500, 3, 200, 900, 900]


def _pool():
    table = concept_table(POOL, COUNTS)
    outputs, stored, _ = ConceptSelection().resolve(table)
    return table, outputs, stored


def test_mapping_reproduces_the_selection_on_pool_columns():
    table, outputs, stored = _pool()
    assert set(outputs) == {"Repeat_WD", "Domain_SH2", "Region_Foo 7"}
    m = column_to_output(POOL, table, outputs)
    for name, cols in zip(outputs, stored):
        assert {j for j, n in enumerate(POOL) if m[n] == name} == set(cols)


def test_eval_only_columns():
    table, outputs, _ = _pool()
    m = column_to_output(["Repeat_WD 57", "Repeat_WD", "Region_Foo 8", "Domain_Never seen",
                          "Domain_Rare", "Domain_any", "Mutagenesis"], table, outputs)
    assert m["Repeat_WD 57"] == "Repeat_WD"      # further ordinal of a merged series
    assert m["Repeat_WD"] == "Repeat_WD"         # the channel's own name
    assert m["Region_Foo 8"] is None             # `Foo 7` alone is not a series in the pool
    assert m["Domain_Never seen"] is None
    assert m["Domain_Rare"] is None              # under the pool's threshold, however common in eval
    assert m["Domain_any"] is None and m["Mutagenesis"] is None


def test_project_is_presence_of_the_union():
    names = ["Repeat_WD 1", "Repeat_WD 2", "Domain_SH2", "Domain_Rare"]
    outputs = ["Repeat_WD", "Domain_SH2", "Region_Foo 7"]
    mapping = {"Repeat_WD 1": "Repeat_WD", "Repeat_WD 2": "Repeat_WD",
               "Domain_SH2": "Domain_SH2", "Domain_Rare": None}
    # Instance indices 7 and 9 overlap on row 1: must still come out as 1, not 16.
    M = sparse.csr_matrix(np.array([[7, 0, 0, 5],
                                    [7, 9, 0, 0],
                                    [0, 0, 2, 0]], np.int32))
    L = project_labels(M, names, mapping, outputs)
    assert L.dtype == np.uint8
    assert (L.toarray() == np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0]])).all()
