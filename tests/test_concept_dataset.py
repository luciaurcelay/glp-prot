"""Load-time concept selection (`ConceptSelection`, `concept_table`) and the residue
dataset over a tiny synthetic pool laid out like the real one."""
from __future__ import annotations

import gzip
import json

import numpy as np
import pytest
import torch
from scipy import sparse

from glp_plm.data.aa_concepts import _subtype, concept_table
from glp_plm.data.concept_dataset import (ConceptSelection, PoolConceptDataset,
                                          protein_split)


@pytest.mark.parametrize("note,expected", [
    ("Helical", "Helical"),
    ("Helical; Pore-forming", "Helical"),                 # first token, as InterPLM
    ("Pore-forming; Name=Segment H5", "Pore-forming"),
    ("Note=Loop between two helices", "Loop between two helices"),
    ("Name=B/M2", None),
    ("Phosphoserine; by PKA", "Phosphoserine"),
])
def test_subtype(note, expected):
    assert _subtype(note) == expected


def _groups(names):
    return {r["name"]: r["group"] for r in concept_table(names, [1] * len(names))}


def test_ordinals_merge_only_spaced_series():
    g = _groups(["Repeat_WD 1", "Repeat_WD 2", "Repeat_WD", "Domain_SH2", "Domain_SH3",
                 "Region_G1", "Region_G2", "Domain_Glutamine amidotransferase type-1",
                 "Domain_Glutamine amidotransferase type-2", "Repeat_1", "Repeat_2",
                 "Region_Foo 7", "Motif_Bar 2", "Motif_Bar 3"])
    assert g["Repeat_WD 1"] == g["Repeat_WD 2"] == g["Repeat_WD"] == "Repeat_WD"
    for k in ["Domain_SH2", "Domain_SH3", "Region_G1", "Region_G2", "Repeat_1",
              "Domain_Glutamine amidotransferase type-1", "Region_Foo 7",
              "Motif_Bar 2"]:                              # no ordinal 1 -> not a series
        assert g[k] == k


def test_unknown_family_is_an_error():
    with pytest.raises(ValueError):
        concept_table(["Nonsense_x"], [1])


def test_selection_order_of_operations():
    names = ["Repeat_WD 1", "Repeat_WD 2", "Repeat_any", "Chain", "Helix", "Domain_SH2"]
    table = concept_table(names, [60, 60, 500, 900, 300, 99])
    out, cols, inst = ConceptSelection().resolve(table)
    assert out == ["Helix", "Repeat_WD"]                   # merged 120 passes, SH2 99 not
    assert cols[1] == [0, 1] and inst == [300, 120]
    out, *_ = ConceptSelection(merge_ordinals=False).resolve(table)
    assert out == ["Helix"]
    out, *_ = ConceptSelection(include_any=True, include_provenance=True).resolve(table)
    assert out == ["Chain", "Repeat_any", "Helix", "Repeat_WD"]
    out, *_ = ConceptSelection(families=["Repeat"], exclude=["Repeat_WD"]).resolve(table)
    assert out == []
    out, *_ = ConceptSelection(concepts=["Domain_SH2"]).resolve(table)
    assert out == ["Domain_SH2"]


@pytest.fixture
def pool(tmp_path):
    """3 proteins, 10 residues, d=4; index rows deliberately not in offset order."""
    seqs = {"P1": "ACDE", "P2": "FGH", "P3": "KLM"}
    offs = {"P1": 0, "P2": 4, "P3": 7}
    m = tmp_path / "esm2_t6_8M"
    (m / "layer_4").mkdir(parents=True)
    (m / "index.tsv").write_text("accession\toffset\tlength\n" + "".join(
        f"{a}\t{offs[a]}\t{len(seqs[a])}\n" for a in ["P3", "P1", "P2"]))
    acts = np.arange(40, dtype=np.float16).reshape(10, 4)
    mm = np.memmap(m / "layer_4" / "activations.dat", dtype="float16", mode="w+",
                   shape=acts.shape)
    mm[:] = acts
    mm.flush()
    (m / "layer_4" / "meta.json").write_text(json.dumps({"n": 10, "d": 4, "dtype": "float16"}))
    torch.save({"mean": torch.zeros(4), "var": torch.ones(4)},
               m / "layer_4" / "rep_statistics.pt")
    c = tmp_path / "concepts"
    c.mkdir()
    names = ["Repeat_WD 1", "Repeat_WD 2", "Helix", "Chain"]
    # residue 1: WD1 (instance index 3, must become presence 1); residue 2: WD1+WD2
    # overlap (must OR to 1, not sum to 2); residue 8: Helix; Chain everywhere.
    dense = np.zeros((10, 4), np.int32)
    dense[1, 0], dense[2, 0], dense[2, 1], dense[8, 2] = 3, 1, 1, 1
    dense[:, 3] = 1
    sparse.save_npz(c / "aa_concepts.npz", sparse.csr_matrix(dense))
    (c / "columns.txt").write_text("\n".join(names) + "\n")
    (c / "concept_counts.tsv").write_text(
        "concept\tn_residues\tn_instances\tn_proteins\n"
        "Repeat_WD 1\t2\t60\t1\nRepeat_WD 2\t1\t60\t1\nHelix\t1\t200\t1\nChain\t10\t3\t3\n")
    with gzip.open(tmp_path / "pool.tsv.gz", "wt") as f:
        f.write("Entry\tSequence\n" + "".join(f"{a}\t{s}\n" for a, s in seqs.items()))
    return tmp_path


def test_dataset_rows_labels_tokens(pool):
    ds = PoolConceptDataset(pool, layers=4, return_tokens=True)
    assert ds.concepts == ["Helix", "Repeat_WD"] and len(ds) == 10
    b = ds.__getitems__([2, 1, 8, 5])                     # unsorted on purpose
    assert torch.equal(b["row"], torch.tensor([2, 1, 8, 5]))
    assert torch.equal(b["act"][:, 0], torch.tensor([8., 4., 32., 20.]))
    assert b["labels"].tolist() == [[0, 1], [0, 1], [1, 0], [0, 0]]
    assert b["pos"].tolist() == [2, 1, 1, 1] and b["protein"].tolist() == [0, 0, 2, 1]
    assert "".join("ACDEFGHIKLMNPQRSTVWYXBZUO"[t] for t in b["token"]) == "DCLG"
    item = ds[8]
    assert item["act"].shape == (4,) and item["labels"].tolist() == [1, 0]


def test_dataset_multi_layer_and_split(pool):
    ds = PoolConceptDataset(pool, layers=[4, 4], standardize=True, preload=True)
    assert ds[0]["act"].shape == (2, 4)
    tr = PoolConceptDataset(pool, split="train", val_fraction=0.5, seed=1)
    va = PoolConceptDataset(pool, split="val", val_fraction=0.5, seed=1)
    assert len(tr) + len(va) == 10 and not set(tr.rows) & set(va.rows)


def test_protein_split_is_stable():
    a = protein_split(["X", "Y", "Z"] * 100, 0.3, seed=0)
    assert np.array_equal(a, protein_split(["X", "Y", "Z"] * 100, 0.3, seed=0))
    big = protein_split([f"P{i}" for i in range(20000)], 0.1)
    assert abs(big.mean() - 0.1) < 0.01
