"""`glp_plm.data.aa_concepts` must agree with InterPLM wherever InterPLM is correct.

We re-implement the per-residue expansion (see that module's docstring for the four
reasons), so this pins the parts that are NOT meant to change: note-based categorical
families, the binary families, and the location grammar. Subtype columns for a
note-based family must come out residue-for-residue identical to
`parsing_utils.process_categorical_feature`.

Skips cleanly when the Swiss-Prot pool TSV isn't on this machine.
"""
from __future__ import annotations

import csv
import gzip
import os
from pathlib import Path

import pytest

csv.field_size_limit(10 ** 9)

POOL = Path(os.environ.get("GLP_DATA_ROOT", "/gpfs/scratch/bsc70/bsc070332/glp-prot-data")) \
    / "swissprot" / "pool" / "pool.tsv.gz"
N_PROTEINS = 300

# (TSV column, InterPLM tag) for families InterPLM already parses correctly.
NOTE_FAMILIES = [
    ("Domain [FT]", "DOMAIN", "Domain"),
    ("Region", "REGION", "Region"),
    ("Motif", "MOTIF", "Motif"),
    ("Modified residue", "MOD_RES", "Modified residue"),
    ("Glycosylation", "CARBOHYD", "Glycosylation"),
    ("Compositional bias", "COMPBIAS", "Compositional bias"),
]
BINARY_FAMILIES = [("Helix", "HELIX"), ("Turn", "TURN"), ("Beta strand", "STRAND")]


@pytest.fixture(scope="module")
def proteins():
    if not POOL.exists():
        pytest.skip(f"{POOL} not present")
    rows = []
    with gzip.open(POOL, "rt") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            rows.append(row)
            if len(rows) >= N_PROTEINS:
                break
    return rows


@pytest.fixture(scope="module")
def interplm():
    return pytest.importorskip(
        "interplm.analysis.concepts.parsing_utils",
        reason="InterPLM submodule not initialised",
    )


def test_categorical_subtypes_match_interplm(proteins, interplm):
    """Per-residue positives per subtype, ours vs InterPLM, on note-based families."""
    import re

    from glp_plm.data.aa_concepts import expand_protein, flatten

    compared = 0
    for row in proteins:
        seq_len = len(row["Sequence"])
        ours = flatten(expand_protein(row, seq_len))
        for tsv_col, tag, name in NOTE_FAMILIES:
            cell = row.get(tsv_col)
            if not cell:
                continue
            options = sorted({m.split(";")[0].strip()
                              for m in re.findall(r'/note="([^"]+)"', cell)})
            if not options:
                continue
            theirs_lists, _ = interplm.process_categorical_feature(
                cell, tag, options + ["any"], seq_len,
                {c: 1 for c in options + ["any"]},
            )
            for option, flags in zip(options + ["any"], theirs_lists):
                theirs = {i for i, v in enumerate(flags) if v}
                mine = set(ours.get(f"{name}_{option}", []))
                assert mine == theirs, (row["Entry"], f"{name}_{option}",
                                        sorted(mine ^ theirs)[:10])
                compared += 1
    assert compared > 50, f"only {compared} subtype columns compared — fixture too thin"


def test_binary_families_match_interplm(proteins, interplm):
    from glp_plm.data.aa_concepts import expand_protein, flatten

    compared = 0
    for row in proteins:
        seq_len = len(row["Sequence"])
        ours = flatten(expand_protein(row, seq_len))
        for tsv_col, tag in BINARY_FAMILIES:
            cell = row.get(tsv_col)
            if not cell:
                continue
            flags, _ = interplm.process_binary_feature(cell, tag, seq_len, 1)
            theirs = {i for i, v in enumerate(flags) if v}
            assert set(ours.get(tsv_col, [])) == theirs, (row["Entry"], tsv_col)
            compared += 1
    assert compared > 20, f"only {compared} binary columns compared"


def test_binding_sites_are_populated(proteins):
    """The bug this module exists for: ligand subtypes must not be empty."""
    from glp_plm.data.aa_concepts import expand_protein, flatten

    n_pos = 0
    for row in proteins:
        if not row.get("Binding site"):
            continue
        cols = flatten(expand_protein(row, len(row["Sequence"])))
        ligand_cols = [c for c in cols if c.startswith("Binding site_")
                       and c != "Binding site_any"]
        n_pos += sum(len(cols[c]) for c in ligand_cols)
    assert n_pos > 0, "Binding site ligand columns are all empty (the InterPLM bug)"


def test_any_covers_unnoted_entries(proteins):
    """`_any` must count entries with no parseable subtype (Active site: 31% of them)."""
    from glp_plm.data.aa_concepts import expand_protein, flatten

    seen = False
    for row in proteins:
        cell = row.get("Active site")
        if not cell or "/note=" in cell:
            continue
        cols = flatten(expand_protein(row, len(row["Sequence"])))
        if cols.get("Active site_any"):
            seen = True
            break
    assert seen, "no un-noted Active site entry reached `Active site_any`"
