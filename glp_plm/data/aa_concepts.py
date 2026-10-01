"""Per-residue Swiss-Prot concept labels — corrected re-implementation of InterPLM's
amino-acid-level expansion.

Why not call InterPLM's `expand_features` directly (we reuse its *semantics*, and
`tests/test_aa_concepts_parity.py` asserts agreement on real proteins):

1. **The separator bug.** `parsing_utils.process_categorical_feature` hard-codes
   `/note="..."` while the vocabulary enumeration takes the separator from
   `concept_constants.categorical_concepts` (`Binding site -> ligand`,
   `Cofactor -> Name`). Binding sites carry `/ligand="NAD(+)"`, never `/note=`, so
   every one of the 97 `Binding site_*` columns in our eval set is all-zero —
   measured, and the single biggest annotation family we have (768,169 entries,
   843 distinct ligands).
2. **`_any` undercounts.** It only fires for entries whose subtype parsed, so
   families where UniProt often omits the note lose those residues entirely:
   Active site has a note on 68.8% of entries, Zinc finger 95.9%. Here `_any` means
   "any annotation of this family covers this residue", parsed independently of the
   subtype.
3. **Signal peptide is not categorical.** Only 1.7% of `SIGNAL` entries carry a note,
   so enumerating subtypes yields junk column names (`Signal peptide_19`,
   `Signal peptide_21`, ... — peptide *lengths* sliced out of unparseable text). It is
   a plain positional binary feature.
4. **Cofactor is not positional at all.** `cc_cofactor` is a comment
   (`COFACTOR: Name=Ca(2+); Xref=...`) with no residue positions, so it cannot be a
   per-residue label; it belongs to a protein-level channel. The 16 `Cofactor_*`
   columns in the eval set are all-zero for this reason and are dropped here.
5. **Performance.** InterPLM materialises one `[False] * seq_len` list per family per
   protein; over 380k proteins x 17 families that is billions of Python ops. We emit
   positions directly.

Location grammar follows InterPLM exactly: `<`/`>` fuzzy bounds are stripped, and
entries whose location contains `?` (unknown) or `:` (cross-entry reference) are
skipped.
"""

from __future__ import annotations

import re
from typing import Dict, Iterator, List, Tuple

# (TSV column, feature tag, kind, subtype separator)
#   categorical -> one column per subtype + an `_any` column
#   binary      -> a single column, positions only
#   paired      -> a single column; both partners of each pair are positive
FAMILIES: List[Tuple[str, str, str, str | None]] = [
    ("Active site", "ACT_SITE", "categorical", "note"),
    ("Binding site", "BINDING", "categorical", "ligand"),
    ("Glycosylation", "CARBOHYD", "categorical", "note"),
    ("Modified residue", "MOD_RES", "categorical", "note"),
    ("Transit peptide", "TRANSIT", "categorical", "note"),
    ("Compositional bias", "COMPBIAS", "categorical", "note"),
    ("Domain [FT]", "DOMAIN", "categorical", "note"),
    ("Region", "REGION", "categorical", "note"),
    ("Zinc finger", "ZN_FING", "categorical", "note"),
    ("Motif", "MOTIF", "categorical", "note"),
    ("Signal peptide", "SIGNAL", "binary", None),      # 1.7% noted -> binary
    ("Helix", "HELIX", "binary", None),
    ("Turn", "TURN", "binary", None),
    ("Beta strand", "STRAND", "binary", None),
    ("Coiled coil", "COILED", "binary", None),
    ("Lipidation", "LIPID", "binary", None),
    ("Disulfide bond", "DISULFID", "paired", None),

    # --- fields the original 26-column pull omitted (downloaded 2026-10-01 into
    # swissprot_full_extra_ft.tsv.gz; pass it as build_pool_concepts.py --extra-tsv).
    # Subtype counts below are measured over all 575,748 reviewed proteins.
    ("Transmembrane", "TRANSMEM", "categorical", "note"),        # 386,381 entries, 4 subtypes
    ("Topological domain", "TOPO_DOM", "categorical", "note"),   # 155,739, 24
    ("Repeat", "REPEAT", "categorical", "note"),                 # 110,741, 3,168
    ("Site", "SITE", "categorical", "note"),                     # 69,624, 2,058
    ("Cross-link", "CROSSLNK", "categorical", "note"),           # 26,053, 364
    ("Propeptide", "PROPEP", "categorical", "note"),             # 15,706, 32.5% noted
    ("Peptide", "PEPTIDE", "categorical", "note"),               # 12,983, 7,336
    ("DNA binding", "DNA_BIND", "categorical", "note"),          # 12,394, 89
    ("Intramembrane", "INTRAMEM", "categorical", "note"),        # 3,251, 15
    ("Non-standard residue", "NON_STD", "categorical", "note"),  # 361, 2 (Sec/Pyl)

    # Presence only — their `/note=` is free text that is near-unique per entry, so
    # enumerating subtypes would add ~360k single-instance columns that cannot be
    # trained or evaluated on. Measured subtype counts: Chain 132,891 (protein names),
    # Natural variant 90,615 (one per mutation), Mutagenesis 89,308 (one per
    # experiment), Alternative sequence 24,786, Sequence conflict 22,475. The last
    # four are provenance (what was studied / mis-sequenced), not protein biology;
    # kept as presence so they are available as controls, not as concepts.
    ("Initiator methionine", "INIT_MET", "binary", None),        # 1 subtype ("Removed")
    ("Chain", "CHAIN", "binary", None),
    ("Natural variant", "VARIANT", "binary", None),
    ("Mutagenesis", "MUTAGEN", "binary", None),
    ("Alternative sequence", "VAR_SEQ", "binary", None),
    ("Sequence conflict", "CONFLICT", "binary", None),
    ("Sequence uncertainty", "UNSURE", "binary", None),
    ("Non-adjacent residues", "NON_CONS", "binary", None),       # 0% noted
    ("Non-terminal residue", "NON_TER", "binary", None),         # 0% noted
]

# Display name for the concept column; "Domain [FT]" -> "Domain" matches InterPLM's
# existing column names so a concept means the same string in both label sets.
COLUMN_DISPLAY = {"Domain [FT]": "Domain"}


def _positions(location: str, seq_len: int) -> range | List[int]:
    """0-based residue indices covered by one entry's location token, InterPLM's rules."""
    location = location.strip()
    if ":" in location or "?" in location:
        return []
    try:
        if ".." in location:
            start, end = location.split("..")
            start, end = int(start.strip("<")), int(end.strip(">"))
            return range(max(start - 1, 0), min(end, seq_len))
        idx = int(location.strip("<").strip(">")) - 1
        return [idx] if 0 <= idx < seq_len else []
    except ValueError:
        return []


def _entries(cell: str, tag: str) -> Iterator[str]:
    """Split one TSV cell into its individual feature entries."""
    for entry in cell.split(f"{tag} ")[1:]:
        yield entry


def expand_protein(row: Dict[str, str], seq_len: int) -> Dict[str, List[List[int]]]:
    """Concept column -> one list of 0-based residue positions PER ENTRY, for one protein.

    Entries are kept separate because the stored matrix holds an instance index, not a
    boolean: `prepare_eval_set.py:76` reads `res.max(axis=0)` as the number of
    occurrences of a concept (a domain spans many residues but counts once). Use
    `flatten` when only presence matters.
    """
    out: Dict[str, List[List[int]]] = {}

    def add(col: str, pos) -> None:
        if len(pos):
            out.setdefault(col, []).append(list(pos))

    for tsv_col, tag, kind, sep in FAMILIES:
        cell = row.get(tsv_col)
        if not cell:
            continue
        name = COLUMN_DISPLAY.get(tsv_col, tsv_col)

        if kind == "paired":
            # Both cysteines of each bond; a lone position is still positive.
            for entry in _entries(cell, tag):
                loc = entry.split(";")[0].strip()
                if ":" in loc or "?" in loc:
                    continue
                if ".." in loc:
                    try:
                        a, b = loc.split("..")
                        for v in (int(a.strip("<")), int(b.strip(">"))):
                            if 0 <= v - 1 < seq_len:
                                add(name, [v - 1])
                    except ValueError:
                        continue
                else:
                    add(name, _positions(loc, seq_len))
            continue

        for entry in _entries(cell, tag):
            pos = _positions(entry.split(";")[0], seq_len)
            if not len(pos):
                continue
            if kind == "binary":
                add(name, pos)
                continue
            # categorical: `_any` regardless of whether the subtype parsed (fix 2)
            add(f"{name}_any", pos)
            m = re.search(rf'/{sep}="([^"]+)"', entry)
            if m:
                add(f"{name}_{m.group(1).split(';')[0].strip()}", pos)

    return out


def flatten(cols: Dict[str, List[List[int]]]) -> Dict[str, List[int]]:
    """Drop entry boundaries — concept column -> all its positive positions."""
    return {col: [p for entry in entries for p in entry] for col, entries in cols.items()}
