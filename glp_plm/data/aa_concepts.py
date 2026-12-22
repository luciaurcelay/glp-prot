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


def _subtype(note: str) -> str | None:
    """Subtype from a `/note=` value: the first `;`-token, as InterPLM takes it.

    Except that UniProt writes some notes as `<type>; Name=...; Note=...` with the type
    omitted (only INTRAMEM, 266 entries, e.g. `/note="Note=Loop between two helices"`),
    which the plain rule turns into `Intramembrane_Note=Loop between two helices`.
    `Name=` tokens are entry labels (`Name=H5`), not types, so they are skipped; a bare
    `Note=X` is used as the subtype X only when no type token precedes it.
    """
    for tok in (t.strip() for t in note.split(";")):
        if tok.startswith("Name="):
            continue
        if tok.startswith("Note="):
            tok = tok[len("Note="):].strip()
        return tok or None
    return None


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
            sub = _subtype(m.group(1)) if m else None
            if sub:
                add(f"{name}_{sub}", pos)

    return out


def flatten(cols: Dict[str, List[List[int]]]) -> Dict[str, List[int]]:
    """Drop entry boundaries — concept column -> all its positive positions."""
    return {col: [p for entry in entries for p in entry] for col, entries in cols.items()}


# ---------------------------------------------------------------------------
# Column metadata — what a stored column IS, so a loader can select and merge without
# re-parsing. The build stores every column; these only describe them.

# Families that describe the UniProt record or its experimental history rather than the
# protein: a training target built on them learns "where curators looked" (Mutagenesis
# and Natural variant concentrate on active sites) or is trivial (Chain covers 98.5% of
# residues; Non-standard residue is the letter U).
PROVENANCE_FAMILIES = frozenset({
    "Chain", "Natural variant", "Mutagenesis", "Alternative sequence",
    "Sequence conflict", "Sequence uncertainty", "Non-adjacent residues",
    "Non-terminal residue", "Non-standard residue",
})

FAMILY_NAMES = frozenset(COLUMN_DISPLAY.get(c, c) for c, *_ in FAMILIES)

# "WD 3", "C2H2-type 14": a name, ONE space, an ordinal. The space is what separates an
# ordinal from a type number — SH2/SH3, G1..G5 (distinct GTPase motifs), type-1/type-2,
# Peptidase S8/S41 are different things and carry the number unspaced.
_ORDINAL = re.compile(r"^(.*\D) (\d+)$")


def concept_table(names: List[str], n_instances: List[int]) -> List[Dict]:
    """One metadata row per stored column, in column order.

    `group` is the column's merge target: for an ordinal (`Repeat_WD 3`) it is the
    unnumbered class (`Repeat_WD`), which also absorbs an unnumbered column of that exact
    name. A base only counts as an ordinal series if it has ordinal 1 and at least two
    ordinals — a lone `Foo 7` is left alone. Every other column is its own group.
    """
    rows = []
    for col, (name, n) in enumerate(zip(names, n_instances)):
        family, _, subtype = name.partition("_")
        if family not in FAMILY_NAMES:
            raise ValueError(f"column {name!r}: unknown family {family!r}")
        m = _ORDINAL.match(subtype) if subtype else None
        rows.append(dict(
            col=col, name=name, family=family, subtype=subtype or None,
            is_any=subtype == "any", is_provenance=family in PROVENANCE_FAMILIES,
            ordinal_base=f"{family}_{m.group(1)}" if m else None,
            ordinal=int(m.group(2)) if m else None,
            n_instances=int(n),
        ))
    series: Dict[str, set] = {}
    for r in rows:
        if r["ordinal_base"]:
            series.setdefault(r["ordinal_base"], set()).add(r["ordinal"])
    valid = {b for b, ords in series.items() if 1 in ords and len(ords) >= 2}
    for r in rows:
        if r["ordinal_base"] in valid:
            r["group"] = r["ordinal_base"]
        else:
            r["ordinal_base"] = r["ordinal"] = None
            r["group"] = r["name"]
    return rows
