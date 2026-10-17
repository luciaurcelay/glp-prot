#!/usr/bin/env python
"""Write the selected per-residue label matrix of the Swiss-Prot pool to disk.

The build (`build_pool_concepts.py`) stores every parsed column; this materialises the
`ConceptSelection` that `PoolConceptDataset` would apply (same function), for use
outside the dataset.

Filters (applied in this order, see `ConceptSelection`): drop `_any` unions and
provenance families unless --include-any / --include-provenance -> keep only --families
-> merge ordinal series ("Repeat_WD 3" -> "Repeat_WD") unless --no-merge-ordinals ->
keep >= --min-instances (on the merged count) -> drop --exclude. --concepts replaces the
threshold with an explicit list. List flags take names or @file (one name per line),
since concept names contain spaces:
  --families Domain Repeat "Zinc finger"
  --exclude "Repeat_2-3"   |   --concepts @my_concepts.txt

Writes to <pool>/concepts/<--name or a name derived from the filters>/:
  labels.npz      CSR (n_residues, n_concepts) uint8 multi-hot; rows in index.tsv order,
                  same as esm2_t6_8M/layer_*/activations.dat
  concepts.tsv    col, concept, family, n_instances, n_residues, merged_columns
  metadata.json   selection parameters and shape
"""
import _bootstrap  # noqa: F401

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from glp_plm.data.concept_dataset import (ConceptSelection, load_concept_table,
                                          selected_label_matrix)


def _names(values):
    """Expand `@file` entries (one name per line) so names with spaces are easy to pass."""
    if values is None:
        return None
    out = []
    for v in values:
        if v.startswith("@"):
            out += [x.strip() for x in Path(v[1:]).read_text().splitlines() if x.strip()]
        else:
            out.append(v)
    return out


def _default_name(sel: ConceptSelection) -> str:
    """Encode every non-default filter so different selections never share a directory."""
    def h(xs):
        return hashlib.md5("\n".join(xs).encode()).hexdigest()[:8]
    parts = ["selected", f"list{len(sel.concepts)}-{h(sel.concepts)}" if sel.concepts is not None
             else f"min{sel.min_instances}"]
    if not sel.merge_ordinals:
        parts.append("nomerge")
    if sel.include_any:
        parts.append("any")
    if sel.include_provenance:
        parts.append("prov")
    if sel.families is not None:
        parts.append(f"fam{len(sel.families)}-{h(sorted(sel.families))}")
    if sel.exclude:
        parts.append(f"excl{len(sel.exclude)}-{h(sorted(sel.exclude))}")
    return "_".join(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool-dir", required=True)
    ap.add_argument("--min-instances", type=int, default=ConceptSelection.min_instances)
    ap.add_argument("--no-merge-ordinals", action="store_true",
                    help="keep 'Repeat_WD 1', 'Repeat_WD 2', ... as separate concepts")
    ap.add_argument("--include-any", action="store_true", help="keep '<Family>_any' unions")
    ap.add_argument("--include-provenance", action="store_true",
                    help="keep Chain, Mutagenesis, Natural variant, ... (PROVENANCE_FAMILIES)")
    ap.add_argument("--families", nargs="+", help="keep only these families (e.g. Domain Repeat)")
    ap.add_argument("--exclude", nargs="+", default=[], help="drop these output concepts")
    ap.add_argument("--concepts", nargs="+",
                    help="explicit output concept list; replaces --min-instances")
    ap.add_argument("--name", help="output dir name under <pool>/concepts/ "
                                   "(default derived from the filters)")
    ap.add_argument("--out-dir", help="full output path; overrides --name")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the resolved concept list and counts, write nothing")
    args = ap.parse_args()

    pool = Path(args.pool_dir)
    sel = ConceptSelection(
        min_instances=args.min_instances, merge_ordinals=not args.no_merge_ordinals,
        include_any=args.include_any, include_provenance=args.include_provenance,
        families=_names(args.families), exclude=_names(args.exclude) or (),
        concepts=_names(args.concepts))
    table = load_concept_table(pool / "concepts")
    unknown = sorted(set(sel.families or ()) - {r["family"] for r in table})
    if unknown:
        ap.error(f"unknown --families {unknown}; available: "
                 f"{sorted({r['family'] for r in table})}")
    names, columns, n_inst = sel.resolve(table)
    unknown = sorted(set(sel.exclude) - set(names) -
                     set(ConceptSelection(**{**dataclasses.asdict(sel), "exclude": ()})
                         .resolve(table)[0]))
    if unknown:
        ap.error(f"--exclude names not in this selection: {unknown[:10]}")
    if args.dry_run:
        for name, cs, k in zip(names, columns, n_inst):
            print(f"{k}\t{len(cs)}\t{name}")
        print(f"[export_pool_labels] dry run: {len(names)} concepts (n_instances, "
              f"n_stored_columns, concept)")
        return
    if not names:
        ap.error("selection is empty")
    L, names, columns, n_inst = selected_label_matrix(pool / "concepts", sel)
    out = Path(args.out_dir or pool / "concepts" / (args.name or _default_name(sel)))
    out.mkdir(parents=True, exist_ok=True)

    sparse.save_npz(out / "labels.npz", L, compressed=True)
    stored = (pool / "concepts" / "columns.txt").read_text().splitlines()
    n_res = np.asarray(L.sum(axis=0)).ravel()
    with (out / "concepts.tsv").open("w") as f:
        f.write("col\tconcept\tfamily\tn_instances\tn_residues\tmerged_columns\n")
        for i, (name, cs, k) in enumerate(zip(names, columns, n_inst)):
            fam = stored[cs[0]].partition("_")[0]
            merged = ";".join(stored[c] for c in cs) if len(cs) > 1 else ""
            f.write(f"{i}\t{name}\t{fam}\t{k}\t{int(n_res[i])}\t{merged}\n")
    (out / "metadata.json").write_text(json.dumps(dict(
        selection={k: list(v) if isinstance(v, tuple) else v
                   for k, v in dataclasses.asdict(sel).items()},
        n_residues=L.shape[0], n_concepts=L.shape[1], nnz=int(L.nnz),
        dtype="uint8", value_semantics="1 = residue carries the concept (OR over merged columns)",
        row_order="<pool>/esm2_t6_8M/index.tsv offsets",
        source=str(pool / "concepts" / "aa_concepts.npz"),
    ), indent=2))
    print(f"[export_pool_labels] {out} — {L.shape[0]:,} residues x {L.shape[1]} concepts, "
          f"{L.nnz:,} nonzeros ({(np.diff(L.indptr) > 0).mean():.1%} of residues labelled)")


if __name__ == "__main__":
    main()
