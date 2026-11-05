"""Eval-side labels in the training pool's vocabulary.

The pool's channels are defined on the pool's columns (`ConceptSelection.resolve` over
its `concept_table`). Running that selection on the eval proteins' own columns would
define different channels: an ordinal series is only "valid" if its ordinal 1 and a
second ordinal occur, and the instance threshold would be counted on eval. So the mapping
from a stored column to an output channel is decided by the POOL's table, and eval only
gets looked up in it.

Row order is `load_split`'s: `valid` shards then `test` shards. See
`scripts/relabel_eval_for_pool.py` for the build.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse

from glp_plm.data.aa_concepts import _ORDINAL


def column_to_output(names: Sequence[str], pool_table: List[Dict],
                     outputs: Sequence[str]) -> Dict[str, Optional[str]]:
    """Stored column name -> output channel under the pool's definitions, or None.

    A column the pool also has follows the pool's group. A column the pool lacks can still
    belong to a channel in two ways: it IS the channel's name, or it is a further ordinal
    of a series the pool merged (`Repeat_WD 57` when the pool stops at 56).
    """
    out = set(outputs)
    by_name = {r["name"]: r for r in pool_table}
    series = {r["ordinal_base"] for r in pool_table if r["ordinal_base"]}

    mapping: Dict[str, Optional[str]] = {}
    for name in names:
        if name in by_name:
            group = by_name[name]["group"]
        elif name in out:
            group = name
        else:
            family, _, subtype = name.partition("_")
            m = _ORDINAL.match(subtype) if subtype else None
            base = f"{family}_{m.group(1)}" if m else None
            group = base if base in series else None
        mapping[name] = group if group in out else None
    return mapping


def project_labels(M: sparse.spmatrix, names: Sequence[str],
                   mapping: Dict[str, Optional[str]],
                   outputs: Sequence[str]) -> sparse.csr_matrix:
    """(n_residues, n_stored) instance-index matrix -> (n_residues, n_out) uint8 multi-hot.

    Presence only: stored values are per-column instance indices, which collide once
    ordinal columns are merged, so each output is the OR of its columns."""
    out_id = {c: i for i, c in enumerate(outputs)}
    src = [j for j, n in enumerate(names) if mapping.get(n) is not None]
    dst = [out_id[mapping[names[j]]] for j in src]
    S = sparse.csr_matrix((np.ones(len(src), np.float32), (src, dst)),
                          shape=(len(names), len(outputs)))
    M = M.tocsr()
    P = sparse.csr_matrix((np.ones(M.nnz, np.float32), M.indices, M.indptr), shape=M.shape)
    L = (P @ S).tocsr()
    L.data[:] = 1
    return L.astype(np.uint8)


def load_eval_labels(relabel_dir: str | Path, split: str,
                     selection: str = "selected_min100"
                     ) -> Tuple[sparse.csr_matrix, np.ndarray, List[str]]:
    """-> (labels, keep, concepts) for 'valid' or 'test'.

    Rows align with `swissprot_labels.load_split(<eval store>, split, ...)`. `keep` is
    False on residues of proteins whose sequence changed between UniProt pulls: they have
    activations but no valid coordinates, and their all-zero label rows are NOT negatives.
    Index every use of `labels` with `keep`.
    """
    d = Path(relabel_dir)
    start, end = json.loads((d / "metadata.json").read_text())["split_rows"][split]
    sel = d / selection
    labels = sparse.load_npz(sel / "labels.npz").tocsr()[start:end]
    keep = np.load(d / "keep_rows.npy")[start:end]
    with (sel / "concepts.tsv").open() as f:
        concepts = [r["concept"] for r in csv.DictReader(f, delimiter="\t")]
    return labels, keep, concepts
