#!/usr/bin/env python
"""Per-residue concept labels for the Swiss-Prot pool, row-aligned to the activations.

Output row `r` of the sparse matrix is the same residue as row `r` of every
`esm2_t6_8M/layer_*/activations.dat`, so training needs no indirection — the row
order comes from `index.tsv` (processing order, i.e. length-sorted), NOT from
`pool.tsv.gz`.

Stored values are instance indices (1, 2, 3, ... per column, counted across the whole
pool), matching InterPLM's convention: `res.max(axis=0)` is the number of occurrences
of a concept and `np.count_nonzero` the number of positive residues
(`prepare_eval_set.py:74-76`).

No minimum-instance threshold — every subtype that occurs is kept, with its counts in
`concept_counts.tsv`, so downstream selection can filter without a re-run.

Output under --out-dir:
  aa_concepts.npz        CSR (n_residues, n_concepts), int32 instance indices
  columns.txt            concept name per column, in column order
  concept_counts.tsv     concept, n_residues, n_instances, n_proteins
  metadata.json          shapes, row-order provenance, parser deviations
"""
import argparse
import csv
import gzip
import json
import time
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from scipy import sparse

from glp_plm.data.aa_concepts import FAMILIES, expand_protein

csv.field_size_limit(10 ** 9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-tsv", required=True)
    ap.add_argument("--index-tsv", required=True, help="esm2_t6_8M/index.tsv")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--extra-tsv", help="optional second TSV (more feature columns), "
                                        "joined on the Entry column")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    offsets, lengths = {}, {}
    with open(args.index_tsv) as f:
        next(f)
        for line in f:
            acc, off, ln = line.rstrip("\n").split("\t")
            offsets[acc], lengths[acc] = int(off), int(ln)
    n_rows = sum(lengths.values())
    print(f"[concepts] {len(offsets):,} proteins, {n_rows:,} residues", flush=True)

    extra = {}
    if args.extra_tsv:
        with gzip.open(args.extra_tsv, "rt") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                extra[row["Entry"]] = row
        print(f"[concepts] joined {len(extra):,} rows of extra columns", flush=True)

    col_id: dict[str, int] = {}
    n_instances: dict[str, int] = defaultdict(int)
    n_proteins: dict[str, int] = defaultdict(int)
    chunk_r, chunk_c, chunk_v = [], [], []
    parts: list[sparse.coo_matrix] = []
    n_seen = 0
    t0 = time.time()

    def flush(final: bool = False) -> None:
        """Fold the pending triplets into a COO part (keeps peak memory bounded)."""
        if not chunk_r and not final:
            return
        if chunk_r:
            parts.append(sparse.coo_matrix(
                (np.concatenate(chunk_v), (np.concatenate(chunk_r), np.concatenate(chunk_c))),
                shape=(n_rows, max(len(col_id), 1)), dtype=np.int32))
            chunk_r.clear(), chunk_c.clear(), chunk_v.clear()

    with gzip.open(args.pool_tsv, "rt") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            acc = row["Entry"]
            if acc not in offsets:            # pool TSV and index must agree
                raise KeyError(f"{acc} missing from index.tsv")
            if acc in extra:
                row = {**row, **extra[acc]}
            base, seq_len = offsets[acc], lengths[acc]
            cols = expand_protein(row, seq_len)
            for name, entries in cols.items():
                if name not in col_id:
                    col_id[name] = len(col_id)
                cid = col_id[name]
                n_proteins[name] += 1
                # position -> instance index, last entry wins. Overlapping entries in
                # one column (nested domains/regions) are real; left as duplicate COO
                # triplets they would be SUMMED, inflating both the stored index and
                # the `res.max(axis=0)` instance count. InterPLM overwrites
                # (`parsing_utils.py:141`), so we do too.
                per_pos: dict[int, int] = {}
                for entry_positions in entries:
                    n_instances[name] += 1
                    inst = n_instances[name]
                    for p in entry_positions:
                        per_pos[p] = inst
                chunk_r.append(np.fromiter(per_pos.keys(), dtype=np.int32,
                                           count=len(per_pos)) + base)
                chunk_c.append(np.full(len(per_pos), cid, dtype=np.int32))
                chunk_v.append(np.fromiter(per_pos.values(), dtype=np.int32,
                                           count=len(per_pos)))
            n_seen += 1
            if n_seen % 50_000 == 0:
                flush()
                print(f"[concepts] {n_seen:,} proteins  {len(col_id):,} concepts  "
                      f"{(time.time()-t0)/60:.1f} min", flush=True)
    flush(final=True)

    n_cols = len(col_id)
    print(f"[concepts] {n_cols:,} concepts; assembling CSR", flush=True)
    # Parts were built before later columns appeared, so widen them to the final width.
    # Triplets are unique across parts (one protein per part, disjoint row ranges), so
    # concatenating and converting once is both correct and cheaper than summing CSRs.
    M = sparse.coo_matrix(
        (np.concatenate([p.data for p in parts]),
         (np.concatenate([p.row for p in parts]), np.concatenate([p.col for p in parts]))),
        shape=(n_rows, n_cols), dtype=np.int32).tocsr()
    M.eliminate_zeros()

    names = [None] * n_cols
    for name, cid in col_id.items():
        names[cid] = name
    (out / "columns.txt").write_text("\n".join(names) + "\n")
    sparse.save_npz(out / "aa_concepts.npz", M)

    aa_counts = np.asarray((M != 0).sum(axis=0)).ravel()
    with (out / "concept_counts.tsv").open("w") as f:
        f.write("concept\tn_residues\tn_instances\tn_proteins\n")
        for name, cid in sorted(col_id.items(), key=lambda kv: -aa_counts[kv[1]]):
            f.write(f"{name}\t{aa_counts[cid]}\t{n_instances[name]}\t{n_proteins[name]}\n")

    meta = dict(
        n_residues=int(n_rows), n_concepts=n_cols, n_proteins=len(offsets),
        nnz=int(M.nnz), dtype="int32", value_semantics="instance index (1-based) per column",
        row_order="index.tsv offsets — same order as esm2_t6_8M/layer_*/activations.dat",
        pool_tsv=args.pool_tsv, extra_tsv=args.extra_tsv, index_tsv=args.index_tsv,
        families=[dict(column=c, tag=t, kind=k, separator=s) for c, t, k, s in FAMILIES],
        deviations_from_interplm=[
            "Binding site subtype read from /ligand= (InterPLM hard-codes /note=, "
            "leaving all 97 Binding site_* columns empty)",
            "_any counts entries whose subtype did not parse (Active site: 31% of them)",
            "Signal peptide is binary, not categorical (1.7% of entries carry a note)",
            "Cofactor dropped: cc_cofactor is a positionless comment, not a residue feature",
        ],
    )
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"[concepts] wrote {out} — {n_cols:,} concepts, {M.nnz:,} nonzeros "
          f"({M.nnz/n_rows:.2f} per residue)", flush=True)


if __name__ == "__main__":
    main()
