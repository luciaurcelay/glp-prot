#!/usr/bin/env python
"""Relabel the eval proteins with the pool's parser, annotation pull and concept list.

The eval store's labels came from InterPLM's parser over a 26-column pull; the pool's from
`aa_concepts.py` over a later pull plus 19 more feature columns. This rebuilds the eval
side the pool's way, so a model trained on the pool can be scored on the same channels.
The existing eval store is read, never written.

Labelling is `build_pool_concepts.py` itself, unmodified, fed an eval TSV and index.

Rows follow the eval store (valid shards, then test shards), so they align with
`swissprot_labels.load_split`. A protein whose sequence differs between the pulls is
EXCLUDED: its new coordinates do not describe the sequence its activations came from. Its
rows stay in place, are all-zero and are False in `keep_rows.npy` -- those zeros are not
negatives; `eval_relabel.load_eval_labels` hands back the mask.

  python scripts/relabel_eval_for_pool.py \\
    --eval-processed $GLP_DATA_ROOT/uniref50_100m/swissprot/processed \\
    --full-tsv  $GLP_DATA_ROOT/swissprot/swissprot_full.tsv.gz \\
    --extra-tsv $GLP_DATA_ROOT/swissprot/swissprot_full_extra_ft.tsv.gz \\
    --pool-concepts $GLP_DATA_ROOT/swissprot/pool/concepts \\
    --out-dir $GLP_DATA_ROOT/swissprot/eval_relabel

Output under --out-dir:
  eval.tsv.gz, index.tsv     builder inputs (index.tsv covers every eval protein)
  concepts/                  builder output: every parsed column, instance indices
  proteins.tsv               accession, split, shard, offset, length, seq_match
  keep_rows.npy              bool per row; False = excluded protein
  metadata.json              split_rows, counts, checks
  <selection>/labels.npz     CSR (n_rows, n_concepts) uint8 multi-hot, pool's column order
  <selection>/concepts.tsv   pool counts, then residues/instances/proteins per eval split
  <selection>/unmapped_columns.tsv  eval columns outside the channels, with counts
  checks/parity_with_interplm.tsv   old vs new labels for the eval store's kept concepts
  checks/eval_concept_coverage.tsv  each kept eval concept -> pool channel (or none)
"""
import argparse
import csv
import gzip
import json
import subprocess
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from scipy import sparse

from glp_plm.data import swissprot_labels as sl
from glp_plm.data.concept_dataset import ConceptSelection, load_concept_table
from glp_plm.data.eval_relabel import column_to_output, project_labels

csv.field_size_limit(10 ** 9)

# Residue-specific annotations: if rows or coordinates were off by anything, these fall to
# roughly background composition (~5-7%), so they test alignment against the sequence.
PURITY_CHECKS = {
    "Modified residue_Phosphoserine": "S",
    "Modified residue_Phosphothreonine": "T",
    "Modified residue_Phosphotyrosine": "Y",
    "Modified residue_N6-acetyllysine": "K",
    "Glycosylation_N-linked (GlcNAc...) asparagine": "N",
    "Disulfide bond": "C",
}
MIN_PURITY = 0.95


def eval_proteins(processed: Path) -> pd.DataFrame:
    """One row per eval protein with global row offsets: valid, then test."""
    frames, base = [], 0
    for split in ("valid", "test"):
        df = sl.protein_spans(processed, split)
        df["split"] = split
        df["offset"] = df["start"] + base
        df["length"] = df["end"] - df["start"]
        base += int(df["end"].iloc[-1])
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    if df["accession"].duplicated().any():
        raise ValueError("an accession occurs twice in the eval store")
    return df


def check_shards_align(processed: Path, df: pd.DataFrame, layer: int) -> None:
    """Row count against the activations, residue identity against aa_metadata.csv."""
    for shard, g in df.groupby("shard", sort=False):
        d = processed / f"shard_{shard}"
        n = np.load(d / f"activations_layer{layer}.npy", mmap_mode="r").shape[0]
        if n != int(g["length"].sum()):
            raise ValueError(f"shard {shard}: {n} activation rows vs {g['length'].sum()} residues")
        aa = pd.read_csv(d / "aa_metadata.csv", usecols=["Entry", "amino_acid"],
                         keep_default_na=False)
        if "".join(aa["amino_acid"]) != "".join(g["sequence"]):
            raise ValueError(f"shard {shard}: aa_metadata.csv disagrees with protein_data.tsv")
        if not (aa["Entry"].to_numpy() == np.repeat(g["accession"].to_numpy(),
                                                     g["length"].to_numpy())).all():
            raise ValueError(f"shard {shard}: accession order disagrees")


def write_builder_inputs(df: pd.DataFrame, full_tsv: str, out: Path) -> pd.DataFrame:
    """eval.tsv.gz (unchanged sequences only, in row order) and index.tsv (every protein)."""
    seq = dict(zip(df["accession"], df["sequence"]))
    rows = {}
    with gzip.open(full_tsv, "rt", newline="") as f:
        r = csv.DictReader(f, delimiter="\t")
        fields = r.fieldnames
        for row in r:
            if row["Entry"] in seq:
                rows[row["Entry"]] = row
    missing = set(seq) - set(rows)
    if missing:
        raise KeyError(f"{len(missing)} eval proteins not in {full_tsv}: {sorted(missing)[:5]}")

    df = df.copy()
    df["seq_match"] = [rows[a]["Sequence"] == s for a, s in zip(df["accession"], df["sequence"])]
    with gzip.open(out / "eval.tsv.gz", "wt", newline="") as f:
        w = csv.DictWriter(f, fields, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for a in df.loc[df["seq_match"], "accession"]:
            w.writerow(rows[a])
    df[["accession", "offset", "length"]].to_csv(out / "index.tsv", sep="\t", index=False)
    return df


def split_counts(M_csc, names, mapping, row_slice, offsets) -> dict:
    """Per output channel, inside one split: distinct instances and proteins. Instances
    sum across a merged channel's columns, since each UniProt entry lands in one column."""
    start, end = row_slice
    inst, prots = {}, {}
    for j, name in enumerate(names):
        out = mapping.get(name)
        if out is None:
            continue
        p0, p1 = M_csc.indptr[j], M_csc.indptr[j + 1]
        rows, vals = M_csc.indices[p0:p1], M_csc.data[p0:p1]
        mask = (rows >= start) & (rows < end)
        inst[out] = inst.get(out, 0) + len(np.unique(vals[mask]))
        pid = np.searchsorted(offsets, rows[mask], side="right")
        prots.setdefault(out, set()).update(pid.tolist())
    return dict(instances=inst, proteins={k: len(v) for k, v in prots.items()})


def parity_with_old(processed: Path, df: pd.DataFrame, M_new, names, keep, out: Path) -> dict:
    """Residue-level agreement with the eval store's labels, on its kept concepts and only
    on rows the relabel covers. Disagreement is expected where the parsers or pulls differ;
    the table is what tells those apart from a bug."""
    meta = json.loads((processed / "test" / "metadata.json").read_text())
    kept = meta["indices_of_concepts_to_keep"]
    old_names = (processed / "test" / "aa_concepts_columns.txt").read_text().splitlines()
    shards = list(df["shard"].drop_duplicates())
    old = sparse.vstack([sparse.load_npz(processed / f"shard_{s}" / "aa_concepts.npz").tocsc()[:, kept]
                         for s in shards]).tocsc()
    if old.shape[0] != M_new.shape[0]:
        raise ValueError(f"old labels {old.shape[0]} rows vs new {M_new.shape[0]}")
    new_col = {n: j for j, n in enumerate(names)}
    rows = []
    for i, name in enumerate(old_names):
        o = old.indices[old.indptr[i]:old.indptr[i + 1]][old.data[old.indptr[i]:old.indptr[i + 1]] != 0]
        o = o[keep[o]]
        if name in new_col:
            j = new_col[name]
            n = M_new.indices[M_new.indptr[j]:M_new.indptr[j + 1]]
            n = n[keep[n]]
        else:
            n = np.zeros(0, np.int64)
        inter = len(np.intersect1d(o, n))
        union = len(o) + len(n) - inter
        rows.append(dict(concept=name, in_new=name in new_col, old_residues=len(o),
                         new_residues=len(n), intersection=inter,
                         jaccard=round(inter / union, 6) if union else float("nan")))
    t = pd.DataFrame(rows).sort_values("jaccard")
    t.to_csv(out / "parity_with_interplm.tsv", sep="\t", index=False)
    j = t["jaccard"].dropna()
    return dict(n_concepts=len(t), n_identical=int((j == 1).sum()),
                n_jaccard_ge_099=int((j >= 0.99).sum()), median_jaccard=float(j.median()),
                n_absent_from_new=int((~t["in_new"]).sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-processed", required=True)
    ap.add_argument("--full-tsv", required=True)
    ap.add_argument("--extra-tsv", required=True)
    ap.add_argument("--pool-concepts", required=True, help="<pool>/concepts")
    ap.add_argument("--selection", default="selected_min100",
                    help="subdir of --pool-concepts holding concepts.tsv and metadata.json")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--layer", type=int, default=4, help="only for the row-count check")
    args = ap.parse_args()

    processed = Path(args.eval_processed)
    pool_concepts = Path(args.pool_concepts)
    out = Path(args.out_dir)
    if out.resolve() == processed.resolve() or processed.resolve() in out.resolve().parents:
        ap.error("--out-dir must be outside the eval store")
    if (out / "metadata.json").exists():
        ap.error(f"{out} already built; choose another --out-dir")
    (out / "checks").mkdir(parents=True, exist_ok=True)

    # --- the channels, re-resolved so the mapping cannot drift from what the pool stored
    sel_dir = pool_concepts / args.selection
    sel_meta = json.loads((sel_dir / "metadata.json").read_text())
    table = load_concept_table(pool_concepts)
    selection = ConceptSelection(**sel_meta["selection"])
    outputs, stored, _ = selection.resolve(table)
    pool_rows = list(csv.DictReader((sel_dir / "concepts.tsv").open(), delimiter="\t"))
    if outputs != [r["concept"] for r in pool_rows]:
        raise ValueError(f"{sel_dir}/concepts.tsv does not match its own selection")
    # Identity: the mapping applied to the pool's own columns must be that selection.
    pool_names = [r["name"] for r in table]
    own = column_to_output(pool_names, table, outputs)
    for name, cols in zip(outputs, stored):
        if {j for j, n in enumerate(pool_names) if own[n] == name} != set(cols):
            raise ValueError(f"mapping disagrees with the selection on {name!r}")
    print(f"[relabel] {len(outputs)} channels; mapping reproduces the pool's selection", flush=True)

    # --- builder inputs
    df = eval_proteins(processed)
    check_shards_align(processed, df, args.layer)
    print(f"[relabel] {len(df):,} proteins, {df['length'].sum():,} residues; shards align", flush=True)
    df = write_builder_inputs(df, args.full_tsv, out)
    excluded = df.loc[~df["seq_match"], "accession"].tolist()
    print(f"[relabel] {len(excluded)} excluded (sequence changed between pulls): {excluded}", flush=True)
    df[["accession", "split", "shard", "offset", "length", "seq_match"]].to_csv(
        out / "proteins.tsv", sep="\t", index=False)

    n_rows = int(df["length"].sum())
    keep = np.ones(n_rows, bool)
    for o, n in zip(df.loc[~df["seq_match"], "offset"], df.loc[~df["seq_match"], "length"]):
        keep[o:o + n] = False
    np.save(out / "keep_rows.npy", keep)

    # --- the same builder the pool went through
    subprocess.run([sys.executable, str(Path(__file__).with_name("build_pool_concepts.py")),
                    "--pool-tsv", str(out / "eval.tsv.gz"), "--index-tsv", str(out / "index.tsv"),
                    "--extra-tsv", args.extra_tsv, "--out-dir", str(out / "concepts")], check=True)
    M = sparse.load_npz(out / "concepts" / "aa_concepts.npz").tocsr()
    names = (out / "concepts" / "columns.txt").read_text().splitlines()
    if M.shape[0] != n_rows:
        raise ValueError(f"builder wrote {M.shape[0]} rows, expected {n_rows}")
    if M[~keep].nnz:
        raise ValueError("an excluded protein carries labels")

    # --- projection
    mapping = column_to_output(names, table, outputs)
    L = project_labels(M, names, mapping, outputs)
    dest = out / args.selection
    dest.mkdir(exist_ok=True)
    sparse.save_npz(dest / "labels.npz", L)

    split_rows = {}
    for split in ("valid", "test"):
        g = df[df["split"] == split]
        split_rows[split] = [int(g["offset"].iloc[0]), int(g["offset"].iloc[-1] + g["length"].iloc[-1])]
    if split_rows["valid"][1] != split_rows["test"][0] or split_rows["test"][1] != n_rows:
        raise ValueError(f"splits do not partition the rows: {split_rows}")

    # --- per-channel counts
    Mc = M.tocsc()
    Lc = L.tocsc()
    offsets = df["offset"].to_numpy()
    counts = {s: split_counts(Mc, names, mapping, split_rows[s], offsets) for s in split_rows}
    merged: dict = {}
    for n in names:
        if mapping[n]:
            merged.setdefault(mapping[n], []).append(n)
    with (dest / "concepts.tsv").open("w") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["col", "concept", "family", "pool_n_instances", "pool_n_residues",
                    "valid_residues", "valid_instances", "valid_proteins",
                    "test_residues", "test_instances", "test_proteins", "merged_columns"])
        for i, (c, r) in enumerate(zip(outputs, pool_rows)):
            rows_i = Lc.indices[Lc.indptr[i]:Lc.indptr[i + 1]]
            row = [i, c, r["family"], r["n_instances"], r["n_residues"]]
            for s in ("valid", "test"):
                a, b = split_rows[s]
                row += [int(((rows_i >= a) & (rows_i < b)).sum()),
                        counts[s]["instances"].get(c, 0), counts[s]["proteins"].get(c, 0)]
            w.writerow(row + [" | ".join(merged.get(c, []))])

    col_counts = pd.read_csv(out / "concepts" / "concept_counts.tsv", sep="\t", keep_default_na=False)
    col_counts[col_counts["concept"].map(lambda n: mapping[n] is None)].to_csv(
        dest / "unmapped_columns.tsv", sep="\t", index=False)

    # --- checks
    seq = np.frombuffer("".join(df["sequence"]).encode(), dtype="S1")
    col_of = {n: j for j, n in enumerate(names)}
    purity = {}
    for concept, aa in PURITY_CHECKS.items():
        j = col_of[concept]
        rows_j = Mc.indices[Mc.indptr[j]:Mc.indptr[j + 1]]
        purity[concept] = dict(aa=aa, n=int(len(rows_j)),
                               purity=float((seq[rows_j] == aa.encode()).mean()))
    bad = {k: v for k, v in purity.items() if v["purity"] < MIN_PURITY}
    if bad:
        raise ValueError(f"labels do not sit on their residue, misaligned? {bad}")

    parity = parity_with_old(processed, df, Mc, names, keep, out / "checks")

    frozen = set(json.loads((processed / "frozen_concepts.json").read_text())["all_qualifying"])
    old_names = (processed / "test" / "aa_concepts_columns.txt").read_text().splitlines()
    old_map = column_to_output(old_names, table, outputs)
    # `old_map` needs the column to exist somewhere in the pool; a name only the eval pull
    # parsed is reported as unmapped, which is what it is for a model trained on the pool.
    pd.DataFrame([dict(concept=c, frozen=c in frozen, channel=old_map[c] or "")
                  for c in old_names]).to_csv(out / "checks" / "eval_concept_coverage.tsv",
                                              sep="\t", index=False)

    a, b = split_rows["test"]
    test_pos = np.asarray((L[a:b] != 0).sum(axis=0)).ravel()
    meta = dict(
        eval_processed=str(processed), full_tsv=args.full_tsv, extra_tsv=args.extra_tsv,
        pool_concepts=str(pool_concepts), selection=args.selection,
        selection_params=sel_meta["selection"],
        n_proteins=len(df), n_residues=n_rows, n_columns_parsed=len(names),
        n_channels=len(outputs), split_rows=split_rows,
        excluded_seq_changed=excluded, n_rows_excluded=int((~keep).sum()),
        row_order="load_split order: valid shards then test shards",
        value_semantics="1 = residue carries the concept (OR over merged columns)",
        channels_with_test_residues={str(k): int((test_pos >= k).sum()) for k in (1, 100, 500)},
        length_max=int(df["length"].max()),
        checks=dict(purity=purity, parity_with_interplm=parity),
    )
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: meta[k] for k in ("n_proteins", "n_residues", "n_columns_parsed",
                                           "n_channels", "split_rows", "n_rows_excluded",
                                           "channels_with_test_residues", "checks")}, indent=2))


if __name__ == "__main__":
    main()
