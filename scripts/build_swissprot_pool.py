#!/usr/bin/env python3
"""Build the eval-disjoint, homology-filtered Swiss-Prot training pool.

Input is the full annotated Swiss-Prot TSV (`(reviewed:true)`, the 26 `_ANNOT_FIELDS`,
575,748 rows — downloaded 2026-09-29). Output keeps the SAME columns, so InterPLM's
`extract_annotations` parses it unchanged:

  1. drop proteins longer than --max-len (ESM-2 context is 1024 tokens incl. cls/eos;
     InterPLM's embedder truncates longer ones but then slices `1:len+1`, which would
     misalign rows with residues),
  2. drop every accession in the eval TSV (CLAUDE.md: never train on eval proteins),
  3. drop every remaining protein with an MMseqs2 hit to an eval protein at
     >= --min-seq-id identity and >= --coverage bidirectional coverage — exact-accession
     exclusion alone leaves close homologs (orthologs, paralogs) on both sides.

Stdlib only + the `mmseqs` binary on PATH (MN5: the static release under $GLP_DATA_ROOT/tools — the modules are MPI builds), so it runs
on a CPU node without the project venv.

Output under --out-dir: pool.tsv.gz, eval.fasta, candidates.fasta, eval_hits.m8,
summary.json.
"""
import argparse
import csv
import gzip
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

csv.field_size_limit(10**9)


def write_fasta(path, records):
    with open(path, "w") as f:
        for acc, seq in records:
            f.write(f">{acc}\n{seq}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-tsv", required=True)
    ap.add_argument("--eval-tsv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-len", type=int, default=1022)
    ap.add_argument("--min-seq-id", type=float, default=0.3)
    ap.add_argument("--coverage", type=float, default=0.8)
    ap.add_argument("--evalue", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if shutil.which("mmseqs") is None:
        sys.exit("mmseqs not on PATH (MN5: $GLP_DATA_ROOT/tools/mmseqs/bin)")

    with open(args.eval_tsv) as f:
        r = csv.DictReader(f, delimiter="\t")
        eval_recs = [(row["Entry"], row["Sequence"]) for row in r]
    eval_acc = {a for a, _ in eval_recs}
    write_fasta(out / "eval.fasta", eval_recs)

    n_total = n_long = n_eval = 0
    cands = []
    with gzip.open(args.full_tsv, "rt") as f:
        r = csv.DictReader(f, delimiter="\t")
        header = r.fieldnames
        for row in r:
            n_total += 1
            if len(row["Sequence"]) > args.max_len:
                n_long += 1
            elif row["Entry"] in eval_acc:
                n_eval += 1
            else:
                cands.append((row["Entry"], row["Sequence"]))
    write_fasta(out / "candidates.fasta", cands)
    print(f"[pool] {n_total:,} total; -{n_long:,} longer than {args.max_len}; "
          f"-{n_eval:,} eval accessions -> {len(cands):,} candidates", flush=True)

    hits = out / "eval_hits.m8"
    tmp = out / "mmseqs_tmp"
    subprocess.run(
        ["mmseqs", "easy-search", str(out / "eval.fasta"), str(out / "candidates.fasta"),
         str(hits), str(tmp),
         "--min-seq-id", str(args.min_seq_id), "-c", str(args.coverage), "--cov-mode", "0",
         "-e", str(args.evalue), "--threads", str(args.threads),
         "--format-output", "query,target,pident,qcov,tcov,evalue"],
        check=True)
    shutil.rmtree(tmp, ignore_errors=True)

    homologs = set()
    with open(hits) as f:
        for line in f:
            homologs.add(line.split("\t")[1])
    keep = {a for a, _ in cands} - homologs
    print(f"[pool] -{len(homologs):,} eval homologs (>= {args.min_seq_id:.0%} id, "
          f">= {args.coverage:.0%} cov) -> {len(keep):,} in pool", flush=True)

    # Exact-sequence guard on top of accession + homology (a byte-identical sequence
    # under a different accession must never survive).
    eval_seqs = {s for _, s in eval_recs}
    n_res = n_written = 0
    with gzip.open(args.full_tsv, "rt") as fin, gzip.open(out / "pool.tsv.gz", "wt") as fout:
        r = csv.DictReader(fin, delimiter="\t")
        w = csv.DictWriter(fout, fieldnames=header, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for row in r:
            if row["Entry"] in keep:
                assert row["Sequence"] not in eval_seqs, row["Entry"]
                w.writerow(row)
                n_written += 1
                n_res += len(row["Sequence"])

    summary = dict(
        full_tsv=args.full_tsv, eval_tsv=args.eval_tsv, n_total=n_total,
        n_dropped_too_long=n_long, max_len=args.max_len, n_dropped_eval_accession=n_eval,
        n_candidates=len(cands), n_dropped_homolog=len(homologs),
        mmseqs=dict(min_seq_id=args.min_seq_id, coverage=args.coverage, cov_mode=0,
                    evalue=args.evalue),
        n_pool=n_written, n_residues=n_res)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
