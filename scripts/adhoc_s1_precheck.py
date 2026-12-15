#!/usr/bin/env python
"""§75 step 1: does per-protein rho(L, s_p) predict `off_manifold`'s per-protein penalty
at 650M?

S1 proposes `resid(L | s_p)` -- the part of the prior's opinion that is not already the
property direction -- on the strength of §74 check 5, which measured rho(L, s_p) = +0.317
at 650M with 17/20 proteins positive. S1 is only motivated if that correlation is what
makes `off_manifold` LOSE at 650M (§56: adding the density selection to the corrected arm
costs 3.69 pLDDT and 0.037 pTM). This asks it directly and paired:

    per protein:  x = rho(L, s_p)   (§74, this protein, signed for ITS OWN direction)
                  y = mean pLDDT(off_manifold) - mean pLDDT(random)   (same protein)

**If x predicts y, the host inversion has a mechanism and S1 is motivated. If it does not,
the inversion is not contamination from `s_p` and S1 loses its motivation** -- which is
the outcome to report rather than to work around.

Three things this is careful about:

  * **The sign of s_p follows the protein's own steering direction.** §74 computed
    `s_up = cos(h, +v)` for every protein, but `run_steering` draws `up` starts from
    `heldout` and `down` starts from `heldout_high` (run_steering.py:3087), and
    `s_p = cos(h, sigma*v)`, so for a `down` protein the correct value is `-rho_L_s_up`.
    Using the unsigned column would scramble half the sample.
  * **Pool identity is reconstructed, then verified.** §74's 20 proteins are
    `(heldout + heldout_high)[rng(seed).permutation(80)][:20]`; the ids collide between the
    two lists (both start at "0"), which already produced one bug in §72, so the protein is
    keyed by (direction, id) and the reconstruction is checked against the per-protein
    length recorded in §74's CSV.
  * **Never pooled over alpha** (the §51 rule), and the penalty is taken within the
    CORRECTED arm, because that is the arm §56's cost was measured in.

Free: no GPU, no model, no generation -- §74's CSV and the finished 650M runs on disk.

Usage:
  python scripts/adhoc_s1_precheck.py --resid-csv <dir>/resid_scores_650m.csv \
      --contrast <...>/gravy_contrast.json --runs-root <...>/esm650m_1b_stream_d24_steer \
      --out <dir>
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, pearsonr

# the matched (off_manifold, random) pairs that exist at 650M on the 1B prior
PAIRS = [
    ("steering_diffmean_hydro_hre_off_manifold_gravy_r10_f1_n20_650m1b",
     "steering_diffmean_hydro_hre_random_gravy_r10_f1_n20_650m1b", "r10_f1"),
    ("steering_diffmean_hydro_hre_off_manifold_gravy_r10_f2.5_n20_650m1b",
     "steering_diffmean_hydro_hre_random_gravy_r10_f2.5_n20_650m1b", "r10_f2.5"),
    ("steering_diffmean_hydro_hre_off_manifold_gravy_r10_f5_n20_650m1b",
     "steering_diffmean_hydro_hre_random_gravy_r10_f5_n20_650m1b", "r10_f5"),
    ("steering_diffmean_hydro_hre_off_manifold_gravy_r10_f10_n20_650m1b",
     "steering_diffmean_hydro_hre_random_gravy_r10_f10_n20_650m1b", "r10_f10"),
    ("steering_diffmean_hydro_hre_off_manifold_gravy_r8_t4_n20_650m1b",
     "steering_diffmean_hydro_hre_random_gravy_r8_t4_n20_650m1b", "r8_t4"),
    ("steering_diffmean_hydro_hre_off_manifold_gravy_r8_t4_n20_650m1b_a7",
     "steering_diffmean_hydro_hre_random_gravy_r8_t4_n20_650m1b_a7", "r8_t4_a7"),
]


def load_fold(run: Path) -> dict:
    """(init_sequence_id, direction, alpha, corrected) -> mean pLDDT over that cell."""
    main = {r["sample_id"]: r for r in csv.DictReader(open(run / "expB_diffmean_gravy.csv"))}
    acc = defaultdict(list)
    with open(run / "fold_confidence.csv") as fh:
        for f in csv.DictReader(fh):
            m = main.get(f["sample_id"])
            if not m or not f.get("plddt"):
                continue
            acc[(m["init_sequence_id"], f["direction"], float(f["alpha"]),
                 f["corrected"] == "True")].append(float(f["plddt"]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resid-csv", required=True, help="§74's resid_scores_650m.csv")
    ap.add_argument("--contrast", required=True)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--seed", type=int, default=0, help="§74's protein-draw seed")
    ap.add_argument("--n-seqs", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    gd = json.loads(Path(args.contrast).read_text())
    heldout = list(gd["heldout"])
    heldout_high = list(gd.get("heldout_high") or [])
    pool = heldout + heldout_high
    rng = np.random.default_rng(args.seed)
    picks = rng.permutation(len(pool))[:args.n_seqs]

    rows = list(csv.DictReader(open(args.resid_csv)))
    if len(rows) != len(picks):
        raise SystemExit(f"§74 CSV has {len(rows)} proteins, reconstruction has "
                         f"{len(picks)} -- seed or pool mismatch")

    # reconstruct (direction, id) per §74 protein and VERIFY against the recorded length
    prot = []
    for row, idx in zip(rows, picks):
        rec = pool[idx]
        direction = "up" if idx < len(heldout) else "down"
        seq = rec["sequence"] if isinstance(rec, dict) else rec
        if len(seq) != int(row["L"]):
            raise SystemExit(f"protein {row['seq']}: §74 recorded L={row['L']} but the "
                             f"reconstructed pool entry has len={len(seq)}")
        sigma = 1.0 if direction == "up" else -1.0
        prot.append({"seq_idx": int(row["seq"]), "id": str(rec["id"]),
                     "direction": direction, "L": int(row["L"]),
                     # s_p = cos(h, sigma*v): a `down` start flips §74's s_up column
                     "rho_L_s": sigma * float(row["rho_L_s_up"]),
                     "rho_L_s_up_raw": float(row["rho_L_s_up"]),
                     "rho_resid_s": sigma * float(row["rho_resid_s_up"]),
                     "rho_L_pppl": float(row["rho_L_pppl"])})
    print(f"[S1] reconstructed {len(prot)} proteins "
          f"({sum(p['direction'] == 'up' for p in prot)} up / "
          f"{sum(p['direction'] == 'down' for p in prot)} down), lengths verified")

    root = Path(args.runs_root)
    out_rows, summary = [], {}
    for off_name, rnd_name, label in PAIRS:
        off_dir, rnd_dir = root / off_name, root / rnd_name
        if not (off_dir / "fold_confidence.csv").exists() or \
           not (rnd_dir / "fold_confidence.csv").exists():
            print(f"[S1] skip {label}: missing fold_confidence.csv")
            continue
        off, rnd = load_fold(off_dir), load_fold(rnd_dir)
        alphas = sorted({k[2] for k in off} & {k[2] for k in rnd})
        print(f"\n==== {label}: alphas {alphas} ====")
        print(f"{'alpha':>6} {'n':>4} {'mean penalty':>13} {'rho(rho_Ls, pen)':>17} "
              f"{'p':>8} {'pearson':>8}")
        for a in alphas:
            xs, ys, ids = [], [], []
            for p in prot:
                k = (p["id"], p["direction"], a, True)   # corrected arm (§56's arm)
                if k in off and k in rnd:
                    xs.append(p["rho_L_s"]); ys.append(off[k] - rnd[k]); ids.append(p)
            if len(xs) < 6:
                print(f"{a:>6.2f} {len(xs):>4}   too few matched proteins")
                continue
            xs, ys = np.array(xs), np.array(ys)
            sr = spearmanr(xs, ys)
            pr = pearsonr(xs, ys)
            summary[f"{label}/a{a}"] = {
                "n": int(len(xs)), "mean_penalty": float(ys.mean()),
                "sd_penalty": float(ys.std(ddof=1)),
                "spearman": float(sr.statistic), "p_spearman": float(sr.pvalue),
                "pearson": float(pr.statistic)}
            print(f"{a:>6.2f} {len(xs):>4} {ys.mean():+13.2f} {sr.statistic:+17.3f} "
                  f"{sr.pvalue:8.3f} {pr.statistic:+8.3f}")
            for p, x, y in zip(ids, xs, ys):
                out_rows.append({"cell": label, "alpha": a, "seq_idx": p["seq_idx"],
                                 "id": p["id"], "direction": p["direction"], "L": p["L"],
                                 "rho_L_s": x, "penalty_plddt": y})

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if out_rows:
        with open(out / "s1_precheck.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out_rows[0])); w.writeheader()
            w.writerows(out_rows)

    # One combined reading, stratified by cell so it is not a pooled correlation: average
    # the per-cell Spearmans, and report how many of them are negative (the S1 direction --
    # more s_p contamination => bigger penalty => rho should be NEGATIVE if the penalty is
    # driven by s_p alignment).
    if summary:
        vals = np.array([v["spearman"] for v in summary.values()])
        print(f"\n==== combined over {len(vals)} (cell, alpha) cells ====")
        print(f"mean Spearman(rho(L,s_p), off_manifold penalty) = {vals.mean():+.3f} "
              f"(sd {vals.std(ddof=1):.3f}, range {vals.min():+.3f}..{vals.max():+.3f})")
        print(f"cells with the S1-predicted negative sign: {(vals < 0).sum()}/{len(vals)}")
        print(f"mean penalty over cells: "
              f"{np.mean([v['mean_penalty'] for v in summary.values()]):+.2f} pLDDT")
        print("\nreading: a correlation near zero means the 650M inversion is NOT "
              "contamination\nfrom s_p, and S1 loses its motivation. Counter-evidence to "
              "keep in view either way:\n`relatedness` costs only ~-0.8 pLDDT at 650M while "
              "`off_manifold` costs ~-4.5, and pure\ncontamination cannot make the "
              "contaminated rule worse than its source.")
    (out / "s1_precheck_summary.json").write_text(json.dumps(
        {"n_proteins": len(prot), "cells": summary,
         "proteins": prot}, indent=2))
    print(f"\n[S1] wrote {out}/s1_precheck_summary.json")


if __name__ == "__main__":
    main()
