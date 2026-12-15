#!/usr/bin/env python
"""S3 (§76): `off_manifold` with shared-t against its own per-position-t parent, and
against the `random` reference, at both hosts.

The three runs per host are the SAME cell (r10, f=2.5%, alphas 0/1/5, both arms, both
directions, 20 held-out starts, t_start 0.7, seed 0, 1B prior); the shared-t run differs
from its parent only in `--density-shared-t`. So every comparison here is paired by
(init_sequence_id, direction, alpha, corrected) and the pairing is exact.

What is reported, and why in this shape:

  * **Paired per init, never a group mean.** The arms also survive at different rates, so a
    difference of means over unequal row sets is not the contrast anyone wants.
  * **Gated and ungated** (§13 finding 6). The gate is imported from
    `steering_properties.is_degenerate_row` -- the one definition -- never reimplemented.
  * **Pass rates as OUTCOMES, never as a filter** (§13 finding 4): a pLDDT cut keeps 87% of
    degenerate sequences and 12% of clean ones, so filtering then comparing is
    survivor-biased. `frac_degenerate` is printed beside each cell instead.
  * **Both axes**, because the §41 criterion is that a method must move property AND
    foldability. Efficacy is `steering_attributable` (differenced against that arm's own
    alpha=0 run), never the raw corrected-vs-naive gap (§13 finding 1).
  * Single-seed pLDDT margins under ~3 points are directions, not findings (between-run
    SD = 2.31, §62). The script prints that reminder next to every margin it computes.

Usage:
  python scripts/adhoc_s3_sharedt_compare.py --runs-root <...> --out <dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from glp_plm.eval.steering_properties import is_degenerate_row  # noqa: E402

BETWEEN_RUN_SD = 2.31   # §62: single-seed pLDDT margins under ~3 are directions

HOSTS = {
    "8m": ("esm8m_1b_stream_d24_steer",
           "steering_diffmean_hydro_hre_off_manifold_gravy_r10_f2.5_n20_8m1b_prior1b",
           "steering_diffmean_hydro_hre_off_manifold_gravy_r10_f2.5_n20_8m1b_prior1b_sharedt",
           "steering_diffmean_hydro_hre_random_gravy_r10_f2.5_n20_8m1b_prior1b"),
    "650m": ("esm650m_1b_stream_d24_steer",
             "steering_diffmean_hydro_hre_off_manifold_gravy_r10_f2.5_n20_650m1b",
             "steering_diffmean_hydro_hre_off_manifold_gravy_r10_f2.5_n20_650m1b_sharedt",
             "steering_diffmean_hydro_hre_random_gravy_r10_f2.5_n20_650m1b"),
}


def load(run: Path) -> dict:
    """(init, direction, alpha, corrected) -> row, with fold + degeneracy attached."""
    main = {r["sample_id"]: r
            for r in csv.DictReader(open(run / "expB_diffmean_gravy.csv"))}
    out = {}
    for f in csv.DictReader(open(run / "fold_confidence.csv")):
        m = main.get(f["sample_id"])
        if not m or not f.get("plddt"):
            continue
        row = dict(m)
        row.update({"plddt": float(f["plddt"]), "ptm": float(f["ptm"]),
                    "direction": f["direction"]})
        row["degenerate"] = is_degenerate_row(row)
        out[(m["init_sequence_id"], f["direction"], float(f["alpha"]),
             f["corrected"] == "True")] = row
    return out


def paired(a: dict, b: dict, key: str, gated: bool, alpha: float, corrected: bool):
    """b - a over the cells both runs have, optionally dropping degenerate rows."""
    da, db = [], []
    for k in set(a) & set(b):
        if k[2] != alpha or k[3] != corrected:
            continue
        ra, rb = a[k], b[k]
        if gated and (ra["degenerate"] or rb["degenerate"]):
            continue
        da.append(float(ra[key])); db.append(float(rb[key]))
    if len(da) < 4:
        return None
    da, db = np.array(da), np.array(db)
    d = db - da
    try:
        p = float(wilcoxon(db, da).pvalue)
    except ValueError:        # all differences zero
        p = 1.0
    return {"n": len(d), "mean_a": float(da.mean()), "mean_b": float(db.mean()),
            "delta": float(d.mean()), "sd": float(d.std(ddof=1)),
            "se": float(d.std(ddof=1) / np.sqrt(len(d))), "p": p}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    root = Path(args.runs_root)
    summary = {}
    for host, (fam, parent, sharedt, rand) in HOSTS.items():
        runs = {}
        for tag, name in (("parent", parent), ("sharedt", sharedt), ("random", rand)):
            d = root / fam / name
            if not (d / "fold_confidence.csv").exists():
                print(f"[{host}] missing fold for {tag}: {name}")
                continue
            runs[tag] = load(d)
        if "sharedt" not in runs or "parent" not in runs:
            continue

        print(f"\n{'=' * 78}\n==== {host}: off_manifold shared-t vs per-position-t parent "
              f"====\n{'=' * 78}")
        for gated in (False, True):
            tag = "gated" if gated else "ungated"
            print(f"\n---- {tag} ----")
            print(f"{'alpha':>6} {'arm':>10} {'contrast':>18} {'n':>4} "
                  f"{'pLDDT a':>8} {'pLDDT b':>8} {'delta':>7} {'+-SE':>6} {'p':>7} | "
                  f"{'pTM d':>7} {'degen a':>8} {'degen b':>8}")
            for alpha in (0.0, 1.0, 5.0):
                for corrected in (False, True):
                    for base, lab in (("parent", "sharedt-parent"),
                                      ("random", "sharedt-random")):
                        if base not in runs:
                            continue
                        r = paired(runs[base], runs["sharedt"], "plddt", gated,
                                   alpha, corrected)
                        if r is None:
                            continue
                        t = paired(runs[base], runs["sharedt"], "ptm", gated,
                                   alpha, corrected)
                        dg_a = np.mean([v["degenerate"] for k, v in runs[base].items()
                                        if k[2] == alpha and k[3] == corrected])
                        dg_b = np.mean([v["degenerate"] for k, v in runs["sharedt"].items()
                                        if k[2] == alpha and k[3] == corrected])
                        summary[f"{host}/{tag}/a{alpha}/"
                                f"{'corr' if corrected else 'naive'}/{lab}"] = {
                            "plddt": r, "ptm": t,
                            "frac_degenerate_a": float(dg_a),
                            "frac_degenerate_b": float(dg_b)}
                        print(f"{alpha:>6.1f} {'corrected' if corrected else 'naive':>10} "
                              f"{lab:>18} {r['n']:>4} {r['mean_a']:>8.2f} "
                              f"{r['mean_b']:>8.2f} {r['delta']:>+7.2f} "
                              f"{r['se']:>6.2f} {r['p']:>7.3f} | "
                              f"{t['delta']:>+7.3f} {dg_a:>8.3f} {dg_b:>8.3f}")
        print(f"\n  reminder: between-run SD is {BETWEEN_RUN_SD} pLDDT (§62), so a "
              f"single-seed margin under ~3 is a direction, not a finding.")
        print("  frac_degenerate is an OUTCOME; no row was dropped on pLDDT (§13 f.4).")

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "s3_sharedt_compare.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[S3] wrote {out}/s3_sharedt_compare.json")


if __name__ == "__main__":
    main()
