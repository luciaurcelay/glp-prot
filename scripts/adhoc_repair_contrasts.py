#!/usr/bin/env python
"""GPS-R and GPS-I: do the two repair contrasts move both axes, or only ride the line?

§38.6 lays out a 2x2 of what a per-residue score can condition on -- whether the push has
been applied, and whether the correction has. `gain` is one contrast of that square (what
the edit buys on the property); `repair` is what the correction buys at a position, and
`interaction` is how much MORE it buys BECAUSE the push happened. GPS-I is the only rule
on this branch that cannot be computed without a generative model at all: a covariance can
score typicality, but it cannot map an off-manifold activation back, and the mapped-back
distribution is exactly what is being differenced.

Both cells ran on the standard landscape cell (gravy, R8 x T4, 20 held-out starts per
direction, alphas 0/1/5), so they are directly comparable to the rules already in
`plot_selector_landscape.py` and this script reuses that registry rather than its own.

The verdict this script computes is NOT "is it above random". Selection gain is partly a
trade -- a rule that steers less also damages less -- so height alone is not a result
(§42.1). The question is whether a rule sits ABOVE the trade-off line the other rules
already define. So:

  1. Paired contrasts vs uniform random on both axes, coherent bootstrap over the shared
     init proteins (the same resamples drive every arm, so the differences are paired and
     the large protein-to-protein variance cancels).
  2. Residual above the trade-off LINE, fitted by OLS over the PRE-EXISTING selectors
     only (the count is printed). Holding the new cells out of their own reference is the point: a line
     fitted through them would be partly fitted to the thing being tested. The line is
     refitted inside every resample, so its own uncertainty is in the interval.

Degenerate rows leave through the shared gate in `glp_plm.eval.steering_properties` and
nowhere else; foldability is absolute pLDDT/pTM of the clean rows and is never a filter
(CLAUDE.md finding 4).

Usage:
    python scripts/adhoc_repair_contrasts.py
    python scripts/adhoc_repair_contrasts.py --metric ptm --boot 10000
"""
from __future__ import annotations

import argparse

import numpy as np

import _bootstrap  # noqa: F401

from plot_nu_tradeoff import load, per_init, ci
from plot_selector_landscape import ARMS

#: The two cells under test. Everything else in ARMS is the reference set.
NEW = ["GPS-R repair", "GPS-I interaction"]
BASE = "random"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="plddt", choices=["plddt", "ptm"])
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    arms = {}
    for label, run_dir, _ in ARMS:
        d = load(run_dir)
        if d is None:
            print(f"[repair] MISSING {label}: {run_dir}")
            continue
        arms[label] = per_init(d)
    missing = [n for n in NEW if n not in arms]
    if missing:
        raise SystemExit(f"[repair] the cells under test are absent: {missing}")

    shared = None
    for d in arms.values():
        shared = d.index if shared is None else shared.intersection(d.index)
    shared = np.array(sorted(shared))
    names = list(arms)
    cols = {n: arms[n].loc[shared, ["eff", args.metric]].to_numpy(float) for n in names}

    rng = np.random.default_rng(args.seed)
    draws = {n: np.empty((args.boot, 2)) for n in names}
    for b in range(args.boot):
        idx = rng.integers(0, len(shared), len(shared))
        for n in names:
            draws[n][b] = np.nanmean(cols[n][idx], axis=0)
    means = {n: np.nanmean(cols[n], axis=0) for n in names}

    print(f"\n=== GPS-R / GPS-I, gravy r8_t4_n20, corrected arm, {args.metric}")
    print(f"=== n={len(shared)} paired inits, {args.boot} coherent resamples")

    # ---- 1. paired against uniform random ------------------------------------------
    print(f"\n-- paired vs {BASE}")
    for n in NEW:
        de = draws[n][:, 0] - draws[BASE][:, 0]
        dm = draws[n][:, 1] - draws[BASE][:, 1]
        print(f"{n:20s} d(eff) {de.mean():+.3f} [{ci(de)[0]:+.3f},{ci(de)[1]:+.3f}]"
              f"   d({args.metric}) {dm.mean():+.3f} "
              f"[{ci(dm)[0]:+.3f},{ci(dm)[1]:+.3f}]")

    # ---- 2. residual above the trade-off line ---------------------------------------
    ref = [n for n in names if n not in NEW]
    print(f"\n-- residual above the trade-off line (OLS over the {len(ref)} other rules,")
    print("   refitted in every resample so the line's own uncertainty is included)")
    x0 = np.array([means[n][0] for n in ref])
    y0 = np.array([means[n][1] for n in ref])
    slope, intercept = np.polyfit(x0, y0, 1)
    print(f"   point-estimate line: {args.metric} = {intercept:+.2f} "
          f"{slope:+.2f} * efficacy   (over {len(ref)} rules)")

    resid = {n: np.empty(args.boot) for n in NEW}
    for b in range(args.boot):
        xb = np.array([draws[n][b, 0] for n in ref])
        yb = np.array([draws[n][b, 1] for n in ref])
        s, i0 = np.polyfit(xb, yb, 1)
        for n in NEW:
            resid[n][b] = draws[n][b, 1] - (i0 + s * draws[n][b, 0])
    for n in NEW:
        pt = means[n][1] - (intercept + slope * means[n][0])
        lo, hi = ci(resid[n])
        verdict = "ABOVE the line" if lo > 0 else ("BELOW the line" if hi < 0
                                                   else "on the line")
        print(f"{n:20s} {pt:+7.3f} [{lo:+.3f},{hi:+.3f}]   {verdict}")

    print("\n-- 'on the line' is the discard: the rule bought foldability only by giving")
    print("-- up property, at the same exchange rate every other rule already offers.")


if __name__ == "__main__":
    main()
