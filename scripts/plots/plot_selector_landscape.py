#!/usr/bin/env python
"""Every selection rule this branch has run, on one cell: efficacy against foldability.

The branch has accumulated fifteen selectors across four separate sweeps (§38 the grid,
§39 the lambda axis, §40 the nu axis, §45 the two repair contrasts) and they have never
been read side by side, because each sweep plotted its own axis. They are all on the SAME
cell -- gravy, R8 x T4, 20
held-out starts per direction, alphas 0/1/5, corrected arm -- so a single scatter is
legitimate here and would not be across cells.

What the scatter is for: GPS has to move BOTH axes (steering_history.md §41). This figure
is the plane those two axes span, so "moves one" and "moves both" are a position in it
rather than a claim. x is efficacy, y is fold confidence, and the reference lines are
uniform `random` on each -- the quadrant up and to the right of their crossing is the only
one that satisfies the criterion.

Two families and three singletons, kept visually distinct because they are not comparable
in the same way. The nu family (gain + nu*z(density)) and the lambda family
(rank_property + lambda*rank_density) are each a one-parameter path between two existing
rules, so their points are JOINED -- the line is the family, and a point off it would be
the interesting thing. `random`, `relatedness` and `off_manifold` are endpoints or
controls and stand alone. Note that the two families share an endpoint: off_manifold is
both nu->inf and lambda->inf, so it is drawn once and both paths run into it.

Three things the reader has to know, all inherited from the sweeps this pools:

  - Efficacy is per-arm steering-attributable and DIRECTION-SIGNED: each alpha=5 row is
    differenced against the same arm's own alpha=0 row on the same init protein (§13
    finding 1 -- the correction moves GRAVY by +1.15 on its own), and `down` is
    sign-flipped so both directions count success positively.
  - Foldability is the ABSOLUTE pLDDT of the steered output, never a filter: degenerate
    rows leave through the shared composition gate only (§13 finding 4).
  - Intervals are a COHERENT bootstrap over init proteins -- one resample of the init ids
    applied to every arm at once -- so the differences against random are paired on
    proteins and the large protein-to-protein variance cancels out of them.

What this figure deliberately does NOT do is rank the rules by height. The selection gain
is partly a trade (off_manifold steers somewhat less than random), so the defensible
comparison is the matched-efficacy regression in §39.1/§38.3, not a y-coordinate. Read
this as the shape of the landscape, and that regression for the verdict.

Usage:
    python scripts/plots/plot_selector_landscape.py
    python scripts/plots/plot_selector_landscape.py --metric ptm --out /tmp/land_ptm.png
"""
from __future__ import annotations

import argparse

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import _bootstrap  # noqa: F401

from plot_nu_tradeoff import RUNS, CELL, load, per_init, bootstrap, ci
from glp_plm.experiments import style

#: (label, run_dir, family). `family` drives colour and whether the point is joined to its
#: neighbours; it is NOT a claim that the families are commensurable with each other.
GAIN = "gain + nu*density"
GPS2 = "GPS-2: density prescreen, then gain"
COMP = "property + lambda*density"
RPR = "GPS-R / GPS-I: repair contrasts"
GPSL = "GPS-L: edit price"
SOLO = "standalone"

ARMS = [
    # the nu family (§40): nu=0 is pure gain, nu->inf IS off_manifold
    (r"gain ($\nu$=0)",    f"{RUNS}/steering_diffmean_hydro_hre_gain_gravy_{CELL}",        GAIN),
    (r"gain $\nu$=0.25",   f"{RUNS}/steering_diffmean_hydro_hre_gain_gravy_{CELL}_nu025",  GAIN),
    (r"gain $\nu$=0.5",    f"{RUNS}/steering_diffmean_hydro_hre_gain_gravy_{CELL}_nu05",   GAIN),
    (r"gain $\nu$=1",      f"{RUNS}/steering_diffmean_hydro_hre_gain_gravy_{CELL}_nu1",    GAIN),
    (r"gain $\nu$=2",      f"{RUNS}/steering_diffmean_hydro_hre_gain_gravy_{CELL}_nu2",    GAIN),
    # GPS-2 (§42.2): the conjunction. m is the pool kept by the density prescreen before
    # gain's expensive forward runs; m=1.0 IS pure gain above, so that cell is its parent
    # and is not repeated here.
    (r"GPS-2 m=0.5",  f"{RUNS}/steering_diffmean_hydro_hre_gain_gravy_{CELL}_m05",  GPS2),
    (r"GPS-2 m=0.25", f"{RUNS}/steering_diffmean_hydro_hre_gain_gravy_{CELL}_m025", GPS2),
    # GPS-R / GPS-I (§45): the two other contrasts of §38.6's push x repair square. Not a
    # family -- they are two separate rules, not a path -- so they are NOT joined.
    ("GPS-R repair",      f"{RUNS}/steering_diffmean_hydro_hre_repair_gravy_{CELL}",      RPR),
    ("GPS-I interaction", f"{RUNS}/steering_diffmean_hydro_hre_interaction_gravy_{CELL}", RPR),
    # the lambda family (§39.1): lambda=0 IS relatedness, lambda->inf IS off_manifold
    (r"composite $\lambda$=1",  f"{RUNS}/steering_diffmean_hydro_hre_composite_gravy_{CELL}",       COMP),
    (r"composite $\lambda$=3",  f"{RUNS}/steering_diffmean_hydro_hre_composite_gravy_{CELL}_lam3",  COMP),
    (r"composite $\lambda$=10", f"{RUNS}/steering_diffmean_hydro_hre_composite_gravy_{CELL}_lam10", COMP),
    # GPS-L (§55): ranks by the EDIT'S price dL, not by where the residue already is, so it
    # is not on either family's path and is not joined to anything. Its own mirror arm
    # (edit_price_hi) is a separate cell and is listed here once it runs.
    ("GPS-L edit price", f"{RUNS}/steering_diffmean_hydro_hre_edit_price_gravy_{CELL}", GPSL),
    # standalone: the control, the published rule, and the shared endpoint of both families
    ("random",       f"{RUNS}/steering_diffmean_hydro_hre_random_gravy_{CELL}",       SOLO),
    ("relatedness",  f"{RUNS}/steering_diffmean_hydro_hre_relatedness_gravy_{CELL}",  SOLO),
    ("off-manifold", f"{RUNS}/steering_diffmean_hydro_hre_off_manifold_gravy_{CELL}", SOLO),
]

FAMILY_STYLE = {
    GAIN: (style.ORANGE_DARK, "o"),
    GPS2: (style.ORANGE_LIGHT, "v"),
    COMP: (style.PURPLE_LIGHT, "^"),
    RPR: (style.PURPLE_MID, "P"),
    GPSL: (style.ORANGE_MID, "X"),
    SOLO: (style.PURPLE_DARK, "D"),
}

#: Hand-placed because the nu path doubles back on itself (that non-monotonicity is §40's
#: finding, not a plotting accident) and auto-placement collides with the joined lines.
LABEL_OFFSET = {
    r"gain ($\nu$=0)": (14, -6, "left"),
    r"gain $\nu$=0.25": (14, 4, "left"),
    r"gain $\nu$=0.5": (-14, 7, "right"),
    r"gain $\nu$=1": (0, 15, "center"),
    r"gain $\nu$=2": (-12, -10, "right"),
    r"composite $\lambda$=1": (16, 2, "left"),
    r"composite $\lambda$=3": (-13, -9, "right"),
    r"composite $\lambda$=10": (-16, -7, "right"),
    r"GPS-2 m=0.5": (-8, 15, "right"),
    r"GPS-2 m=0.25": (2, 16, "left"),
    "GPS-R repair": (0, -18, "center"),
    "GPS-I interaction": (16, 9, "left"),
    "GPS-L edit price": (0, -18, "center"),
    "random": (-11, 6, "right"),
    "relatedness": (13, 0, "left"),
    "off-manifold": (-15, 7, "right"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="plddt", choices=["plddt", "ptm"])
    ap.add_argument("--alpha", type=float, default=5.0,
                    help="which dose the landscape is read at. 5.0 (default) reproduces "
                         "every published verdict; 1.0 is Huang et al.'s own setting and "
                         "§51 forbids assuming the two agree (§83 step 0)")
    ap.add_argument("--out", default="docs/figures/selector_landscape.png")
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    arms, fams = {}, {}
    for label, run_dir, fam in ARMS:
        d = load(run_dir)
        if d is None:
            print(f"[landscape] MISSING {label}: {run_dir}")
            continue
        arms[label], fams[label] = per_init(d, args.alpha), fam

    shared, means, draws = bootstrap(arms, args.metric, args.boot, args.seed)
    base = "random"

    # ---- the table -------------------------------------------------------------------
    print(f"\n=== gravy, cell {CELL}, corrected arm, {args.metric}, alpha={args.alpha}")
    print(f"=== n={len(shared)} paired inits, {args.boot} coherent resamples")
    print(f"{'rule':24s} {'efficacy':>22s} {args.metric:>22s} "
          f"{'d(eff) vs random':>24s} {f'd({args.metric}) vs random':>26s}")
    rows = []
    for label in arms:
        e, m = means[label]
        de = draws[label][:, 0] - draws[base][:, 0]
        dm = draws[label][:, 1] - draws[base][:, 1]
        ec, mc, dec, dmc = (ci(draws[label][:, 0]), ci(draws[label][:, 1]),
                            ci(de), ci(dm))
        both = de.mean() > 0 and dm.mean() > 0
        print(f"{label:24s} {e:+.3f} [{ec[0]:+.3f},{ec[1]:+.3f}] "
              f"{m:7.3f} [{mc[0]:6.3f},{mc[1]:6.3f}] "
              f"{de.mean():+.3f} [{dec[0]:+.3f},{dec[1]:+.3f}] "
              f"{dm.mean():+7.3f} [{dmc[0]:+6.3f},{dmc[1]:+6.3f}]"
              f"{'   <- both axes' if both else ''}")
        rows.append((label, e, m, ec, mc))

    print(f"\n--- 'both axes' marks a POSITIVE POINT ESTIMATE on each against random, which")
    print(f"--- is necessary and nowhere near sufficient: read the intervals, and §39.1's")
    print(f"--- matched-efficacy regression for the verdict. Height here is partly a trade.")

    # ---- the scatter -----------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    for fam in (GAIN, COMP, GPS2):
        pts = [(means[l][0], means[l][1]) for l, _, f in ARMS if f == fam and l in arms]
        # off_manifold is the shared endpoint of both paths: run each family into it.
        if "off-manifold" in arms:
            pts.append((means["off-manifold"][0], means["off-manifold"][1]))
        pts.sort()
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-",
                color=FAMILY_STYLE[fam][0], lw=1.2, alpha=0.45, zorder=1)

    for label, _, fam in ARMS:
        if label not in arms:
            continue
        e, m = means[label]
        color, marker = FAMILY_STYLE[fam]
        # Intervals go in BEHIND everything at low alpha: fifteen rules on one cell means
        # every bar crosses several others, and at full weight they read as the data
        # rather than as its uncertainty. The marker and the label are the foreground.
        ax.errorbar(e, m,
                    xerr=[[e - ci(draws[label][:, 0])[0]], [ci(draws[label][:, 0])[1] - e]],
                    yerr=[[m - ci(draws[label][:, 1])[0]], [ci(draws[label][:, 1])[1] - m]],
                    fmt="none", ecolor=color, elinewidth=0.8, capsize=0, alpha=0.28,
                    zorder=2)
        ax.plot([e], [m], marker, color=color, ms=7, mec="white", mew=0.7, zorder=4)
        dx, dy, ha = LABEL_OFFSET.get(label, (6, 6, "left"))
        # A leader line, because the hand-placed offsets now have to reach further out of
        # the cloud than a label sitting next to its marker could.
        ax.annotate(label, (e, m), textcoords="offset points", xytext=(dx, dy),
                    ha=ha, fontsize=9, color=color, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8),
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.6, alpha=0.45,
                                    shrinkA=1, shrinkB=4))

    ax.axvline(means[base][0], color="0.6", lw=0.9, ls="--", zorder=0)
    ax.axhline(means[base][1], color="0.6", lw=0.9, ls="--", zorder=0)
    ax.annotate("random, both axes", (means[base][0], ax.get_ylim()[0]),
                textcoords="offset points", xytext=(4, 6), fontsize=8, color="0.45")

    ax.set_xlabel("efficacy  (attributable $\\Delta$GRAVY, direction-signed)")
    ax.set_ylabel("fold confidence (pLDDT)" if args.metric == "plddt" else "pTM")
    ax.set_title("Every selection rule on one cell: does any move BOTH axes?\n"
                 f"gravy, {CELL.replace('_', ' ')}, corrected arm, n={len(shared)} paired inits",
                 fontsize=11)

    handles = [plt.Line2D([], [], color=FAMILY_STYLE[f][0], marker=FAMILY_STYLE[f][1],
                          ls="none" if f in (SOLO, RPR) else "-", label=f)
               for f in (GAIN, GPS2, COMP, RPR, SOLO)]
    ax.legend(handles=handles, fontsize=8, loc="lower left", frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"\n[landscape] wrote {args.out}")


if __name__ == "__main__":
    main()
