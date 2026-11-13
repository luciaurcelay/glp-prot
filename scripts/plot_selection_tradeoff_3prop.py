#!/usr/bin/env python
"""GPS against the two standard decoders, on the trade-off plane, three properties.

The claim being drawn: at the SAME property change, GPS (`off_manifold` site selection +
the GLP correction) folds better than what the literature does -- uniform random masking
with no correction, and Huang et al.'s own `relatedness` rule with no correction. So the
figure has to show the trade-off itself, with property change on x and foldability on y,
because the result is the VERTICAL GAP between curves at a fixed x. A forest plot of
margins states that gap; this shows where it comes from.

Each arm contributes one point per (R, T) cell of Huang et al.'s 3x3 budget grid and per
alpha, so up to 18 points, and the line through them is the FRONTIER -- the best
foldability reachable at or above a given property change. The frontier is non-increasing
by construction: buying more property costs structure, and the question is only which arm
pays less for it.

Three panels, one per property, because the x units are not commensurable (a GRAVY delta
is ~0.02 where a Guruprasad index delta is ~2.7). y IS shared in meaning: pLDDT points.

What this figure is not: an interval. The frontier is a max over ~18 noisy cell means, so
every absolute level is biased upward and the eye cannot tell a real gap from a lucky
cell. `plot_hre_matched_efficacy.py` is the version with the bootstrap and the paper
should quote ITS numbers; this one shows the shape those numbers summarise.

Usage (CPU):
  python scripts/plot_selection_tradeoff_3prop.py
  python scripts/plot_selection_tradeoff_3prop.py --metric ptm --out /tmp/t.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: F401,E402

import plot_hre_matched_efficacy as hre  # noqa: E402
from glp_plm.experiments import style  # noqa: E402

PROPERTIES = [("gravy", "hydrophobicity (GRAVY)"),
              ("charge", "net charge (per residue)"),
              ("instability", "instability (Guruprasad)")]

#: (rule, corrected, label, colour, marker). The light steps of the repo's own orange and
#: pink ramps. Checked, not eyeballed: on an OKLab port of the palette validator the pair
#: (ORANGE_MID, PURPLE_LIGHT) separates by only dE 7.8 under tritanopia, below the 8
#: floor; the light steps used here reach 14.7, and every other pair clears it too. The
#: markers differ as well, so identity never rests on colour alone.
ARMS = [
    ("random", False, "random + naive", style.MUTED, "D"),
    ("relatedness", False, "relatedness + naive", style.ORANGE_LIGHT, "o"),
    ("off_manifold", True, "GPS (ours)", style.PURPLE_LIGHT, "s"),
]
#: Every arm `--arms` can name, keyed `rule:naive|corr`. The default three above are the
#: literature comparison this figure was built for. `random:corr` is here because on a
#: host where `relatedness` was never generated it is the arm that isolates the SELECTION
#: half -- GPS minus it is selection with the correction held fixed, which is the contrast
#: plot_hre_matched_efficacy.py regresses. It is NOT in the default set: adding a fourth
#: curve to the committed figure would change what that figure claims.
ARM_REGISTRY = {
    "random:naive": ("random", False, "random + naive", style.MUTED, "D"),
    "relatedness:naive": ("relatedness", False, "relatedness + naive",
                          style.ORANGE_LIGHT, "o"),
    "off_manifold:corr": ("off_manifold", True, "GPS (ours)", style.PURPLE_LIGHT, "s"),
    "random:corr": ("random", True, "random + corrected", style.ORANGE_DARK, "v"),
    "off_manifold:naive": ("off_manifold", False, "off-manifold + naive",
                           style.PURPLE_DARK, "^"),
}


def arm_points(data, rule: str, arm: bool, inits: list) -> list:
    """(efficacy, metric) for every (cell, alpha) this arm has on disk."""
    pts = []
    for _cell, by_arm in data.get(rule, {}).items():
        d = by_arm.get(arm)
        if not d:
            continue
        p = hre.cell_point(d, inits)
        if p:
            pts.append(p)
    return pts


def frontier_on(pts: list, xs) -> np.ndarray:
    """Best y reachable at or above each target in `xs`; NaN where none reaches it.

    Evaluated on a GIVEN grid rather than the arm's own range, because the bootstrap
    needs every draw on the same x so percentiles are taken down a column.
    """
    return np.array([max((p[1] for p in pts if p[0] >= x), default=np.nan) for x in xs])


def frontier_band(data, inits: list, xs, n_boot: int, seed: int, min_defined=0.95):
    """{arm_key: (lo, hi)} -- a coherent bootstrap of each arm's frontier over `xs`.

    One resample of the init proteins is applied to EVERY arm in the same draw, so the
    vertical gap between two curves is paired on proteins and the large protein-to-protein
    variance cancels out of it rather than being counted twice. Columns where fewer than
    `min_defined` of draws reach the target are returned as NaN: a band drawn there would
    be summarising a changing subset of draws, not an interval.
    """
    rng = np.random.default_rng(seed)
    keys = [(r, c) for r, c, _, _, _ in ARMS]
    draws = {k: [] for k in keys}
    for _ in range(n_boot):
        sample = list(rng.choice(inits, size=len(inits), replace=True))
        for rule, corrected in keys:
            pts = arm_points(data, rule, corrected, sample)
            draws[(rule, corrected)].append(frontier_on(pts, xs) if pts
                                            else np.full(len(xs), np.nan))
    out = {}
    for k, ds in draws.items():
        a = np.vstack(ds)
        ok = np.mean(np.isfinite(a), axis=0) >= min_defined
        lo = np.nanpercentile(a, 2.5, axis=0)
        hi = np.nanpercentile(a, 97.5, axis=0)
        out[k] = (np.where(ok, lo, np.nan), np.where(ok, hi, np.nan))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="plddt", choices=["plddt", "ptm"])
    ap.add_argument("--alphas", default="1,5")
    ap.add_argument("--n-boot", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steer-root", default=None,
                    help="the host's steering tree (default: the 8M/500M one)")
    ap.add_argument("--name-tag", default="", help="run-dir suffix, e.g. _650m")
    ap.add_argument("--cells", default=None, help="RxT subset, e.g. 4x8,8x4,16x2")
    ap.add_argument("--properties", default=None,
                    help="comma-separated subset of gravy,charge,instability -- for a "
                         "host where only some were generated. A missing property would "
                         "otherwise draw an empty panel with full axes.")
    ap.add_argument("--arms", default=None,
                    help="comma-separated ARM_REGISTRY keys (rule:naive|corr). Default "
                         "is the committed three-arm literature comparison.")
    ap.add_argument("--out", default="docs/figures/selection_tradeoff_3prop.png")
    args = ap.parse_args()

    from pathlib import Path as _P
    if args.steer_root:
        hre.STEER_ROOT = _P(args.steer_root)
    hre.NAME_TAG = args.name_tag
    if args.cells:
        cs = [tuple(int(v) for v in c.strip().lower().split("x"))
              for c in args.cells.split(",")]
        if any(len(c) != 2 for c in cs):
            raise SystemExit(f"--cells wants RxT pairs, got: {args.cells}")
        hre.CELLS[:] = cs
    if args.properties:
        want = [w.strip() for w in args.properties.split(",")]
        known = {p for p, _ in PROPERTIES}
        if set(want) - known:
            raise SystemExit(f"unknown propert(ies): {sorted(set(want) - known)}")
        PROPERTIES[:] = [(p, l) for p, l in PROPERTIES if p in want]
    if args.arms:
        keys = [k.strip() for k in args.arms.split(",")]
        unknown = [k for k in keys if k not in ARM_REGISTRY]
        if unknown:
            raise SystemExit(f"unknown arm(s): {unknown}; "
                             f"known: {sorted(ARM_REGISTRY)}")
        ARMS[:] = [ARM_REGISTRY[k] for k in keys]

    style.apply_style()
    mlab = {"plddt": "pLDDT", "ptm": "pTM"}[args.metric]
    alphas = tuple(float(a) for a in args.alphas.split(","))

    # No hand-placed fig.legend / fig.text anywhere below: style.save_fig calls
    # fig.tight_layout(), which discards subplots_adjust and leaves figure-level artists
    # sitting on top of the axes. Everything that must not collide lives INSIDE an axes.
    # 12.8 is kept exactly for the committed three-panel figure rather than recomputed
    # from a per-panel width, so that call still renders byte-for-byte.
    width = 12.8 if len(PROPERTIES) == 3 else 4.3 * len(PROPERTIES) + 0.1
    fig, axes = plt.subplots(1, len(PROPERTIES), figsize=(width, 4.4))
    # squeeze=False would change the committed 3-panel call's indexing; atleast_1d keeps
    # `axes[0]` meaning the first panel for one panel and for three.
    axes = np.atleast_1d(axes)

    for ax, (prop, label) in zip(axes, PROPERTIES):
        hre.PROP = prop
        hre.DELTA_COL = f"delta_{hre.PROPS[prop][1]}"
        data, _comp, inits = hre.load(args.metric, alphas)
        inits = sorted(inits)

        # One x grid shared by every arm in this panel, so the bands are comparable
        # column by column and the bootstrap can take percentiles down each column.
        allp = {(r, c): arm_points(data, r, c, inits) for r, c, _, _, _ in ARMS}
        flat = [p for v in allp.values() for p in v]
        xs = np.linspace(min(p[0] for p in flat), max(p[0] for p in flat), 200)
        band = frontier_band(data, inits, xs, args.n_boot, args.seed)

        for rule, corrected, albl, col, mk in ARMS:
            pts = allp[(rule, corrected)]
            arm_tag = "corr" if corrected else "naive"
            if not pts:
                print(f"  {prop:>12} {rule:>12}/{arm_tag}: NO CELLS ON DISK")
                continue
            # Faint on purpose. These are MARGINAL intervals, and their width is
            # dominated by protein-to-protein variance, which is common to all three arms
            # -- so they overlap heavily even where the PAIRED difference is significant
            # (+1.78 to +3.72 pLDDT, all three properties). They show each frontier's own
            # precision, never the comparison; the test is in
            # plot_hre_matched_efficacy.py and the caption must say so.
            lo, hi = band[(rule, corrected)]
            ax.fill_between(xs, lo, hi, color=col, alpha=0.10, lw=0, zorder=1)
            fy = frontier_on(pts, xs)
            ax.plot(xs, fy, color=col, lw=2.6, zorder=3, solid_joinstyle="round",
                    label=albl if ax is axes[0] else None)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], mk, ms=4, color=col,
                    alpha=0.3, zorder=2, linestyle="none")
            # Where the curve stops is a RESULT, not the end of the drawing: no cell of
            # this arm reaches any further property change, so the frontier is undefined
            # past it. Capped and labelled, or a reader reads it as a plotting artifact.
            xmax = max(p[0] for p in pts)
            ymax = frontier_on(pts, [xmax])[0]
            ax.plot([xmax], [ymax], "o", ms=7, color=style.SURFACE,
                    markeredgecolor=col, markeredgewidth=2.2, zorder=4)
            print(f"  {prop:>12} {rule:>12}/{arm_tag}: {len(pts):2d} cells, "
                  f"eff {min(p[0] for p in pts):+.3f}..{max(p[0] for p in pts):+.3f}, "
                  f"{mlab} {min(p[1] for p in pts):.1f}..{max(p[1] for p in pts):.1f}")

        ax.set_title(label, fontsize=10.5, color=style.INK, pad=8)
        ax.set_xlabel("property change (up minus down, attributable)",
                      fontsize=9.5, color=style.SECONDARY)
        ax.grid(color=style.GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("bottom", "left"):
            ax.spines[sp].set_color(style.MUTED)
        ax.tick_params(colors=style.MUTED, labelsize=9)

    axes[0].set_ylabel(f"{mlab} of the generated sequences", fontsize=10,
                       color=style.SECONDARY)
    # Upper right, not lower left: every frontier descends left-to-right, so the
    # top-right corner is the one region of the panel no curve enters. A figure-level
    # legend is not an option -- style.save_fig's tight_layout ignores it and parks it on
    # the axes.
    axes[0].legend(loc="upper right", frameon=False, fontsize=9, handlelength=1.6,
                   borderpad=0.2, labelspacing=0.35)
    fig.suptitle("Property change against foldability: GPS vs the standard decoders\n"
                 "points = cells of Huang et al.'s R x T grid; line = best " + mlab +
                 " reachable at or above a given property change;\n"
                 "open circle = furthest property change any cell of that arm reaches.  "
                 "GPS = off-manifold selection + GLP correction"
                 # The gloss names only the arms actually drawn. With --arms it is not
                 # the committed three, and a legend entry for a curve that is not on
                 # the panel is exactly the stale-claim-in-a-PNG failure the project
                 # has already hit once.
                 + (";  relatedness = Huang et al." if any(
                     r == "relatedness" for r, _, _, _, _ in ARMS) else "") + "\n"
                 "faint band = each frontier's own 95% CI (marginal, not the comparison)",
                 fontsize=11.5, color=style.INK)
    out = style.save_fig(fig, args.out)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
