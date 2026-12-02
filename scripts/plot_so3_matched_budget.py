#!/usr/bin/env python
"""SO3's two remaining figures: the matched-property read, and the cost of rewriting.

Both are presentation cuts of `plot_matched_property.py` (figure c2), and they IMPORT its
loaders -- `load_plane`, `load_deltas`, `crossing` -- so the tie, its interval and its
anchor keep one definition. Nothing here recomputes a statistic; it only draws.

  so3_matched_efficacy.png   foldability against property gain, one path per arm over the
                             edit budgets, with the matched-property tie drawn where it is
                             read: horizontally, from the corrected arm across to the
                             baseline curve.
  so3_fold_budget.png        foldability against edit budget directly -- the same y axis,
                             against the knob instead of against the property. This is the
                             cost side of `so3_property_gain.png`, which is the same grid's
                             benefit side.

TWO ARMS ONLY. c2 also carries GPS-0 (the correction plus density site selection); it is
dropped here because SO3's robust claim is the correction, GPS-0 ran for only two of the
three families, and §56 has it failing at 650M. Run c2 itself for that arm.

WHAT THE TIE IS. Each arm is anchored on its own cheapest valid cell -- one where it
out-steers the baseline at the same budget -- and the baseline curve is interpolated at
that property. The number is pLDDT at equal property change, with the edit ratio beside
it. The frontier is not a max here (c2's plane is per-cell), but the anchor IS chosen on
the data, so quote the interval, never the point alone.

NOT COMPARABLE VERTICALLY. The three families differ in host AND prior budget, and the
levels sit on different foldability floors; the within-panel gap is the comparable thing.

Usage (CPU, no queue):
  python scripts/plot_so3_matched_budget.py
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap  # noqa: F401,E402

from glp_plm.experiments import style  # noqa: E402
from plot_alpha7_families import BASE, GPS_BASE  # noqa: E402
import plot_matched_property as pmp  # noqa: E402
from plot_matched_property import crossing, load_deltas, load_plane  # noqa: E402

ARMS = [(BASE, "baseline (no correction)", (0, (1.6, 1.8)), "D", False),
        (GPS_BASE, "+ GLP correction", "-", "o", True)]

#: THE TWO BUDGET GRIDS, and they do not live on the same hosts.
#:
#: `frac` is the proportional grid -- 10 rounds x {1, 2.5, 5, 10}% of L -- which ran on
#: both 1B-prior families. `rxt` is the ORIGINAL Huang-regime grid, R rounds x T edits per
#: round, nine cells; it ran ONLY against the 500M prior (`uniref50_500m_4096_d24_steering`).
#: The 1B families have a single r8xt4 cell each, which is a point, not a curve. So "1B
#: only" and "the RxT grid" cannot both hold, and the rxt figure says 500M in its title
#: rather than quietly drawing another prior under a 1B heading.
#:
#: Edits are R x T exactly (a count budget, not a fraction), which is why the two grids'
#: x values are not interchangeable even where the numbers coincide.
GRIDS = {
    "frac": dict(
        cells=[("1%", "r10_f1_n20", 13), ("2.5%", "r10_f2.5_n20", 34),
               ("5%", "r10_f5_n20", 67), ("10%", "r10_f10_n20", 134)],
        hosts=[h for h in pmp.HOSTS_ALL if "1B" in h[0]],
        xlabel="edit budget: % of L masked per round x 10 rounds (~ residues rewritten)",
        note="10 rounds x 1-10% of L",
        suffix=""),
    "rxt": dict(
        cells=[(f"{k}x{t}", f"r{k}_t{t}_n20", k * t)
               for k in (4, 8, 16) for t in (2, 4, 8)],
        hosts=[("ESM-2-8M - prior 500M", "runs/uniref50_500m_4096_d24_steering", "",
                style.ORANGE_MID)],
        xlabel="edit budget: rounds x edits per round (= residues rewritten)",
        note="nine (R, T) cells, R x T edits",
        suffix="_rxt"),
}


def _frame(ax) -> None:
    ax.set_facecolor(style.SURFACE)
    ax.set_axisbelow(True)
    ax.grid(color=style.GRID, lw=0.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(style.GRID)
    ax.tick_params(labelsize=8.5, colors=style.MUTED, length=3)


def fig_plane(panels, deltas):
    """Foldability against property gain; the tie drawn as the horizontal it is."""
    by_host = {h: (d, lo, hi, ratio) for h, _c, t, d, lo, hi, ratio in deltas
               if t == GPS_BASE}
    fig, axes = plt.subplots(1, len(panels), figsize=(max(4.3 * len(panels) + 0.6, 8.6), 4.3))
    axes = np.atleast_1d(axes)
    fig.patch.set_facecolor(style.SURFACE)
    for i, ((hlabel, col, rows), ax) in enumerate(zip(panels, axes)):
        _frame(ax)
        # ORDERED BY THE EDIT BUDGET, not by the cell's name. For the proportional grid
        # the two agree; for the RxT grid they do not -- (4,8) and (8,4) and (16,2) are
        # all 32 edits -- and joining the cells in (R, T) order draws a zigzag that is an
        # artefact of the ordering. 60.1: the nine cells collapse onto one curve ordered
        # by the product, which is the curve this draws.
        rows = sorted(rows, key=lambda r: r[1])
        for arm, _lab, ls, mk, fill in ARMS:
            pts = [(r[2][arm]["prop"], r[2][arm]["fold"]) for r in rows if arm in r[2]]
            if not pts:
                continue
            x, y = zip(*pts)
            ax.plot(x, y, ls=ls, lw=1.8, color=col, zorder=3)
            ax.plot(x, y, mk, ms=6, mec=col, mew=1.4,
                    mfc=col if fill else style.SURFACE, ls="none", zorder=4)
            # Which budget each marker IS. Without it the path is a shape with no
            # readable abscissa: both arms visit the same budgets but land at different
            # properties, so position alone does not say which cell a point is.
            if fill:
                for (clabel, _e, pt, _n) in rows:
                    if arm not in pt:
                        continue
                    ax.annotate(clabel, xy=(pt[arm]["prop"], pt[arm]["fold"]),
                                xytext=(0, 8), textcoords="offset points", fontsize=7.5,
                                color=col, ha="center", va="bottom", zorder=5)
        # The tie: from the CHEAPEST corrected point the baseline curve actually reaches,
        # straight across to it. Cheapest, not richest, because that is load_deltas'
        # anchor rule -- and because the correction's richest cells out-steer every
        # baseline cell, so there is no baseline to tie them to and `crossing` correctly
        # refuses to extrapolate. Horizontal, because "at equal property" is a statement
        # about x and the gap is read on y.
        corr = sorted((r[2][GPS_BASE]["prop"], r[2][GPS_BASE]["fold"]) for r in rows
                      if GPS_BASE in r[2])
        for px, py in corr:
            hit = crossing(rows, px)
            if not hit:
                continue
            ax.annotate("", xy=(px, hit[0]), xytext=(px, py),
                        arrowprops=dict(arrowstyle="<->", color=style.INK, lw=1.2,
                                        shrinkA=1, shrinkB=1), zorder=5)
            break
        # The number goes in a FIXED corner, not beside its arrow: the 650M baseline is
        # non-monotone, so its tie sits among the markers and a label anchored to the
        # arrow lands on top of them. Top right is empty in all three panels -- every
        # path runs down and to the right.
        if hlabel in by_host:
            d, lo, hi, ratio = by_host[hlabel]
            ax.text(0.975, 0.97,
                    f"{d:+.1f} pLDDT at matched property\n[{lo:+.1f}, {hi:+.1f}]"
                    f"\n{ratio:.1f}x fewer edits",
                    transform=ax.transAxes, fontsize=8.5, color=style.INK,
                    va="top", ha="right", zorder=6, linespacing=1.5)
        ax.set_title(hlabel, fontsize=10.5, color=style.INK, loc="left", pad=8)
        ax.set_xlabel("property gain (steering-attributable dGRAVY)", fontsize=8.5,
                      color=style.MUTED)
        if i == 0:
            ax.set_ylabel("foldability (mean pLDDT)", fontsize=9.5, color=style.INK)
    return fig


def fig_budget(panels, cells):
    """The same foldability, against the knob: how much structure rewriting costs."""
    fig, axes = plt.subplots(1, len(panels), figsize=(max(4.3 * len(panels) + 0.6, 8.6), 4.0),
                             sharey=False)
    axes = np.atleast_1d(axes)
    fig.patch.set_facecolor(style.SURFACE)
    for i, ((hlabel, col, rows), ax) in enumerate(zip(panels, axes)):
        _frame(ax)
        ax.grid(color=style.GRID, lw=0.5, axis="y")
        rows = sorted(rows, key=lambda r: r[1])
        ed = [r[1] for r in rows]
        for arm, _lab, ls, mk, fill in ARMS:
            y = [r[2][arm]["fold"] for r in rows if arm in r[2]]
            x = [r[1] for r in rows if arm in r[2]]
            ax.plot(x, y, ls=ls, lw=1.8, color=col, zorder=3)
            ax.plot(x, y, mk, ms=6, mec=col, mew=1.4,
                    mfc=col if fill else style.SURFACE, ls="none", zorder=4)
        ax.set_xscale("log")
        # TICKS CARRY THE BUDGET, NOT THE CELL NAME. Several (R, T) cells share a budget
        # -- 4x8, 8x4 and 16x2 are all 32 edits -- so one label per x position would name
        # whichever cell was written last and hide the other two. Their markers stack at
        # that x instead, which is 60.1's collapse onto the product, drawn rather than
        # asserted. The cell names are on the matched-property figure, whose x is the
        # property and so has no collisions.
        uniq = sorted(set(ed))
        if len(uniq) == len(ed):          # proportional grid: one cell per budget
            ax.set_xticks(ed)
            ax.set_xticklabels([f"{r[0]}\n~{r[1]}" for r in rows], fontsize=8.5)
        else:                             # RxT: several cells per budget, name nothing
            ax.set_xticks(uniq)
            ax.set_xticklabels([f"{e:g}" for e in uniq], fontsize=8.5)
        ax.minorticks_off()
        ax.set_xlim(min(ed) / 1.5, max(ed) * 1.5)
        ax.set_title(hlabel, fontsize=10, color=style.INK, loc="left", pad=8)
        if i == 0:
            ax.set_ylabel("foldability (mean pLDDT)", fontsize=9.5, color=style.INK)
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="docs/figures")
    ap.add_argument("--grid", choices=sorted(GRIDS), default="frac")
    args = ap.parse_args()

    # Rebind the loader module's grid, the pattern plot_hre_matched_efficacy.py already
    # uses (`CELLS[:] = cs`): load_plane and load_deltas read these as globals, so this
    # is the supported way to point them at another grid without a second copy of them.
    g = GRIDS[args.grid]
    pmp.CELLS[:] = g["cells"]
    pmp.HOSTS_ALL[:] = g["hosts"]
    print(f"[grid {args.grid}] {len(g['cells'])} cells x {len(g['hosts'])} host(s)")

    panels = load_plane(args.n_boot, args.seed)
    deltas = load_deltas(args.n_boot, args.seed)
    if not panels:
        raise SystemExit("no folded cells on disk")

    from matplotlib.lines import Line2D
    proxies = [Line2D([], [], color=style.INK, ls=ls, lw=1.8, marker=mk, ms=5.5,
                      mfc=style.INK if fill else style.SURFACE, mec=style.INK, mew=1.3,
                      label=lab) for _a, lab, ls, mk, fill in ARMS]
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    f = fig_plane(panels, deltas)
    f.suptitle("Foldability at equal property change", fontsize=11.5, color=style.INK,
               x=0.008, ha="left", y=0.985)
    f.text(0.008, 0.925,
           f"Each path is one arm over the edit budgets ({g['note']}); alpha=5 raw.\n"
           f"Labels name the cell; paths run in budget order. Arrow: the tie, read "
           f"horizontally at the correction's own property.",
           fontsize=8.5, color=style.MUTED, ha="left", va="top")
    f.legend(handles=proxies, loc="upper right", bbox_to_anchor=(0.995, 0.995),
             ncol=1, frameon=False, fontsize=8.5, labelcolor=style.INK, handlelength=2.4)
    f.tight_layout(rect=(0, 0.02, 1, 0.84))
    name = f"so3_matched_efficacy{g['suffix']}.png"
    f.savefig(out / name, dpi=220, facecolor=style.SURFACE)
    print(f"wrote {out / name}")

    gf = fig_budget(panels, g["cells"])  # noqa: F841 -- args read in its caption below
    gf.suptitle("What rewriting costs: foldability against edit budget", fontsize=11.5,
                color=style.INK, x=0.008, ha="left", y=0.985)
    gf.text(0.008, 0.925,
            f"Same cells as the matched-property figure ({g['note']}); alpha=5 raw.\n"
            + ("Cells that share a budget stack at one x. " if args.grid == "rxt" else "")
            + "Absolute levels sit on different foldability floors.",
            fontsize=8.5, color=style.MUTED, ha="left", va="top")
    gf.legend(handles=proxies, loc="upper right", bbox_to_anchor=(0.995, 0.995),
              ncol=1, frameon=False, fontsize=8.5, labelcolor=style.INK, handlelength=2.4)
    gf.text(0.5, 0.035, g["xlabel"], fontsize=9, color=style.INK, ha="center")
    gf.tight_layout(rect=(0, 0.075, 1, 0.845))
    bname = f"so3_fold_budget{g['suffix']}.png"
    gf.savefig(out / bname, dpi=220, facecolor=style.SURFACE)
    print(f"wrote {out / bname}")


if __name__ == "__main__":
    main()
