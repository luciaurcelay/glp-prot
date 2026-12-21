#!/usr/bin/env python
"""`so3_matched_efficacy` as a 2x3: rows are the host x prior family, columns the property.

The same measurement as `plot_so3_matched_budget.py --grid frac` -- foldability against
property gain, one path per arm over the 10-round x {1, 2.5, 5, 10}% of L edit budgets,
with the tie read HORIZONTALLY at the corrected arm's own property -- drawn for all three
steerable properties at once instead of gravy alone.

WHY IT IS A NEW SCRIPT AND NOT A FLAG. The one-row figure is a published cut (SO3) whose
x label, caption and tie text all say GRAVY; parameterising it in place would either
rewrite that figure or wrap every string in a conditional. What IS shared is the whole
statistic: this script imports `plot_matched_property`'s loaders and rebinds its `PROP`,
`CELLS` and `HOSTS_ALL` globals per column, exactly as the SO3 script already rebinds the
latter two. Nothing here computes a number.

WHAT IS AND IS NOT COMPARABLE ON IT:
  - WITHIN a panel, the vertical gap between the two paths at one x. That is the claim.
  - ACROSS a row (property to property) only in sign. The three properties have different
    units -- dGRAVY is a per-residue hydropathy mean, charge is per residue, instability is
    a Guruprasad index -- so the x axes are not a shared scale and the panels are NOT a
    sweep of one knob. Each column's x label names its own unit.
  - DOWN a column (8M against 650M) with care: the two differ in host AND in nothing else
    here (both are the 1B prior), but they sit on different foldability floors, so read the
    within-panel gap, not the absolute pLDDT.

TWO ARMS, as in SO3: `random|naive` (the Huang-style default) and `random|corrected` (the
GLP correction at the same site rule). GPS-0 -- the correction PLUS density site selection
-- is a different run dir and ran for gravy only, so it would put a third path in one
column of six and none in the others; `plot_matched_property.py` is where that arm is read.

A MISSING PANEL IS DRAWN EMPTY, labelled with what is absent (generation or folding), and
never silently dropped: a 2x3 with a hole in it is the honest picture while the grid is
still landing, and a 1x2 that quietly became a 2x2 misreads as the whole result.

Usage (CPU, no queue):
  python scripts/plots/plot_so3_matched_efficacy_2x3.py
  bash chain_logs/inventory_dose_3prop.sh     # what is on disk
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
from plot_c1_property import HOST_8M_1B, HOSTS  # noqa: E402

#: The proportional grid, both 1B-prior families (`--grid frac` of the SO3 script). The
#: 8M/500M family is left out: it never ran 1%, and this figure's rows are the two hosts
#: at a MATCHED prior budget so that a row difference is the host and not the prior.
CELLS = [("1%", "r10_f1_n20", 13), ("2.5%", "r10_f2.5_n20", 34),
         ("5%", "r10_f5_n20", 67), ("10%", "r10_f10_n20", 134)]
ROWS = [HOST_8M_1B, HOSTS[1]]

#: The two masking schedules, as (cells, run-dir family token, host-tag prefix).
#:
#: `repl` is what this figure was built on: masking draws from all L every round, so a
#: residue can be rewritten more than once and coverage is 1-(1-f)^10 = 9.6/22.4/40.1/
#: 65.1%. `norep` is the schedule Huang et al. 4.1.1 specify and the one SS5.1 reports:
#: fresh sites each round, so the budget simply adds up and coverage is a measured
#: 9.3/25.3/49.5/99.0%. The labels are the per-round mask fraction either way, which is
#: what was launched -- so the SAME label means a different amount of protein rewritten
#: in the two schedules, and the top cell especially: 65% against essentially all of it.
#: They are different runs, not two views of one, and their columns must not be mixed.
SCHEDULES = {
    "repl": dict(cells=CELLS, rule="hre", tag_prefix=""),
    "norep": dict(cells=[("1%", "r10_m01_n20", 13), ("2.5%", "r10_m025_n20", 35),
                         ("5%", "r10_m05_n20", 68), ("10%", "r10_m10_n20", 136)],
                  rule="mwin", tag_prefix="_norep"),
}

#: (column label, PROP triple for the loaders, x axis label with its unit).
#:
#: The PROP triple is (run-dir token, contrast/csv token, short label). For hydrophobicity
#: the first two differ -- the steering run is named `hydro`, its contrast `gravy` -- and
#: for the other two they coincide. Taken from the dirs on disk, which is also what
#: `chain_logs/inventory_dose_3prop.sh` walks.
COLS = [("hydrophobicity", ["hydro", "gravy", "dGRAVY"],
         "property gain (steering-attributable dGRAVY)"),
        ("charge", ["charge", "charge", "dcharge"],
         "property gain (attributable d net charge per residue)"),
        ("instability", ["instability", "instability", "dinstability"],
         "property gain (attributable d Guruprasad index)")]

SCHED = SCHEDULES["norep"]

ARMS = [(BASE, "baseline (random + naive)", (0, (1.6, 1.8)), "D", False),
        (GPS_BASE, "+ GLP correction", "-", "o", True)]


def _frame(ax) -> None:
    ax.set_facecolor(style.SURFACE)
    ax.set_axisbelow(True)
    ax.grid(color=style.GRID, lw=0.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(style.GRID)
    ax.tick_params(labelsize=8.5, colors=style.MUTED, length=3)


def load_cell(prop, n_boot: int, seed: int):
    """{host label: (colour, rows)} and {host label: tie} for ONE property column.

    Rebinding the loader module's globals is the supported way to point it at another
    grid (the SO3 script's `pmp.CELLS[:] = ...`); done per column here, so the two
    loaders below see exactly one property at a time.
    """
    pmp.PROP[:] = prop
    pmp.CELLS[:] = SCHED["cells"]
    pmp.RULE_TOKEN = SCHED["rule"]
    pmp.HOSTS_ALL[:] = [(h[0], h[1], SCHED["tag_prefix"] + h[2], h[3]) for h in ROWS]
    panels = load_plane(n_boot, seed)
    deltas = load_deltas(n_boot, seed)
    # THE ANCHOR TRAVELS WITH THE NUMBER. Without it the panel re-picks a tie by its own
    # rule and draws an arrow the statistic rejected: at 650M/gravy the cheapest crossing
    # is the 1% cell, which `anchor_cells` marks INVALID (the correction reaches +0.033
    # against the baseline's +0.044 at the same 13 edits -- 59.4, the correction is
    # all-or-nothing in dose), while the quoted +8.0 is anchored at 2.5%. Drawing one and
    # printing the other is exactly the error 46.1 caught in so3_edit_saving.
    ties = {h: (d, lo, hi, ratio, anc) for h, _c, t, d, lo, hi, ratio, anc in deltas
            if t == GPS_BASE}
    return {h: (c, r) for h, c, r in panels}, ties


def panel(ax, col, rows, tie, xlabel: str) -> None:
    """One (host, property) cell: the two paths, the matched ties, the horizontal read.

    Lifted from `plot_so3_matched_budget.fig_plane` and kept in the same order, including
    why each piece is there: the faint ties are scaffolding (they join the two arms AT ONE
    BUDGET, which neither axis shows), the labels sit on opposite sides per arm so the
    paths stay readable where they converge, and the black arrow is the measurement --
    horizontal, because "at equal property" is a statement about x.
    """
    _frame(ax)
    rows = sorted(rows, key=lambda r: r[1])
    for _clabel, _e, pt, _n in rows:
        if not all(a in pt for a in (BASE, GPS_BASE)):
            continue
        ax.plot([pt[BASE]["prop"], pt[GPS_BASE]["prop"]],
                [pt[BASE]["fold"], pt[GPS_BASE]["fold"]],
                "-", lw=0.9, color=col, alpha=0.3, zorder=2)
    for arm, _lab, ls, mk, fill in ARMS:
        pts = [(r[2][arm]["prop"], r[2][arm]["fold"]) for r in rows if arm in r[2]]
        if not pts:
            continue
        x, y = zip(*pts)
        ax.plot(x, y, ls=ls, lw=1.8, color=col, zorder=3)
        ax.plot(x, y, mk, ms=5.5, mec=col, mew=1.3,
                mfc=col if fill else style.SURFACE, ls="none", zorder=4)
        for (clabel, _e, pt, _n) in rows:
            if arm not in pt:
                continue
            ax.annotate(clabel, xy=(pt[arm]["prop"], pt[arm]["fold"]),
                        xytext=(0, 7) if fill else (-7, 0),
                        textcoords="offset points", fontsize=7, color=col,
                        ha="center" if fill else "right",
                        va="bottom" if fill else "center", zorder=5,
                        alpha=1.0 if fill else 0.75)
    # The tie: from the corrected point of the ANCHOR CELL `load_deltas` chose, straight
    # across to the baseline curve. `crossing` refuses to extrapolate, so a corrected cell
    # richer than every baseline cell correctly gets no arrow.
    anchor = tie[4] if tie else None
    for px, py in [(r[2][GPS_BASE]["prop"], r[2][GPS_BASE]["fold"]) for r in rows
                   if GPS_BASE in r[2] and r[0] == anchor]:
        hit = crossing(rows, px)
        if not hit:
            continue
        ax.annotate("", xy=(px, hit[0]), xytext=(px, py),
                    arrowprops=dict(arrowstyle="<->", color=style.INK, lw=1.2,
                                    shrinkA=1, shrinkB=1), zorder=5)
        break
    # Fixed corner, not beside the arrow: the 650M baseline is non-monotone, so the tie
    # can sit among the markers (that is why the one-row figure moved the text here too).
    if tie:
        d, lo, hi, ratio, anc = tie
        ax.text(0.975, 0.97,
                f"{d:+.1f} pLDDT at matched property\n[{lo:+.1f}, {hi:+.1f}]"
                f"\n{ratio:.1f}x fewer edits (anchor {anc})",
                transform=ax.transAxes, fontsize=7.5, color=style.INK,
                va="top", ha="right", zorder=6, linespacing=1.45)
    ax.set_xlabel(xlabel, fontsize=7.5, color=style.MUTED)


def empty(ax, note: str) -> None:
    """A cell with nothing on disk yet, SAID so rather than left blank or dropped."""
    _frame(ax)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.5, 0.5, note, transform=ax.transAxes, fontsize=8.5, color=style.MUTED,
            ha="center", va="center")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--schedule", choices=sorted(SCHEDULES), default="norep",
                    help="masking schedule; see SCHEDULES. norep (default) matches SS5.1 "
                         "and Huang et al. 4.1.1. The two write different files.")
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="docs/figures")
    ap.add_argument("--out", default=None,
                    help="default: so3_matched_efficacy_2x3[_norep].png, so the two "
                         "schedules never overwrite each other.")
    args = ap.parse_args()
    # Before any load_cell call: that is what reads SCHED to pick the cells, the family
    # token and the host tags. Setting it later would silently load the module default.
    global SCHED
    SCHED = SCHEDULES[args.schedule]

    loaded = {}
    for clabel, prop, _xl in COLS:
        print(f"\n================ {clabel}  (PROP={prop[0]}/{prop[1]})")
        loaded[clabel] = load_cell(prop, args.n_boot, args.seed)

    fig, axes = plt.subplots(len(ROWS), len(COLS), figsize=(13.4, 8.0))
    axes = np.atleast_2d(axes)
    fig.patch.set_facecolor(style.SURFACE)
    drawn = 0
    for i, (hlabel, _root, _tag, col) in enumerate(ROWS):
        for j, (clabel, _prop, xlabel) in enumerate(COLS):
            ax = axes[i, j]
            panels, ties = loaded[clabel]
            if hlabel in panels:
                pcol, rows = panels[hlabel]
                panel(ax, pcol, rows, ties.get(hlabel), xlabel)
                drawn += 1
            else:
                empty(ax, f"no folded cells\n{hlabel}\n{clabel}")
            if i == 0:
                ax.set_title(clabel, fontsize=10.5, color=style.INK, loc="left", pad=8)
            if j == 0:
                ax.set_ylabel(f"{hlabel}\nfoldability (mean pLDDT)", fontsize=9,
                              color=style.INK)
    print(f"\n{drawn}/{len(ROWS) * len(COLS)} panels have folded cells")

    from matplotlib.lines import Line2D
    proxies = [Line2D([], [], color=style.INK, ls=ls, lw=1.8, marker=mk, ms=5.5,
                      mfc=style.INK if fill else style.SURFACE, mec=style.INK, mew=1.3,
                      label=lab) for _a, lab, ls, mk, fill in ARMS]
    fig.suptitle("Foldability at equal property change, by host and property",
                 fontsize=12, color=style.INK, x=0.006, ha="left", y=0.992)
    fig.text(0.006, 0.955,
             "Each path is one arm over the edit budgets (10 rounds x 1-10% of L); "
             "alpha=5 raw. Labels name the cell; paths run in budget order.\n"
             "Arrow: the tie, read horizontally at the correction's own property. "
             "Columns have DIFFERENT x units -- compare within a panel, not across.",
             fontsize=8.5, color=style.MUTED, ha="left", va="top")
    fig.legend(handles=proxies, loc="upper right", bbox_to_anchor=(0.995, 0.998),
               ncol=1, frameon=False, fontsize=8.5, labelcolor=style.INK,
               handlelength=2.4)
    fig.tight_layout(rect=(0, 0.0, 1, 0.925))
    name = args.out or (f"so3_matched_efficacy_2x3"
                        f"{'_norep' if args.schedule == 'norep' else ''}.png")
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, dpi=220, facecolor=style.SURFACE)
    print(f"wrote {out / name}")


if __name__ == "__main__":
    main()
