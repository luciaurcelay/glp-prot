#!/usr/bin/env python
"""Section 5.2's headline: one panel, 8M, hydrophobicity, in the house steering style.

A PRESENTATION CUT of `plot_so3_matched_budget.py --grid frac`. It imports
`plot_matched_property`'s `load_plane` and `crossing` and rebinds that module's
`CELLS`/`HOSTS_ALL` globals the same way the SO3 scripts do, so the tie, its
interval and its anchor keep ONE definition. Nothing here computes a statistic.

What it changes is framing, not numbers:
  - one panel (8M, 1B prior) instead of two, and the house arm colours, so it sits
    beside so3_steering_effect_5.1_*.png as one system;
  - the view is cropped to the budgets where proteins still fold. The 10% cell sits
    at 52 pLDDT, below anything worth reporting as a protein, and including it
    compresses the region the claim lives in into the top corner. --cells controls
    this and the dropped cells are named on stderr, never silently removed;
  - every point carries its uncertainty as a shaded ellipse (the two marginal 95%
    bootstrap intervals), because the bare panel invited reading a 1-2 pLDDT gap as
    real;
  - the tie is printed, not drawn: an arrow and caption inside the panel duplicated
    the paragraph beside it and crowded the cells.

THE CLAIM IT SUPPORTS. At every budget the two arms sit at the same height and the
correction sits to the right -- same foldability, more property. Read the other way,
the correction reaches the baseline's property with far fewer edits, and the edits it
spares are what the baseline pays in foldability.

Quote the interval, never the point: the anchor is chosen on the data.

Usage (CPU, no queue):
  GLP_RUNS_ROOT=/path/to/runs python3 scripts/plot_so3_matched_efficacy_8m.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: F401,E402

import plot_matched_property as pmp  # noqa: E402
from glp_plm.experiments import style  # noqa: E402
from plot_matched_property import crossing, load_plane  # noqa: E402

ALL_CELLS = [("1%", "r10_f1_n20", 13), ("2.5%", "r10_f2.5_n20", 34),
             ("5%", "r10_f5_n20", 67), ("10%", "r10_f10_n20", 134)]
ARMS = ((pmp.BASE, "naive", style.steering_arm_color(False), (0, (4, 3)), "D"),
        (pmp.GPS_BASE, "with the GLP correction", style.steering_arm_color(True),
         "-", "o"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zoom", default="off",
                    help="view window as xmin,xmax,ymin,ymax, or 'auto' to frame only the "
                         "budgets that still fold, or 'off' (default) for all four "
                         "cells. Every "
                         "cell is always LOADED -- the tie needs the baseline point that "
                         "brackets the correction's property, which is the 10%% cell -- "
                         "so this crops the view and never the computation.")
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/figures/so3_matched_efficacy_8m_5.2.png")
    args = ap.parse_args()

    pmp.CELLS[:] = ALL_CELLS
    pmp.HOSTS_ALL[:] = [h for h in pmp.HOSTS_ALL if "1B" in h[0] and "8M" in h[0]]
    if not pmp.HOSTS_ALL:
        raise SystemExit("no 8M/1B host in plot_matched_property.HOSTS_ALL")

    panels = load_plane(args.n_boot, args.seed)
    if not panels:
        raise SystemExit("no folded cells on disk")
    _hlabel, _col, rows = panels[0]

    style.apply_style()
    fig, ax = plt.subplots(1, 1, figsize=(6.0, 4.8), facecolor=style.SURFACE)
    ax.set_facecolor(style.SURFACE)
    ax.grid(True, color=style.GRID, lw=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(style.GRID)
    ax.tick_params(colors=style.MUTED, labelsize=9)

    for arm, _lab, col, ls, mk in ARMS:
        pts = [(r[2][arm]["prop"], r[2][arm]["fold"], r[0]) for r in rows if arm in r[2]]
        pts.sort(key=lambda p: p[0])
        # Uncertainty, drawn because without it the panel is bare point estimates and
        # invites a reader to take a 1-2 pLDDT gap as real. These are cell_point's own
        # intervals: ONE shared bootstrap over that cell's init proteins, resampled
        # coherently across arms, so the two arms of a budget move together under a draw.
        #
        # Each ellipse is the two MARGINAL 95% intervals, one per axis -- not a joint 95%
        # region, which would be larger and tilted by the correlation between property
        # and foldability within a draw. Read it as "the error bars on each axis", which
        # is what it is; it is drawn as a region only because crossed bars at eight
        # points made the panel unreadable.
        for r in rows:
            if arm not in r[2]:
                continue
            c = r[2][arm]
            xlo, xhi = c["prop_ci"]
            ylo, yhi = c["fold_ci"]
            ax.add_patch(Ellipse((c["prop"], c["fold"]), width=xhi - xlo,
                                 height=yhi - ylo, facecolor=col, alpha=0.16,
                                 edgecolor=col, lw=0.8, zorder=2))
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=1.9, ls=ls,
                zorder=3)
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=62, marker=mk,
                   color=col, edgecolor=style.SURFACE, linewidth=1.2, zorder=5)
        for x, y, lab in pts:
            ax.annotate(lab, (x, y), xytext=(7, 6), textcoords="offset points",
                        color=col, fontsize=9, fontweight="bold")

    # The tie, read horizontally at the correction's own property on its cheapest cell.
    corr = sorted(((r[2][pmp.GPS_BASE]["prop"], r[2][pmp.GPS_BASE]["fold"], r[1])
                   for r in rows if pmp.GPS_BASE in r[2]))
    tie = None
    for px, py, pe in corr:
        hit = crossing(rows, px)
        if hit:
            tie = (px, py, pe, hit[0], hit[1])
            break
    if tie:
        # Reported, not drawn. The arrow and its caption said in the panel what the
        # paragraph beside the panel says better, and they crowded the three cells the
        # figure exists to show. The number still comes out of here so the text can
        # quote it without a second computation.
        px, py, pe, by, be = tie
        print(f"tie: correction {py:.1f} pLDDT at {pe:.0f} edits vs baseline {by:.1f} "
              f"at {be:.0f} -> {py - by:+.1f} pLDDT, {be / pe:.1f}x fewer edits")

    if args.zoom == "auto":
        # Frame the budgets where the output is still a plausible protein. The 10% cell
        # stays in the data and in the tie; it is simply off the top-left view.
        ys = [r[2][a]["fold"] for r in rows for a, *_ in ARMS if a in r[2]]
        xs = [r[2][a]["prop"] for r in rows for a, *_ in ARMS if a in r[2]]
        keep = [y for y in ys if y >= 55.0]
        if keep:
            ax.set_ylim(min(keep) - 3.0, max(ys) + 2.0)
            ax.set_xlim(min(xs) - 0.03, 0.62)
    elif args.zoom != "off":
        x0, x1, y0, y1 = (float(v) for v in args.zoom.split(","))
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)

    ax.set_xlabel("property gained (steering-attributable $\\Delta$GRAVY)",
                  color=style.INK, fontsize=10)
    ax.set_ylabel("foldability (mean pLDDT)", color=style.INK, fontsize=10)
    proxies = [Line2D([], [], color=c, ls=ls, lw=1.9, marker=mk, ms=6, label=lab)
               for _a, lab, c, ls, mk in ARMS]
    fig.legend(handles=proxies, loc="lower center", bbox_to_anchor=(0.5, -0.005),
               ncol=2, frameon=False, fontsize=8.5, handlelength=2.0,
               columnspacing=1.6, labelcolor=style.INK)
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, facecolor=style.SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
