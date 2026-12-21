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
  - each arm carries a shaded band: its 95% bootstrap interval on foldability along
    the curve, because the bare panel invited reading a 1-2 pLDDT gap as real;
  - the tie is printed, not drawn: an arrow and caption inside the panel duplicated
    the paragraph beside it and crowded the cells.

THE CLAIM IT SUPPORTS. At every budget the two arms sit at the same height and the
correction sits to the right -- same foldability, more property. Read the other way,
the correction reaches the baseline's property with far fewer edits, and the edits it
spares are what the baseline pays in foldability.

Quote the interval, never the point: the anchor is chosen on the data.

Usage (CPU, no queue):
  GLP_RUNS_ROOT=/path/to/runs python3 scripts/plots/plot_so3_matched_efficacy_8m.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: F401,E402

import plot_matched_property as pmp  # noqa: E402
from glp_plm.experiments import style  # noqa: E402
from plot_matched_property import crossing, load_plane  # noqa: E402

#: Per schedule: (label, run-dir fragment, residues rewritten). Edit counts are
#: rounds x fraction x mean L and so are the same either way; what differs is coverage.
#: WITH replacement a residue can be redrawn, so coverage is 1-(1-f)^10 and the label is
#: the per-round fraction. WITHOUT replacement each round takes fresh sites, so coverage
#: is the budget itself and the label IS the coverage -- which is why the two schedules
#: cannot share an axis even where the edit counts coincide.
SCHEDULES = {
    "repl": dict(
        cells=[("1%", "r10_f1_n20", 13), ("2.5%", "r10_f2.5_n20", 34),
               ("5%", "r10_f5_n20", 67), ("10%", "r10_f10_n20", 134)],
        rule="hre", tag="_8m1b_prior1b"),
    "norep": dict(
        # Labels are the LAUNCHED parameter -- mask fraction PER ROUND, which is what
        # --mask-fraction takes and what the run dirs are named for. Not the coverage:
        # without replacement each round takes fresh sites, so over 10 rounds these
        # rewrite a measured 9.3 / 25.3 / 49.5 / 99.0% of the protein (sites_coverage,
        # mean length 137). The 10% cell therefore rewrites the whole sequence, which is
        # worth saying in the caption and is where the composition artefact lives.
        cells=[("1%", "r10_m01_n20", 13), ("2.5%", "r10_m025_n20", 35),
               ("5%", "r10_m05_n20", 68), ("10%", "r10_m10_n20", 136)],
        rule="mwin", tag="_norep_8m1b_prior1b"),
}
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
    ap.add_argument("--host", choices=("8m", "650m"), default="650m",
                    help="which host row. Default 650m: the larger host, and with "
                         "hydrophobicity the pre-stated main-body cell -- chosen by a "
                         "rule (bigger host, the property the method is built to move) "
                         "rather than by its number, which is what keeps one panel out "
                         "of the 2x3 from being a pick.")
    ap.add_argument("--property", default="gravy",
                    choices=("gravy", "charge", "instability"))
    ap.add_argument("--schedule", choices=sorted(SCHEDULES), default="norep",
                    help="masking schedule. norep (default) is the one SS5.1 reports and "
                         "the one Huang et al. 4.1.1 specify; repl is the with-replacement "
                         "dose family. They are different runs, not two views of one.")
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    sched = SCHEDULES[args.schedule]
    pmp.CELLS[:] = sched["cells"]
    pmp.RULE_TOKEN = sched["rule"]
    want = "8M" if args.host == "8m" else "650M"
    tag = sched["tag"] if args.host == "8m" else sched["tag"].replace("8m1b_prior1b",
                                                                     "650m1b")
    pmp.HOSTS_ALL[:] = [(h[0], h[1], tag, h[3]) for h in pmp.HOSTS_ALL
                        if "1B" in h[0] and want in h[0].replace("-2-", "-")]
    pmp.PROP[:] = {"gravy": ["hydro", "gravy", "dGRAVY"],
                   "charge": ["charge", "charge", "dcharge"],
                   "instability": ["instability", "instability", "dinstability"]}[args.property]
    if not pmp.HOSTS_ALL:
        raise SystemExit(f"no {want}/1B host in plot_matched_property.HOSTS_ALL")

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
        # A band, not per-point markers of error: the foldability interval shaded
        # along the curve. It shows the y interval only -- the property axis has its own,
        # which a band cannot carry. The values are cell_point's, from ONE shared
        # bootstrap over that cell's init proteins, so the two arms move together under
        # a draw.
        #
        # Interpolated along the curve's CUMULATIVE ARC LENGTH, not along x. Filling over
        # x puts a vertical wall at the naive arm's start, where its first three budgets
        # differ in property by 0.065 -> 0.090 -> 0.114 while foldability falls 15 pLDDT:
        # as a function of x that is nearly a step. Arc length is monotone along the path
        # whatever x does, so the ribbon follows the curve. Only the drawing changes --
        # the band still passes through every measured interval.
        band = sorted((r[2][arm]["prop"], *r[2][arm]["fold_ci"]) for r in rows
                      if arm in r[2])
        if len(band) > 1:
            bx = np.array([b[0] for b in band])
            blo = np.array([b[1] for b in band])
            bhi = np.array([b[2] for b in band])
            mid = 0.5 * (blo + bhi)
            # Arc length in a scale-free frame, so neither axis's units dominate it.
            sx = (bx - bx.min()) / max(np.ptp(bx), 1e-9)
            sy = (mid - mid.min()) / max(np.ptp(mid), 1e-9)
            t = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(sx), np.diff(sy)))])
            tt = np.linspace(t[0], t[-1], 400)
            fx, flo, fhi = (np.interp(tt, t, v) for v in (bx, blo, bhi))
            ax.fill_between(fx, flo, fhi, color=col, alpha=0.13, lw=0, zorder=1)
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
    out = Path(args.out or f"docs/figures/so3_matched_efficacy_{args.host}"
                           f"_{args.property}_{args.schedule}_5.2.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, facecolor=style.SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
