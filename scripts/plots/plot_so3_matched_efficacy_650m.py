#!/usr/bin/env python
"""The 650M row of `so3_matched_efficacy_2x3`, alone, in the SO3 efficacy figure's palette.

Same measurement, same statistic, same loaders -- `plot_so3_matched_efficacy_2x3.load_cell`
is imported, so nothing here computes a number and the two figures cannot drift. What
changes is only what the picture encodes:

  - ONE host (ESM-2-650M, prior 1B), so the row's colour no longer has to carry the host
    identity and is free to carry the ARM instead -- orange = naive, purple = + GLP
    correction, exactly as `so3_steering_effect.png` (the steering-strength figure) uses
    them. Those two figures then read as one pair: the same two arms in the same two
    hues, first against alpha, then against what the property costs in foldability.
  - Paper cut: no suptitle and no conditions block. The caption carries them, and they
    are NOT optional -- 10 rounds x {1, 2.5, 5, 10}% of L without replacement, alpha=5
    raw, 20 starts per cell, degenerate sequences gated out, pLDDT x100.

WHAT IS AND IS NOT COMPARABLE, unchanged from the 2x3: within a panel, the vertical gap
between the two paths at one x -- that is the claim. The three columns have DIFFERENT x
units (per-residue hydropathy, per-residue charge, Guruprasad index), so they are three
measurements of one effect, never a sweep of one knob.

Usage (CPU, no queue):
  python scripts/plots/plot_so3_matched_efficacy_650m.py
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap  # noqa: F401,E402

from glp_plm.experiments import style  # noqa: E402
from plot_alpha7_families import BASE, GPS_BASE  # noqa: E402
from plot_matched_property import crossing  # noqa: E402
import plot_so3_matched_efficacy_2x3 as m23  # noqa: E402
from plot_c1_property import HOSTS  # noqa: E402

HOST = HOSTS[1]          # ("ESM-2-650M - prior 1B", run root, tag, colour)

#: Colour = arm, and the pair is `so3_steering_effect`'s: ORANGE_MID naive, PURPLE_DARK
#: corrected. (arm key, label, linestyle, marker, filled marker)
ARMS = [(BASE, "naive", (0, (1.6, 1.8)), "D", False, style.ORANGE_MID),
        (GPS_BASE, "correction", "-", "o", True, style.PURPLE_DARK)]

#: Budget encodings for `--budget`. The cell labels are the per-round mask fraction, and
#: they are ORDERED, so when they leave the plot as text they must land on an ordered
#: channel: marker AREA (monotone) or a shape ramp. Shape is categorical and reads as
#: "four kinds", so `size` is the default; `shape` is here because at four levels it is
#: the one that survives a small print size.
BUDGET_SIZE = {"1%": 4.0, "2.5%": 5.8, "5%": 7.6, "10%": 9.4}
BUDGET_SHAPE = {"1%": "o", "2.5%": "s", "5%": "^", "10%": "D"}
#: Below this many display points a `<->` arrow is shorter than its own heads and
#: renders as an X. See the suppression in `panel`.
MIN_ARROW_PT = 11.0


def ribbon(ax, p0, p1, rad: float = 0.13, n: int = 48) -> None:
    """A tapered, orange-to-purple arc from `p0` to `p1`, both in data coordinates.

    Quadratic Bezier with its control point offset perpendicular to the chord, built in
    AXES FRACTION (the two axes carry different units, so a perpendicular in data space
    is not perpendicular on paper) and drawn as a LineCollection whose per-segment colour
    and width vary along the arc.
    """
    import numpy as np
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap, to_rgb

    inv = ax.transAxes.inverted()
    (ax0, ay0), (ax1, ay1) = inv.transform(ax.transData.transform([p0, p1]))
    dx, dy = ax1 - ax0, ay1 - ay0
    cx, cy = (ax0 + ax1) / 2 - rad * dy, (ay0 + ay1) / 2 + rad * dx   # control point
    t = np.linspace(0, 1, n)[:, None]
    curve = (1 - t) ** 2 * np.array([ax0, ay0]) + 2 * (1 - t) * t * np.array([cx, cy]) \
        + t ** 2 * np.array([ax1, ay1])
    seg = np.stack([curve[:-1], curve[1:]], axis=1)
    cmap = LinearSegmentedColormap.from_list(
        "tie", [to_rgb(style.ORANGE_MID), to_rgb(style.PURPLE_DARK)])
    mid = (np.arange(n - 1) + 0.5) / (n - 1)
    ax.add_collection(LineCollection(
        seg, colors=cmap(mid), linewidths=0.6 + 1.0 * np.sin(np.pi * mid) ** 0.7,
        alpha=0.5, capstyle="round", transform=ax.transAxes, zorder=2))


def panel(ax, rows, tie, title: str, xlabel: str, show_ylabel: bool, opt) -> None:
    m23._frame(ax)
    rows = sorted(rows, key=lambda r: r[1])
    both = [r for r in rows if all(a in r[2] for a in (BASE, GPS_BASE))]
    if opt.region == "fill" and len(both) >= 2:
        # The two paths close into one band: forward along the baseline, back along the
        # corrected arm. Its WIDTH at a budget is the pair of grey ties it replaces, and
        # its left/right extent is the thing the figure is about -- the corrected arm
        # reaching further in property at the same budgets. Not a confidence band.
        poly = ([(r[2][BASE]["prop"], r[2][BASE]["fold"]) for r in both]
                + [(r[2][GPS_BASE]["prop"], r[2][GPS_BASE]["fold"]) for r in both[::-1]])
        ax.fill(*zip(*poly), color=style.PURPLE_DARK, alpha=0.085, lw=0, zorder=1)
    if opt.region == "ties":
        for _clabel, _e, pt, _n in both:
            ax.plot([pt[BASE]["prop"], pt[GPS_BASE]["prop"]],
                    [pt[BASE]["fold"], pt[GPS_BASE]["fold"]],
                    "-", lw=0.9, color=style.BASELINE, zorder=2)
    for arm, _lab, ls, mk, fill, col in ARMS:
        pts = [(r[0], r[2][arm]["prop"], r[2][arm]["fold"]) for r in rows if arm in r[2]]
        if not pts:
            continue
        _lb, x, y = zip(*pts)
        ax.plot(x, y, ls="-" if opt.baseline == "solid" else ls, lw=1.8, color=col,
                zorder=3)
        for clabel, px, py in pts:
            ax.plot([px], [py],
                    BUDGET_SHAPE.get(clabel, mk) if opt.budget == "shape" else mk,
                    ms=BUDGET_SIZE.get(clabel, 5.5) if opt.budget == "size" else 5.5,
                    mec=col, mew=1.3, mfc=col if fill else style.SURFACE, zorder=4)
            if opt.budget == "text":
                ax.annotate(clabel, xy=(px, py), xytext=(0, 7) if fill else (-7, -1),
                            textcoords="offset points", fontsize=7, color=col,
                            ha="center" if fill else "right",
                            va="bottom" if fill else "center", zorder=5)
    if opt.ties:
        # AFTER the arms: the arcs are built in axes fraction, so they need the
        # panel's final data limits, and nothing has set them until something is
        # plotted. zorder keeps them behind the paths anyway.
        # One ribbon per budget, joining the SAME cell in the two arms -- the pairing
        # neither axis shows. Drawn in axes fraction so the bow is a constant visual
        # curvature and not a function of the panel's own units, and coloured along its
        # length from the naive hue into the corrected one, so the line says which way
        # it is read without a third colour entering the figure.
        ax.autoscale_view()        # transData is still 0-1 until autoscale runs
        for _clabel, _e, pt, _n in both:
            p0, p1 = ((pt[a]["prop"], pt[a]["fold"]) for a in (BASE, GPS_BASE))
            ribbon(ax, p0, p1)
    # The measurement: horizontal, because "at equal property" is a statement about x.
    # The anchor travels with the number -- `load_deltas` picked it, the panel never
    # re-picks one, or the arrow drawn and the number printed can disagree.
    anchor = tie[4] if tie else None
    for px, py in [(r[2][GPS_BASE]["prop"], r[2][GPS_BASE]["fold"]) for r in rows
                   if GPS_BASE in r[2] and r[0] == anchor]:
        hit = crossing(rows, px)
        if not hit:
            continue
        # An arrow shorter than its own two heads is not a short arrow, it is an X: at
        # 650M/charge the anchor cell's two arms differ by 0.3 pLDDT and the heads
        # collided into a mark readers took for a data point. Measured in display
        # points, so the rule is about legibility at this figure size -- never about the
        # size of the effect, which the caption states either way.
        # Autoscaling is lazy -- until it runs, transData still carries the empty axes'
        # 0-1 limits and every arrow measures as huge. Nothing below changes the limits.
        ax.autoscale_view()
        (_x0, y0), (_x1, y1) = ax.transData.transform([(px, py), (px, hit[0])])
        if abs(y1 - y0) < MIN_ARROW_PT:
            print(f"    [{title}] tie arrow suppressed: {abs(y1 - y0):.1f} pt tall, "
                  f"under the {MIN_ARROW_PT} pt its arrowheads need")
            break
        ax.annotate("", xy=(px, hit[0]), xytext=(px, py),
                    arrowprops=dict(arrowstyle="<->", color=style.INK, lw=1.2,
                                    shrinkA=1, shrinkB=1), zorder=5)
        break
    if tie and opt.annot:
        d, lo, hi, ratio, anc = tie
        ax.text(0.975, 0.97, f"{d:+.1f} pLDDT  [{lo:+.1f}, {hi:+.1f}]\n"
                             f"{ratio:.1f}x fewer edits (anchor {anc})",
                transform=ax.transAxes, fontsize=7.5, color=style.INK,
                va="top", ha="right", zorder=6, linespacing=1.4)
    ax.set_title(title, fontsize=10.5, color=style.INK, loc="left", pad=7)
    ax.set_xlabel(xlabel, fontsize=7.5, color=style.MUTED)
    if show_ylabel:
        ax.set_ylabel("foldability (mean pLDDT)", fontsize=8.5, color=style.MUTED,
                      labelpad=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--schedule", choices=sorted(m23.SCHEDULES), default="norep")
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="docs/figures")
    ap.add_argument("--out", default=None)
    ap.add_argument("--baseline", choices=["solid", "dashed"], default="solid",
                    help="baseline path's linestyle. Colour already separates the arms; "
                         "dashed was belt and braces for the 2x3, where colour was the "
                         "host.")
    ap.add_argument("--budget", choices=["size", "shape", "text"], default="size",
                    help="how a point says which edit budget it is: marker area, marker "
                         "shape, or the printed cell label of the 2x3.")
    ap.add_argument("--region", choices=["fill", "ties", "none"], default="none",
                    help="none (default): nothing behind the paths -- the arcs already "
                         "carry the budget pairing, and the band they enclose was read "
                         "as a confidence region. fill: that band. ties: the 2x3's grey "
                         "budget-matched segments.")
    ap.add_argument("--ties", action=argparse.BooleanOptionalAction, default=True,
                    help="join the two arms' SAME budget cell with a tapered "
                         "naive-to-corrected arc.")
    ap.add_argument("--annot", action=argparse.BooleanOptionalAction, default=False,
                    help="print the matched-property delta in the panel corner. Off by "
                         "default: it is in stdout and belongs in the caption.")
    args = ap.parse_args()
    m23.SCHED = m23.SCHEDULES[args.schedule]       # read by load_cell; set before it runs
    m23.ROWS = [HOST]

    fig, axes = plt.subplots(1, len(m23.COLS), figsize=(10.6, 3.1))
    fig.patch.set_facecolor(style.SURFACE)
    drawn = 0
    for j, (clabel, prop, xlabel) in enumerate(m23.COLS):
        print(f"\n================ {clabel}  (PROP={prop[0]}/{prop[1]})")
        panels, ties = m23.load_cell(prop, args.n_boot, args.seed)
        ax = axes[j]
        if HOST[0] in panels:
            _pcol, rows = panels[HOST[0]]
            panel(ax, rows, ties.get(HOST[0]), clabel, xlabel, j == 0, args)
            drawn += 1
        else:
            m23.empty(ax, f"no folded cells\n{clabel}")
            ax.set_title(clabel, fontsize=10.5, color=style.INK, loc="left", pad=7)
    print(f"\n{drawn}/{len(m23.COLS)} panels have folded cells")

    from matplotlib.lines import Line2D
    proxies = [Line2D([], [], color=col, ls="-" if args.baseline == "solid" else ls,
                      lw=1.8, marker=mk, ms=5.5,
                      mfc=col if fill else style.SURFACE, mec=col, mew=1.3, label=lab)
               for _a, lab, ls, mk, fill, col in ARMS]
    # The budget left the panels as text, so it needs a key of its own -- drawn in the
    # ink colour, never in an arm's hue: it is the same four cells in both arms.
    if args.budget in ("size", "shape"):
        proxies += [Line2D([], [], ls="none", color=style.SECONDARY,
                           marker=BUDGET_SHAPE[c] if args.budget == "shape" else "o",
                           ms=BUDGET_SIZE[c] if args.budget == "size" else 5.5,
                           mfc=style.SECONDARY, mec=style.SECONDARY,
                           label=f"T = {c} per round")
                    for c in ("1%", "2.5%", "5%", "10%")]
    # Under the panels: the x labels are the last thing read, and the key belongs with
    # them rather than above the titles.
    fig.legend(handles=proxies, loc="lower center", bbox_to_anchor=(0.5, 0.004),
               ncol=len(proxies), frameon=False, fontsize=8.5, labelcolor=style.INK,
               handlelength=2.4, columnspacing=1.5)
    fig.tight_layout(rect=(0, 0.085, 1, 1.0))
    name = args.out or (f"so3_matched_efficacy_650m"
                        f"{'_norep' if args.schedule == 'norep' else ''}.png")
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, dpi=220, facecolor=style.SURFACE)
    print(f"wrote {out / name}")


if __name__ == "__main__":
    main()
