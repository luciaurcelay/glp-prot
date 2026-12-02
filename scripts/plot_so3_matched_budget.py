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
from plot_matched_property import crossing, load_deltas, load_plane  # noqa: E402

ARMS = [(BASE, "baseline (no correction)", (0, (1.6, 1.8)), "D", False),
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


def fig_plane(panels, deltas):
    """Foldability against property gain; the tie drawn as the horizontal it is."""
    by_host = {h: (d, lo, hi, ratio) for h, _c, t, d, lo, hi, ratio in deltas
               if t == GPS_BASE}
    fig, axes = plt.subplots(1, len(panels), figsize=(11.4, 4.3))
    fig.patch.set_facecolor(style.SURFACE)
    for i, ((hlabel, col, rows), ax) in enumerate(zip(panels, axes)):
        _frame(ax)
        for arm, _lab, ls, mk, fill in ARMS:
            pts = [(r[2][arm]["prop"], r[2][arm]["fold"]) for r in rows if arm in r[2]]
            if not pts:
                continue
            x, y = zip(*pts)
            ax.plot(x, y, ls=ls, lw=1.8, color=col, zorder=3)
            ax.plot(x, y, mk, ms=6, mec=col, mew=1.4,
                    mfc=col if fill else style.SURFACE, ls="none", zorder=4)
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


def fig_budget(panels):
    """The same foldability, against the knob: how much structure rewriting costs."""
    fig, axes = plt.subplots(1, len(panels), figsize=(11.4, 4.0), sharey=False)
    fig.patch.set_facecolor(style.SURFACE)
    for i, ((hlabel, col, rows), ax) in enumerate(zip(panels, axes)):
        _frame(ax)
        ax.grid(color=style.GRID, lw=0.5, axis="y")
        ed = [r[1] for r in rows]
        for arm, _lab, ls, mk, fill in ARMS:
            y = [r[2][arm]["fold"] for r in rows if arm in r[2]]
            x = [r[1] for r in rows if arm in r[2]]
            ax.plot(x, y, ls=ls, lw=1.8, color=col, zorder=3)
            ax.plot(x, y, mk, ms=6, mec=col, mew=1.4,
                    mfc=col if fill else style.SURFACE, ls="none", zorder=4)
        ax.set_xscale("log")
        ax.set_xticks(ed)
        ax.set_xticklabels([f"{r[0]}\n~{r[1]}" for r in rows], fontsize=8.5)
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
    args = ap.parse_args()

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
           "Each path is one arm over the edit budgets (1 / 2.5 / 5 / 10% of L per round "
           "x 10 rounds), alpha=5 raw.\\nArrow: the tie, read horizontally at the "
           "correction's own property. Panels are not comparable vertically.".replace("\\n", "\n"),
           fontsize=8.5, color=style.MUTED, ha="left", va="top")
    f.legend(handles=proxies, loc="upper right", bbox_to_anchor=(0.995, 0.995),
             ncol=1, frameon=False, fontsize=8.5, labelcolor=style.INK, handlelength=2.4)
    f.tight_layout(rect=(0, 0.02, 1, 0.84))
    f.savefig(out / "so3_matched_efficacy.png", dpi=220, facecolor=style.SURFACE)
    print(f"wrote {out / 'so3_matched_efficacy.png'}")

    g = fig_budget(panels)
    g.suptitle("What rewriting costs: foldability against edit budget", fontsize=11.5,
               color=style.INK, x=0.008, ha="left", y=0.985)
    g.text(0.008, 0.925,
           "Same cells as the property figure, same alpha=5 raw; this is its cost side.\\n"
           "Absolute levels sit on different foldability floors per family and are not "
           "comparable between panels.".replace("\\n", "\n"),
           fontsize=8.5, color=style.MUTED, ha="left", va="top")
    g.legend(handles=proxies, loc="upper right", bbox_to_anchor=(0.995, 0.995),
             ncol=1, frameon=False, fontsize=8.5, labelcolor=style.INK, handlelength=2.4)
    g.text(0.5, 0.035, "edit budget: % of L masked per round x 10 rounds "
                       "(~ residues rewritten)", fontsize=9, color=style.INK, ha="center")
    g.tight_layout(rect=(0, 0.075, 1, 0.845))
    g.savefig(out / "so3_fold_budget.png", dpi=220, facecolor=style.SURFACE)
    print(f"wrote {out / 'so3_fold_budget.png'}")


if __name__ == "__main__":
    main()
