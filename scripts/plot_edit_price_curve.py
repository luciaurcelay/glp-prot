#!/usr/bin/env python
"""Two panels over residues edited: what you gain, and what you pay.

The finding this draws (from `adhoc_edit_price_curve.py`, 54 folded cells, alpha=5,
corrected arm): property change is LINEAR in the number of distinct residues rewritten
(+0.024 dGRAVY each, flat from the 3rd residue to the 138th), while foldability is
CONCAVE -- the first ~20 edits cost 0.55 pLDDT each and everything past ~40 costs about
nothing. So the per-edit price gets CHEAPER with budget, and a stopping rule has nothing
to exploit: the structure is already spent by the time it could stop.

Panels, not a single price curve: a ratio of two slopes hides which of them is doing the
work, and here the whole result is that one is a line and the other is a knee.

Figure states what is plotted; the reading goes in the caption (CLAUDE.md).

Usage:
    python scripts/plot_edit_price_curve.py --out docs/figures/edit_price_curve.png
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import _bootstrap  # noqa: F401

from adhoc_edit_price_curve import cell_rows, hre_cells, norep_cells, ols
from analyze_rounds_mask_grid import AUTO_CELLS, STEER_ROOT
from glp_plm.experiments import style

#: Where the pLDDT slope has flattened, read off the terciles (-0.55 / -0.32 / +0.03).
#: Drawn as a band, not a threshold: it is where the knee is, not a decision boundary.
KNEE = (0.0, 40.0)


def collect(alpha: float, arm: bool):
    cells = {**{str(k): v for k, v in AUTO_CELLS.items()}, **{str(k): v for k, v in norep_cells().items()}, **hre_cells()}
    out = []
    for _, leaf in sorted(cells.items()):
        got = cell_rows(STEER_ROOT / leaf)
        if got and (alpha, arm) in got:
            out.append(got[(alpha, arm)])
    return sorted(out, key=lambda d: d["edits"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=5.0)
    ap.add_argument("--arm", choices=("naive", "corrected"), default="corrected")
    ap.add_argument("--out", default="docs/figures/edit_price_curve.png")
    args = ap.parse_args()

    pts = collect(args.alpha, args.arm == "corrected")
    if len(pts) < 8:
        raise SystemExit(f"only {len(pts)} cells with fold+efficacy; nothing to draw")

    E = [d["edits"] for d in pts]
    F = [d["efficacy"] for d in pts]
    P = [d["plddt"] for d in pts]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.3))
    for ax in (ax1, ax2):
        ax.axvspan(*KNEE, color=style.MUTED, alpha=0.12, lw=0)
        ax.set_xlabel("distinct residues rewritten (measured)")
        ax.grid(alpha=0.25, lw=0.6)

    # Left: the gain. Straight line, fitted over the whole range.
    ax1.scatter(E, F, s=26, color=style.PURPLE_DARK, zorder=3, edgecolor="white", lw=0.5)
    s, b, r = ols(E, F)
    xs = [min(E), max(E)]
    ax1.plot(xs, [s * x + b for x in xs], color=style.PURPLE_DARK, lw=1.4, ls="--")
    ax1.set_ylabel("property change (steering-attributable $\\Delta$GRAVY)")
    ax1.set_title(f"gain: linear, {s:+.4f} per residue  (r={r:+.3f})", fontsize=10)

    # Right: the cost. Log fit, because that is what wins (r=-0.83 vs -0.70).
    ax2.scatter(E, P, s=26, color=style.ORANGE_DARK, zorder=3, edgecolor="white", lw=0.5)
    ls, lb, lr = ols([math.log(max(x, 0.5)) for x in E], P)
    grid = [min(E) + i * (max(E) - min(E)) / 120 for i in range(121)]
    ax2.plot(grid, [ls * math.log(max(x, 0.5)) + lb for x in grid],
             color=style.ORANGE_DARK, lw=1.4, ls="--")
    ax2.set_ylabel("clean-row pLDDT")
    ax2.set_title(f"cost: concave, log fit r={lr:+.3f}", fontsize=10)

    ax1.annotate("first ~40 edits: all of the structural cost",
                 xy=(20, max(F) * 0.97), fontsize=8, color=style.MUTED, ha="center")

    fig.suptitle(f"What one edit buys and what it costs "
                 f"($\\alpha$={args.alpha:g}, {args.arm} arm, {len(pts)} folded cells)",
                 fontsize=11)
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    print(f"wrote {out}  ({len(pts)} cells, {min(E):.0f}-{max(E):.0f} edits)")


if __name__ == "__main__":
    main()
