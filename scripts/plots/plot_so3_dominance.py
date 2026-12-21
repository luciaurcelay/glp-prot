#!/usr/bin/env python
"""Section 5.2's claim in one figure: more property at no cost in foldability.

Both panels are per-(rounds x mask) cell and PAIRED -- the two arms of a cell share
its starting proteins, its budget and its alpha, so the only difference between
them is whether `glp_correct` ran. That is what makes "dominates" a statement
about the correction rather than about the budget.

  A  the plane. Each cell is an arrow from its naive arm to its corrected arm.
     Up = more property, right = better foldability, so an arrow pointing
     up-and-right is a cell where the correction costs nothing to buy its gain.
  B  the same thing as a difference, which is where the regime shows: delta-gain
     against delta-pLDDT, one point per cell, sized by coverage. The upper-right
     quadrant is dominance; the upper-left is the ordinary trade-off.

Drawn through `glp_plm.experiments.style` so it reads with so3_steering_effect_5.1.

What the figure must not be used to say: "the correction is free". It is free
only above ~50% coverage. Below that the cells sit in the upper-left quadrant of
panel B -- more property, less foldability -- and the figure shows that too, on
purpose. Quote the regime, not the average over the grid.

Usage:
    GLP_RUNS_ROOT=runs python3 scripts/plots/plot_so3_dominance.py \
        --natural runs/uniref50_500m_4096_d24_steering/natural_starts_hydro \
        --out docs/figures/so3_dominance_5.2.png
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: F401,E402

from analyze_rounds_mask_grid import AUTO_CELLS, STEER_ROOT, summarise  # noqa: E402
from glp_plm.experiments import style  # noqa: E402

NAIVE = style.steering_arm_color(False)
CORR = style.steering_arm_color(True)


def collect(root: Path, prop_col: str, alpha: float, metric: str) -> list[dict]:
    out = []
    for (k, frac), leaf in sorted(AUTO_CELLS.items()):
        d = root / leaf
        if not d.is_dir():
            continue
        s = summarise(d, prop_col)
        if not s.get("n_folded"):
            continue
        gn, gc = s["eff"].get((alpha, False)), s["eff"].get((alpha, True))
        fn = s["fold_arm"].get((False, alpha), {}).get(metric)
        fc = s["fold_arm"].get((True, alpha), {}).get(metric)
        if None in (gn, gc, fn, fc):
            continue
        out.append({"k": k, "frac": frac, "cover": 1.0 - (1.0 - frac) ** k,
                    "gn": float(gn), "gc": float(gc),
                    "fn": float(fn), "fc": float(fc)})
    return out


def _frame(ax) -> None:
    ax.set_facecolor(style.SURFACE)
    ax.grid(True, color=style.GRID, lw=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(style.GRID)
    ax.tick_params(colors=style.MUTED, labelsize=9)


def panel_plane(ax, cells, nat_fold, mlab: str, labels: set) -> None:
    """Property on x, foldability on y: an arrow pointing up-and-right is a budget
    where the correction's extra property cost no foldability."""
    for c in cells:
        ax.annotate("", xy=(c["gc"], c["fc"]), xytext=(c["gn"], c["fn"]),
                    arrowprops=dict(arrowstyle="-|>", color=style.MUTED, lw=1.0,
                                    alpha=0.5, shrinkA=3, shrinkB=3))
    sz = [26 + 150 * c["cover"] for c in cells]
    ax.scatter([c["gn"] for c in cells], [c["fn"] for c in cells], s=sz, color=NAIVE,
               edgecolor=style.SURFACE, linewidth=1.0, zorder=4)
    ax.scatter([c["gc"] for c in cells], [c["fc"] for c in cells], s=sz, color=CORR,
               edgecolor=style.SURFACE, linewidth=1.0, zorder=4)
    # Labels go left of a point in the right half, so they do not run into the
    # neighbouring cell the way the densest ones did.
    gmax = max(c["gc"] for c in cells)
    for c in cells:
        if (c["k"], c["frac"]) in labels:
            right = c["gc"] > 0.55 * gmax
            ax.annotate(f"{c['k']}$\\times${100 * c['frac']:g}%", (c["gc"], c["fc"]),
                        xytext=(-11, 8) if right else (11, 6),
                        ha="right" if right else "left",
                        textcoords="offset points", color=style.SECONDARY,
                        fontsize=8.5)
    if nat_fold is not None:
        ax.axhline(nat_fold, color=style.BASELINE, lw=1.2, ls=(0, (5, 4)), zorder=1)
        ax.annotate(f"natural starting proteins ({nat_fold:.3g})",
                    (ax.get_xlim()[1], nat_fold), xytext=(-4, 6), ha="right",
                    textcoords="offset points", color=style.MUTED, fontsize=8.5)
    ax.set_xlabel("property gained ($\\Delta$GRAVY divergence)", color=style.INK,
                  fontsize=10)
    ax.set_ylabel(f"foldability (clean {mlab})", color=style.INK, fontsize=10)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steer-root", default=None)
    ap.add_argument("--property", default="gravy")
    ap.add_argument("--alpha", type=float, default=5.0)
    ap.add_argument("--metric", choices=("plddt", "ptm"), default="plddt")
    ap.add_argument("--max-coverage", type=float, default=None,
                    help="drop cells above this coverage (0-1). Use 0.66 to stop where "
                         "the corrected arm's composition crosses the naive arm's and "
                         "starts moving FURTHER from natural: past that point pLDDT "
                         "rises on amino-acid composition rather than on folding, so "
                         "the axis no longer measures what it is labelled.")
    ap.add_argument("--natural", help="folded natural-starts dir")
    ap.add_argument("--label", default="1x0.1,3x0.1,10x0.025,10x0.1,30x0.1,10x0.2",
                    help="cells annotated with their rounds x mask, as RxFRAC")
    ap.add_argument("--out", default="docs/figures/so3_dominance_5.2.png")
    args = ap.parse_args()

    runs_root = Path(os.environ.get("GLP_RUNS_ROOT", "runs"))
    root = Path(args.steer_root) if args.steer_root else runs_root / STEER_ROOT.name
    if not root.is_dir():
        root = STEER_ROOT
    prop_col = f"delta_{args.property}"
    cells = collect(root, prop_col, args.alpha, args.metric)
    if not cells:
        raise SystemExit(f"no folded cells under {root}")
    if args.max_coverage is not None:
        kept = [c for c in cells if c["cover"] <= args.max_coverage]
        print(f"  coverage cut at {100 * args.max_coverage:g}%: "
              f"{len(cells) - len(kept)} cells dropped, {len(kept)} kept")
        cells = kept
    nat = summarise(Path(args.natural), prop_col) if args.natural else None
    nat_fold = nat.get(args.metric) if nat else None
    mlab = "pLDDT" if args.metric == "plddt" else "pTM"

    style.apply_style()
    labels = set()
    for tok in filter(None, (t.strip() for t in args.label.split(","))):
        kk, ff = tok.split("x")
        labels.add((int(kk), float(ff)))
    fig, ax = plt.subplots(1, 1, figsize=(5.8, 4.8), facecolor=style.SURFACE)
    _frame(ax)
    panel_plane(ax, cells, nat_fold, mlab, labels)

    proxies = [Line2D([], [], color=NAIVE, lw=0, marker="o", ms=6, label="naive"),
               Line2D([], [], color=CORR, lw=0, marker="o", ms=6,
                      label="with the GLP correction"),
               Line2D([], [], color=style.MUTED, lw=0, marker="o", ms=4,
                      label="marker size: coverage")]
    fig.legend(handles=proxies, loc="lower center", bbox_to_anchor=(0.5, -0.005),
               ncol=3, frameon=False, fontsize=8.5, handlelength=1.4,
               columnspacing=1.4, labelcolor=style.INK)
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, facecolor=style.SURFACE)

    dom = [c for c in cells if c["gc"] > c["gn"] and c["fc"] >= c["fn"]]
    right = [c for c in cells if c["gc"] > c["gn"]]
    df = [c["fc"] - c["fn"] for c in cells]
    print(f"wrote {out}  ({len(cells)} folded cells, alpha={args.alpha:g}, {mlab})")
    print(f"  more property: {len(right)}/{len(cells)}")
    print(f"  and no foldability given up: {len(dom)}/{len(cells)}")
    print(f"  mean delta foldability: {sum(df) / len(df):+.2f}")


if __name__ == "__main__":
    main()
