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
    GLP_RUNS_ROOT=runs python3 scripts/plot_so3_dominance.py \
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


def panel_plane(ax, cells, nat_fold: Optional[float], mlab: str) -> None:
    for c in cells:
        ax.annotate("", xy=(c["fc"], c["gc"]), xytext=(c["fn"], c["gn"]),
                    arrowprops=dict(arrowstyle="-|>", color=style.MUTED, lw=1.0,
                                    alpha=0.55, shrinkA=3, shrinkB=3))
    ax.scatter([c["fn"] for c in cells], [c["gn"] for c in cells], s=34, color=NAIVE,
               edgecolor=style.SURFACE, linewidth=1.0, zorder=4)
    ax.scatter([c["fc"] for c in cells], [c["gc"] for c in cells], s=34, color=CORR,
               edgecolor=style.SURFACE, linewidth=1.0, zorder=4)
    if nat_fold is not None:
        ax.axvline(nat_fold, color=style.BASELINE, lw=1.2, ls=(0, (5, 4)), zorder=1)
        ax.annotate(f"natural starts ({nat_fold:.3g})", (nat_fold, ax.get_ylim()[1]),
                    xytext=(-6, -12), textcoords="offset points", ha="right",
                    color=style.MUTED, fontsize=8.5)
    ax.set_xlabel(f"foldability (clean {mlab})", color=style.INK, fontsize=10)
    ax.set_ylabel("property gained ($\\Delta$GRAVY divergence)", color=style.INK,
                  fontsize=10)
    ax.set_title("Each arrow is one budget, naive $\\rightarrow$ corrected",
                 color=style.INK, fontsize=11, loc="left", pad=7)


def panel_delta(ax, cells, mlab: str, split: float) -> None:
    dx = np.array([c["fc"] - c["fn"] for c in cells])
    dy = np.array([c["gc"] - c["gn"] for c in cells])
    cov = np.array([c["cover"] for c in cells])
    hi = cov >= split
    ax.axhline(0, color=style.BASELINE, lw=1.1, zorder=1)
    ax.axvline(0, color=style.BASELINE, lw=1.1, zorder=1)
    ax.scatter(dx[~hi], dy[~hi], s=30 + 150 * cov[~hi], color=style.MUTED,
               edgecolor=style.SURFACE, linewidth=1.0, zorder=4, alpha=0.85)
    ax.scatter(dx[hi], dy[hi], s=30 + 150 * cov[hi], color=CORR,
               edgecolor=style.SURFACE, linewidth=1.0, zorder=4)
    # Stagger the offsets: the densest cells land on top of each other otherwise.
    lab = sorted((c for c, x, y in zip(cells, dx, dy) if c["cover"] >= 0.85),
                 key=lambda c: -c["cover"])
    for i, c in enumerate(lab):
        x, y = c["fc"] - c["fn"], c["gc"] - c["gn"]
        ax.annotate(f"{c['k']}$\\times${100 * c['frac']:g}%", (x, y),
                    xytext=(9, (-14, 2, 12)[i % 3]), textcoords="offset points",
                    color=style.SECONDARY, fontsize=8.5)
    ax.set_xlabel(f"$\\Delta$ foldability ({mlab}, corrected $-$ naive)",
                  color=style.INK, fontsize=10)
    ax.set_ylabel("$\\Delta$ property gained", color=style.INK, fontsize=10)
    ax.set_title("Right of the vertical line, foldability is not given up",
                 color=style.INK, fontsize=11, loc="left", pad=7)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steer-root", default=None)
    ap.add_argument("--property", default="gravy")
    ap.add_argument("--alpha", type=float, default=5.0)
    ap.add_argument("--metric", choices=("plddt", "ptm"), default="plddt")
    ap.add_argument("--split", type=float, default=0.50,
                    help="coverage above which cells are drawn as the dominating regime")
    ap.add_argument("--natural", help="folded natural-starts dir")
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
    nat = summarise(Path(args.natural), prop_col) if args.natural else None
    nat_fold = nat.get(args.metric) if nat else None
    mlab = "pLDDT" if args.metric == "plddt" else "pTM"

    style.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0), facecolor=style.SURFACE)
    for ax in axes:
        _frame(ax)
    panel_plane(axes[0], cells, nat_fold, mlab)
    panel_delta(axes[1], cells, mlab, args.split)

    proxies = [Line2D([], [], color=NAIVE, lw=0, marker="o", ms=6, label="naive"),
               Line2D([], [], color=CORR, lw=0, marker="o", ms=6,
                      label="with the GLP correction"),
               Line2D([], [], color=style.MUTED, lw=0, marker="o", ms=6,
                      label=f"below {100 * args.split:g}% coverage"),
               Line2D([], [], color=style.MUTED, lw=0, marker="o", ms=4,
                      label="marker size: coverage")]
    fig.legend(handles=proxies, loc="lower center", bbox_to_anchor=(0.5, -0.01),
               ncol=len(proxies), frameon=False, fontsize=8.5, handlelength=1.6,
               columnspacing=1.6, labelcolor=style.INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, facecolor=style.SURFACE)

    dom = [c for c in cells if c["gc"] > c["gn"] and c["fc"] >= c["fn"]]
    hi = [c for c in cells if c["cover"] >= args.split]
    hidom = [c for c in hi if c["gc"] > c["gn"] and c["fc"] >= c["fn"]]
    print(f"wrote {out}  ({len(cells)} folded cells, alpha={args.alpha:g}, {mlab})")
    print(f"  dominates overall: {len(dom)}/{len(cells)}")
    print(f"  dominates at >= {100 * args.split:g}% coverage: {len(hidom)}/{len(hi)}")


if __name__ == "__main__":
    main()
