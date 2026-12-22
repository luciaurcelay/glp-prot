#!/usr/bin/env python
"""Section 5.2's figure: what rewriting buys, what it costs, and what governs the cost.

A mix of `plot_rounds_mask_grid.py`'s panel C and `figure_four`'s trade-off plane,
drawn in the house steering style (`glp_plm.experiments.style`) so it sits beside
`so3_steering_effect_5.1_*.png` as one system: orange = naive, purple = the GLP
correction, white surface, hairline grid, one shared legend underneath.

Two panels, because the section makes two claims:
  A  the trade-off itself -- property gained against the foldability it is bought
     with, one point per (rounds x mask) cell, the two arms as two paths. Point
     size encodes coverage, so "move right along the path" reads as "rewrite more".
  B  what governs the cost -- the same cells' pLDDT at alpha=0 (no steering in it
     at all) against coverage. Both arms, because the claim is that they fall
     together: the cost belongs to the decoding loop, not to the correction.

Panel titles say what is plotted, never what it means (CLAUDE.md): the reading --
the fixed point, the saturation, which arm is dominated -- belongs in the caption.

Usage:
    GLP_RUNS_ROOT=runs python3 scripts/plots/plot_so3_budget.py \
        --natural runs/uniref50_500m_4096_d24_steering/natural_starts_hydro \
        --out docs/figures/so3_budget_5.2.png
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

ARMS = [(False, "naive"), (True, "with the GLP correction")]


def collect(root: Path, prop_col: str) -> list[dict]:
    out = []
    for (k, frac), leaf in sorted(AUTO_CELLS.items()):
        d = root / leaf
        if not d.is_dir():
            continue
        s = summarise(d, prop_col)
        if not s.get("n_folded"):
            continue
        s["k"], s["frac"] = k, frac
        s["cover"] = 1.0 - (1.0 - frac) ** k
        out.append(s)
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


def _trend(ax, xs, ys, col) -> None:
    """A LOWESS-free smoother: the points are independent cells, so the line is a
    visual guide to the trend and must not read as a trajectory through them."""
    if len(xs) < 4:
        return
    o = np.argsort(xs)
    x, y = np.asarray(xs)[o], np.asarray(ys)[o]
    w = max(3, len(x) // 4)
    ker = np.ones(w) / w
    pad = w // 2
    sm = np.convolve(np.pad(y, pad, mode="edge"), ker, mode="valid")[:len(x)]
    ax.plot(x, sm, color=col, lw=1.6, alpha=0.5, zorder=2)


def _series(cells, arm, alpha, what, metric="plddt"):
    """(coverage %, value) for one arm; `what` is 'gain' or 'fold'."""
    out = []
    for c in cells:
        v = (c["eff"].get((alpha, arm)) if what == "gain"
             else c["fold_arm"].get((arm, alpha), {}).get(metric))
        if v is not None:
            out.append((100 * c["cover"], float(v), c["k"], c["frac"]))
    return sorted(out)


def panel_gain(ax, cells: list[dict], alpha: float,
               label_cells: set[tuple[int, float]]) -> None:
    for arm, _name in ARMS:
        col = style.steering_arm_color(arm)
        pts = _series(cells, arm, alpha, "gain")
        if not pts:
            continue
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        _trend(ax, xs, ys, col)
        ax.scatter(xs, ys, s=38, color=col, edgecolor=style.SURFACE, linewidth=1.0,
                   zorder=4)
        if arm:
            for x, y, k, f in pts:
                if (k, f) in label_cells:
                    ax.annotate(f"{k}$\\times${100 * f:g}%", (x, y), xytext=(6, 4),
                                textcoords="offset points", color=style.SECONDARY,
                                fontsize=8.5)
    ax.set_ylabel("property gained ($\\Delta$GRAVY divergence)", color=style.INK,
                  fontsize=10)
    ax.set_title("What the rewriting buys", color=style.INK, fontsize=11,
                 loc="left", pad=7)


def panel_fold(ax, cells: list[dict], alpha: float, nat_plddt: Optional[float],
               metric: str = "plddt") -> None:
    for arm, _name in ARMS:
        col = style.steering_arm_color(arm)
        pts = _series(cells, arm, alpha, "fold", metric)
        if not pts:
            continue
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        _trend(ax, xs, ys, col)
        ax.scatter(xs, ys, s=38, color=col, edgecolor=style.SURFACE, linewidth=1.0,
                   zorder=4)
    if nat_plddt is not None:
        ax.axhline(nat_plddt, color=style.BASELINE, lw=1.2, ls=(0, (5, 4)), zorder=1)
        ax.annotate(f"natural starting proteins ({nat_plddt:.3g})", (1, nat_plddt),
                    xytext=(0, 5), textcoords="offset points", color=style.MUTED,
                    fontsize=8.5)
    ax.set_ylabel(f"foldability (clean {'pLDDT' if metric == 'plddt' else 'pTM'})",
                  color=style.INK, fontsize=10)
    lab = ("with no steering in it" if alpha == 0.0
           else f"at $\\alpha{{=}}{alpha:g}$")
    ax.set_title(f"What it costs, {lab}", color=style.INK, fontsize=11,
                 loc="left", pad=7)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steer-root", default=None,
                    help=f"run root holding the cells (default {STEER_ROOT})")
    ap.add_argument("--property", default="gravy")
    ap.add_argument("--alpha", type=float, default=5.0,
                    help="alpha the trade-off panel is read at")
    ap.add_argument("--fold-alpha", type=float, default=None,
                    help="alpha the foldability panel is read at (default: --alpha). "
                         "0 puts no steering in the cost, at the price of the two arms "
                         "nearly coinciding; the steered alphas separate them but pLDDT "
                         "is gamed by degenerate sequences at high coverage.")
    ap.add_argument("--metric", choices=("plddt", "ptm"), default="plddt",
                    help="foldability metric. pLDDT turns back UP past ~80%% coverage "
                         "while pTM stays flat (49.7->67.1 against 0.260->0.280, "
                         "degeneracy flat at 2.5%%): that rise is local confidence "
                         "bought by Leu/Val enrichment, not a better fold.")
    ap.add_argument("--layout", choices=("vertical", "horizontal"), default="vertical")
    ap.add_argument("--natural", help="folded natural-starts dir (the pLDDT reference)")
    ap.add_argument("--out", default="docs/figures/so3_budget_5.2.png")
    ap.add_argument("--label", default="10x0.1,30x0.1,10x0.2,1x0.1,5x0.2",
                    help="cells to annotate in panel A, as RxFRAC, comma separated")
    args = ap.parse_args()

    runs_root = Path(os.environ.get("GLP_RUNS_ROOT", "runs"))
    root = Path(args.steer_root) if args.steer_root else runs_root / STEER_ROOT.name
    if not root.is_dir():
        root = STEER_ROOT
    prop_col = f"delta_{args.property}"          # the CSV column, as the old script builds it
    cells = collect(root, prop_col)
    if not cells:
        raise SystemExit(f"no folded cells under {root}")

    nat = summarise(Path(args.natural), prop_col) if args.natural else None
    nat_plddt = nat.get(args.metric) if nat else None

    label_cells = set()
    for tok in filter(None, (t.strip() for t in args.label.split(","))):
        k, f = tok.split("x")
        label_cells.add((int(k), float(f)))

    style.apply_style()
    if args.layout == "vertical":
        fig, axes = plt.subplots(2, 1, figsize=(6.6, 8.0), facecolor=style.SURFACE,
                                 sharex=True)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6), facecolor=style.SURFACE,
                                 sharex=True)
    for ax in axes:
        _frame(ax)
    # Stacked panels share one x axis, so only the bottom one is labelled.
    for ax in (axes[-1:] if args.layout == "vertical" else axes):
        ax.set_xlabel("coverage: distinct residues rewritten (%)", color=style.INK,
                      fontsize=10)
    panel_gain(axes[0], cells, args.alpha, label_cells)
    panel_fold(axes[1], cells, args.fold_alpha if args.fold_alpha is not None
               else args.alpha, nat_plddt, args.metric)

    proxies = [Line2D([], [], color=style.steering_arm_color(a), lw=2.2, marker="o",
                      ms=5, label=n) for a, n in ARMS]
    fig.legend(handles=proxies, loc="lower center", bbox_to_anchor=(0.5, -0.01),
               ncol=len(proxies), frameon=False, fontsize=8.5, handlelength=2.2,
               columnspacing=1.6, labelcolor=style.INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, facecolor=style.SURFACE)
    print(f"wrote {out}  ({len(cells)} folded cells, alpha={args.alpha:g})")
    for c in sorted(cells, key=lambda c: c["cover"]):
        g = c["eff"].get((args.alpha, True))
        p = c["fold_arm"].get((True, args.alpha), {}).get("plddt")
        p0 = c["fold_arm"].get((True, 0.0), {}).get("plddt")
        print(f"  {c['k']:>2}x{100*c['frac']:<5g}%  cover {100*c['cover']:5.1f}%  "
              f"gain {('%.3f' % g) if g is not None else '  -  '}  "
              f"pLDDT {('%.1f' % p) if p is not None else ' - '}  "
              f"pLDDT@0 {('%.1f' % p0) if p0 is not None else ' - '}")


if __name__ == "__main__":
    main()
