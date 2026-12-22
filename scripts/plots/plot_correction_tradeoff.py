#!/usr/bin/env python
"""The two axes themselves: property gain (x) against foldability (y), by arm.

The forest plot (`plot_correction_matched_efficacy.py`) reports the correction's offset
at matched efficacy as a number. This draws the plane that number is read off, so the
matched-efficacy comparison is visible as a VERTICAL distance rather than asserted:

  * one point per (cell, alpha) -- the budget grid's cells at alphas 1 and 5, each a mean
    over the held-out starting proteins, with degenerate rows gated out of the fold axis;
  * two series, `naive` and `corrected`, inside uniform-random site selection only (the
    site-selection half of GPS-0 is a different claim and does not transfer, §56/§57);
  * the two parallel lines ARE the estimator: OLS of the fold metric on efficacy plus an
    arm dummy, so their vertical gap is the reported effect, annotated with the
    coherent-bootstrap interval.

The common-slope assumption is what makes one vertical gap meaningful, and it is only
defensible while the two arms' cells OVERLAP in x -- which is exactly what the reader can
now check. Where the corrected arm's cloud sits to the right of the naive one with little
overlap, the gap is an extrapolation and the panel says so.

One panel per instrument, because they disagree and that is the finding: the 3-cell
constant-budget diagonal (the only cells that exist at 650M) cannot detect at 8M an effect
the full 9-cell grid finds there.

Usage:
    python scripts/plots/plot_correction_tradeoff.py
    python scripts/plots/plot_correction_tradeoff.py --metric ptm
    python scripts/plots/plot_correction_tradeoff.py --instruments full   # 9-cell grid, 8M + 650M
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import _bootstrap  # noqa: F401

from glp_plm.experiments import style
import plot_hre_matched_efficacy as H
from plot_correction_matched_efficacy import DIAGONAL, FULL, INSTRUMENTS, RULE


def panel_data(steer_root, name_tag, cells, metric, alphas, n_boot, seed):
    H.STEER_ROOT = Path(steer_root) if steer_root else Path(
        "runs/uniref50_500m_4096_d24_steering")
    H.NAME_TAG = name_tag
    H.CELLS[:] = list(cells)
    data, comp, inits = H.load(metric, alphas)
    inits = sorted(inits)
    if not inits or not data.get(RULE):
        return None
    have = {(k, t) for (k, t, _a) in data[RULE]}
    if [c for c in cells if c not in have]:
        return None
    pts = {"naive": [], "corrected": []}
    for (k, t, a), per_arm in sorted(data[RULE].items()):
        for arm_name, flag in H.ARMS.items():
            if flag not in per_arm:
                continue
            p = H.cell_point(per_arm[flag], inits)
            if p:
                pts[arm_name].append((p[0], p[1], (k, t, a)))
    b = H.bootstrap(data, comp, inits, n_boot, seed, arm_rule=RULE)
    gap = H.ci(b["arm_reg"]) if b["arm_reg"] else None
    return {"pts": pts, "gap": gap, "n_inits": len(inits)}


def fit(pts) -> tuple:
    """OLS y ~ 1 + efficacy + corrected. Returns (b0, b1, b2) or None."""
    xs, ys = [], []
    for arm_name, rows in pts.items():
        for e, y, _c in rows:
            xs.append([1.0, e, 1.0 if arm_name == "corrected" else 0.0])
            ys.append(y)
    if len(xs) < 4:
        return None
    beta, *_ = np.linalg.lstsq(np.asarray(xs), np.asarray(ys), rcond=None)
    return tuple(float(v) for v in beta)


def overlap_frac(pts) -> float:
    """Share of the corrected arm's x-range that the naive arm also covers."""
    a = [e for e, _y, _c in pts["naive"]]
    b = [e for e, _y, _c in pts["corrected"]]
    if not a or not b:
        return 0.0
    lo, hi = max(min(a), min(b)), min(max(a), max(b))
    span = max(b) - min(b)
    return max(0.0, hi - lo) / span if span > 0 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="plddt", choices=["plddt", "ptm"])
    ap.add_argument("--alphas", default="1,5")
    ap.add_argument("--n-boot", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--instruments", default=None,
                    help="comma-separated indices into INSTRUMENTS to draw (default all); "
                         "'full' = the 9-cell grid at both sizes")
    args = ap.parse_args()

    alphas = tuple(float(a) for a in args.alphas.split(","))
    H.PROP = "gravy"
    H.DELTA_COL = "delta_gravy"
    ylab = {"plddt": "pLDDT", "ptm": "pTM"}[args.metric]

    insts = INSTRUMENTS
    if args.instruments == "full":
        insts = [i for i in INSTRUMENTS if i[3] == FULL]
    elif args.instruments:
        insts = [INSTRUMENTS[int(i)] for i in args.instruments.split(",")]

    panels = []
    for label, root, tag, cells in insts:
        d = panel_data(root, tag, cells, args.metric, alphas, args.n_boot, args.seed)
        if d is None:
            print(f"  skipped (cells missing): {label.replace(chr(10), ' ')}")
            continue
        panels.append((label, d))
        g = d["gap"]
        print(f"  {label.replace(chr(10), ' '):<44} gap "
              f"{g[0]:+7.2f} [{g[1]:+.2f}, {g[2]:+.2f}]   "
              f"cells {len(d['pts']['naive'])}/{len(d['pts']['corrected'])}  "
              f"x-overlap {overlap_frac(d['pts']):.0%}")
    if not panels:
        raise SystemExit("nothing to draw")

    fig, axes = plt.subplots(1, len(panels), figsize=(4.0 * len(panels), 4.3),
                             sharey=True)
    if len(panels) == 1:
        axes = [axes]
    fig.patch.set_facecolor(style.SURFACE)
    cols = style.STEERING_ARM_COLORS

    for ax, (label, d) in zip(axes, panels):
        ax.set_facecolor(style.SURFACE)
        for arm_name in ("naive", "corrected"):
            rows = d["pts"][arm_name]
            ax.scatter([r[0] for r in rows], [r[1] for r in rows],
                       s=34, color=cols[arm_name], alpha=0.85, zorder=3,
                       edgecolors="none", label=arm_name)
        b = fit(d["pts"])
        if b:
            lo = min(r[0] for rows in d["pts"].values() for r in rows)
            hi = max(r[0] for rows in d["pts"].values() for r in rows)
            xx = np.linspace(lo, hi, 50)
            ax.plot(xx, b[0] + b[1] * xx, color=cols["naive"], lw=1.4, zorder=2)
            ax.plot(xx, b[0] + b[1] * xx + b[2], color=cols["corrected"], lw=1.4,
                    zorder=2)
            # The gap, drawn where it is estimated: at the mean efficacy.
            xm = 0.5 * (lo + hi)
            ax.annotate("", xy=(xm, b[0] + b[1] * xm + b[2]),
                        xytext=(xm, b[0] + b[1] * xm),
                        arrowprops=dict(arrowstyle="<->", color=style.INK, lw=1.1))
            g = d["gap"]
            ax.text(xm, b[0] + b[1] * xm + b[2] / 2, f"  {g[0]:+.2f}\n  [{g[1]:+.2f}, {g[2]:+.2f}]",
                    fontsize=7.5, color=style.INK, va="center", ha="left")
        ov = overlap_frac(d["pts"])
        ax.set_title(label.replace("\n", " · "), fontsize=8.5, color=style.INK)
        ax.text(0.02, 0.02, f"{len(d['pts']['naive'])} cells/arm · "
                            f"x-overlap {ov:.0%}"
                            + ("" if ov > 0.5 else " — gap is extrapolated"),
                transform=ax.transAxes, fontsize=7, color=style.MUTED)
        ax.set_xlabel("property gain (steering-attributable ΔGRAVY)",
                      fontsize=8, color=style.SECONDARY)
        ax.tick_params(labelsize=7.5, colors=style.MUTED)
        ax.grid(color=style.GRID, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(style.GRID)
    axes[0].set_ylabel(f"foldability ({ylab}, clean rows)", fontsize=8,
                       color=style.SECONDARY)
    # Upper right: the first panel's cloud runs down-and-right, so the corner is free
    # there; upper left sat on top of the low-efficacy cells.
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper right")

    # States what is plotted, not what it means (CLAUDE.md).
    fig.suptitle("Property gain against foldability, by arm, within uniform-random site "
                 "selection\n"
                 f"one point per (cell, alpha); lines are OLS {ylab} ~ efficacy + arm; "
                 f"arrow is the arm offset with its bootstrap interval",
                 fontsize=9, color=style.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    out = Path(args.out or f"docs/figures/correction_tradeoff_{args.metric}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=style.SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
