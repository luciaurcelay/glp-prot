#!/usr/bin/env python
"""rounds_mask_grid's two rows on the NO-REPLACEMENT rectangle: rounds on x.

Rows: what the budget buys (steering-attributable up-down divergence) and what it costs
(clean pLDDT). x is ROUNDS. One line per mask fraction, both arms on every line.

WHICH PRIOR, AND WHY NOT 1B. This rectangle exists only against the 500M prior. At the
1B prior the no-replacement family is r10 alone -- four mask fractions, one round count
-- so the rounds axis cannot be drawn there at all, and nothing in this figure can be
re-pointed at 1B by changing a directory. The RxT campaign exists to build it.

WHY ROUNDS AND COVERAGE ARE DIFFERENT AXES HERE AND NOT IN THE r10 FAMILY. Without
replacement each round takes fresh sites, so coverage is min(1, R x f). At a FIXED round
count that makes coverage a relabelling of the mask fraction, which is why the r10
figure has one axis. Varying R, the same coverage is reached by different (R, f) pairs
-- 10x5%, 5x10% and 2x20% all rewrite about half the protein with very different
numbers of passes -- so rounds is its own axis, and the lines crossing is the point.

Eight lines per panel. Identity is the mask fraction's HUE; the arm is linestyle plus
marker fill (hollow and dashed = naive), never color alone, so the four same-hue pairs
read as pairs and the vertical gap inside each is the correction's effect.

Divergence per arm is mean(up) - mean(down), each direction first differenced against
THAT ARM's own alpha=0 row for the same start, because the correction moves the
property on its own at alpha=0. Foldability is mean clean pLDDT at the same top alpha.

Usage:
  GLP_RUNS_ROOT=/path/to/runs python3 scripts/plot_rounds_grid_norep.py
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: F401,E402

from plot_mask_grid_8m1b_norep import divergence  # noqa: E402
from glp_plm.experiments import style  # noqa: E402

ROUNDS = [1, 2, 3, 5, 7, 10, 20, 30]
MASKS = [(2.5, "m025"), (5.0, "m05"), (10.0, "m10"), (20.0, "m20")]
LEAF = ("steering_diffmean_hydro_mwin_random_gravy_r{r}_{m}_n20_norep{suffix}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/figures/rounds_grid_norep_500m.png")
    args = ap.parse_args()

    root = Path(args.root or (Path(os.environ.get("GLP_RUNS_ROOT", "runs"))
                              / "uniref50_500m_4096_d24_steering"))
    series: dict = {}
    for pct, m in MASKS:
        for r in ROUNDS:
            d = root / LEAF.format(r=r, m=m, suffix=args.suffix)
            if not d.is_dir():
                continue
            got = divergence(d, "delta_gravy", args.n_boot, args.seed)
            if got is None:
                continue
            vals, fold, cov, n = got
            for arm in (False, True):
                series.setdefault((pct, arm), []).append(
                    (r, vals[arm][0], fold[(True, arm)][0], cov))
            print(f"{r:>3}x{pct:<5g}% (cov {cov:5.1f}%, n={n}): div naive "
                  f"{vals[False][0]:+6.3f} corr {vals[True][0]:+6.3f} | pLDDT "
                  f"{fold[(True, False)][0]:5.1f} / {fold[(True, True)][0]:5.1f}")
    if not series:
        raise SystemExit("no cells on disk")

    style.apply_style()
    cmap = plt.get_cmap("viridis")
    hue = {pct: cmap(0.08 + 0.74 * i / max(len(MASKS) - 1, 1))
           for i, (pct, _) in enumerate(MASKS)}
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 7.2), sharex=True,
                             facecolor=style.SURFACE)
    for ax in axes:
        ax.set_facecolor(style.SURFACE)
        ax.grid(True, color=style.GRID, lw=0.7, alpha=0.85)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(style.GRID)
        ax.tick_params(colors=style.MUTED, labelsize=9)

    for (pct, arm), v in sorted(series.items()):
        v.sort()
        col = hue[pct]
        ls = "-" if arm else (0, (4, 3))
        mfc = col if arm else style.SURFACE
        for ax, idx in ((axes[0], 1), (axes[1], 2)):
            ax.plot([p[0] for p in v], [p[idx] for p in v], color=col, lw=1.8, ls=ls,
                    marker="o", ms=5.0, mfc=mfc, mec=col, mew=1.4, zorder=3)

    axes[0].axhline(0, color=style.BASELINE, lw=1.0, zorder=1)
    axes[0].set_ylabel("what it buys: divergence, up $-$ down ($\\Delta$GRAVY)",
                       color=style.INK, fontsize=10)
    axes[1].set_ylabel("what it costs: clean pLDDT", color=style.INK, fontsize=10)
    axes[1].set_xlabel("rounds (no replacement, so coverage $=$ rounds $\\times$ mask)",
                       color=style.INK, fontsize=10)
    axes[1].set_xscale("log")
    axes[1].set_xticks(ROUNDS)
    axes[1].set_xticklabels([str(r) for r in ROUNDS])
    axes[1].minorticks_off()

    h = [Line2D([], [], color=hue[p], lw=2.4, label=f"{p:g}% per round")
         for p, _ in MASKS]
    h += [Line2D([], [], color=style.MUTED, lw=1.8, ls=(0, (4, 3)), marker="o", ms=5,
                 mfc=style.SURFACE, mec=style.MUTED, label="naive (hollow, dashed)"),
          Line2D([], [], color=style.MUTED, lw=1.8, marker="o", ms=5,
                 label="GLP-corrected (filled, solid)")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, -0.005), ncol=3,
               frameon=False, fontsize=8.5, labelcolor=style.INK, columnspacing=1.3)
    fig.tight_layout(rect=(0, 0.085, 1, 1))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, facecolor=style.SURFACE)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
