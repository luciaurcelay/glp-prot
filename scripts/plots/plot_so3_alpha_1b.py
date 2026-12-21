#!/usr/bin/env python
"""SO3's alpha figure on the 1B prior: steering strength on x, at one edit budget.

The third of the SO3 set, and the one that holds the DECODING BUDGET fixed:

  so3_steering_effect  x = alpha      30 rounds x 10%, three properties, 8M / 500M prior
  so3_property_gain    x = budget     alpha fixed at 5, hydrophobicity, 1B prior
  this one             x = alpha      10 rounds x 10%, hydrophobicity, 1B prior

So it is `so3_steering_effect`'s question asked of the newer prior and the shorter
decoding loop: does the correction still fan the two directions apart as the push grows?

THE GRID IS THREE POINTS (alpha 0, 1, 5 raw) because that is what the dose family ran;
there is no denser sweep on this prior. Drawn on an even categorical axis for that reason
-- three points on a linear alpha axis invite a slope to be read off them, and 0 -> 1 -> 5
is not evenly spaced in push.

ALPHA IS RAW HERE, not relative: the dose family was launched on a raw grid. Raw alpha is
in units of 1/||v||, which is harmless with ONE property (the norm is a constant) but
would make a multi-property panel three different perturbation sizes. That is why this
figure is hydrophobicity only, and why `so3_steering_effect` -- which has all three --
uses the relative family instead.

Statistic and row set come from `analyze_cross_property.py` (load/cell), as in the other
two: steering-attributable change, each arm differenced against its own alpha=0 run,
degenerate sequences gated out.

Usage (CPU, no queue):
  python scripts/plots/plot_so3_alpha_1b.py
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

from analyze_cross_property import cell, load  # noqa: E402
from glp_plm.experiments import style  # noqa: E402

RUNS_ROOT = os.environ.get("GLP_RUNS_ROOT", "runs")
#: (panel title, run root, leaf). Both carry the 1B-activation prior. The 8M tag is
#: `_8m1b_prior1b`, never `_8m1b_dose` (§64: that family kept the 500M checkpoint).
HOSTS = [("ESM-2-8M", "esm8m_1b_stream_d24_steer",
          "steering_diffmean_hydro_hre_random_gravy_r10_f10_n20_8m1b_prior1b"),
         ("ESM-2-650M", "esm650m_1b_stream_d24_steer",
          "steering_diffmean_hydro_hre_random_gravy_r10_f10_n20_650m1b")]
ARMS = [(False, "without the GLP correction", style.ORANGE_MID),
        (True, "with the GLP correction", style.PURPLE_DARK)]
DIRECTIONS = [("up", "-", "o"), ("down", (0, (2.2, 1.8)), "s")]


def mean_sem(v) -> tuple[float, float]:
    return float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(len(v)))


def panel(ax, R, alphas, title: str, show_y: bool) -> None:
    ax.set_facecolor(style.SURFACE)
    ax.set_axisbelow(True)
    ax.grid(color=style.GRID, lw=0.5, axis="y")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(style.GRID)
    ax.tick_params(labelsize=8.5, colors=style.MUTED, length=3)
    ax.axhline(0, color=style.MUTED, lw=0.8, zorder=1)

    for corrected, _lab, col in ARMS:
        curves = {}
        for direction, ls, mk in DIRECTIONS:
            vals = [cell(R["clean"], direction, corrected, a) for a in alphas]
            keep = [i for i, v in enumerate(vals) if len(v) >= 2]
            m = np.array([np.mean(vals[i]) for i in keep])
            e = np.array([mean_sem(vals[i])[1] for i in keep])
            curves[direction] = (np.array(keep, float), m)
            ax.errorbar(keep, m, yerr=e, fmt=mk, ls=ls, ms=5, lw=1.9, color=col,
                        mec=col, mfc=col, ecolor=col, elinewidth=1.0, capsize=2.5,
                        zorder=4 if corrected else 3)
        if set(curves) == {"up", "down"} and len(curves["up"][0]) == len(curves["down"][0]):
            ax.fill_between(curves["up"][0], curves["down"][1], curves["up"][1],
                            color=col, alpha=0.1, lw=0, zorder=2)

    ax.set_xticks(np.arange(len(alphas), dtype=float))
    ax.set_xticklabels([f"{a:g}" for a in alphas], fontsize=9)
    ax.set_xlim(-0.3, len(alphas) - 0.7)
    ax.set_title(title, fontsize=10.5, color=style.INK, loc="left", pad=7)
    if show_y:
        ax.set_ylabel("steering-attributable change in GRAVY", fontsize=9.5,
                      color=style.INK)
    else:
        ax.tick_params(labelleft=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=RUNS_ROOT)
    ap.add_argument("--outdir", default="docs/figures")
    args = ap.parse_args()

    runs = []
    for title, root, leaf in HOSTS:
        d = Path(args.root) / root / leaf
        if not d.is_dir():
            raise SystemExit(f"not on disk: {d}")
        runs.append((load(d, 0.0, None), title))
    grids = {tuple(sorted({r["alpha"] for r in R["clean"]})) for R, _t in runs}
    if len(grids) != 1:
        raise SystemExit(f"hosts do not share an alpha grid: {sorted(grids)}")
    alphas = sorted(grids.pop())

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.1), sharey=True)
    fig.patch.set_facecolor(style.SURFACE)
    for i, (ax, (R, title)) in enumerate(zip(axes, runs)):
        panel(ax, R, alphas, title, show_y=(i == 0))
        for d, _l, _m in DIRECTIONS:
            n = len(cell(R["clean"], d, True, alphas[-1]))
            print(f"{title} {d}: n={n} at alpha={alphas[-1]:g}")

    from matplotlib.lines import Line2D
    proxies = [Line2D([], [], color=c, lw=2.2, label=l) for _c, l, c in ARMS] + \
              [Line2D([], [], color=style.MUTED, lw=1.6, ls=ls, marker=mk, ms=4.5,
                      label=f"steered {d}") for d, ls, mk in DIRECTIONS]
    fig.suptitle("Steering hydrophobicity on the 1B-activation prior",
                 fontsize=11.5, color=style.INK, x=0.008, ha="left", y=0.985)
    fig.text(0.008, 0.925,
             "20 held-out start proteins per direction, 10 rounds at 10% of L, random "
             "sites.\nEach arm differenced against its own alpha=0 run; bars are SEM.",
             fontsize=8.5, color=style.MUTED, ha="left", va="top")
    fig.legend(handles=proxies, loc="upper right", bbox_to_anchor=(0.995, 0.995),
               ncol=2, frameon=False, fontsize=8.5, handlelength=2.2,
               columnspacing=1.4, labelcolor=style.INK)
    fig.text(0.5, 0.04, "steering strength alpha (raw)", fontsize=9,
             color=style.INK, ha="center")
    fig.tight_layout(rect=(0, 0.075, 1, 0.87))
    out = Path(args.outdir) / "so3_alpha_1b.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, facecolor=style.SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
