#!/usr/bin/env python
"""SO3's efficacy figure: bidirectional steering of three properties, with and without the
GLP correction.

A presentation cut of `plot_divergence_three_properties.py --mode directions`, and it
imports that analysis's `load`/`cell` so the row set and the steering-attributable
differencing have ONE definition (`analyze_cross_property.py`, the efficacy table
tab:steer-efficacy).

WHY A SECOND SCRIPT AND NOT A FLAG. The figure it replaces, `steer_fig_divergence.png`,
states none of its own conditions, so a reader (and its own author, 2026-12-02) cannot
tell what grid, how many starts, which direction set or which decoding budget produced
it. Everything that figure assumed silently is printed here: the three `--alpha-mode
relative` n40 runs, 40 held-out starts per direction, t_start 0.7, 30 rounds, degenerate
sequences gated out. It is additive -- nothing about the published figure changes.

RELATIVE ALPHA IS LOAD-BEARING. Raw alpha is in units of 1/||v|| and the three contrast
vectors have different norms, so a shared raw grid would be three different perturbation
sizes and the panels could not be read side by side. The runs are refused below unless
they share one grid.

The y axes are each property's own units and are NOT comparable between panels; the
shared statement is the SHAPE -- the corrected arm fans apart, the naive one does not.
For panels on one axis in pool-SD units, use the parent script's --mode divergence.

Usage (CPU, no queue):
  python scripts/plot_so3_steering_effect.py
"""
from __future__ import annotations

import argparse
import csv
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
from glp_plm.eval.steering_properties import find_run_csv, run_property  # noqa: E402
from glp_plm.experiments import style  # noqa: E402

ROOT = os.environ.get("GLP_RUNS_ROOT", "runs") + "/steering_crg"
#: (run leaf, panel title, y-axis unit). The three properties of §14, the only family run
#: with `--alpha-mode relative`.
RUNS = [("steering_diffmean_hydro_rel_gravy_n40", "Hydrophobicity", "GRAVY"),
        ("steering_diffmean_charge_rel_charge_n40", "Net charge", "charge per residue"),
        ("steering_diffmean_instability_rel_instability_n40", "Instability",
         "Guruprasad index")]
#: colour = arm, line = direction. Two visual channels, two variables, no third.
ARMS = [(False, "without the GLP correction", style.ORANGE_MID),
        (True, "with the GLP correction", style.PURPLE_DARK)]
DIRECTIONS = [("up", "-", "o"), ("down", (0, (2.2, 1.8)), "s")]


def mean_sem(v) -> tuple[float, float]:
    return float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(len(v)))


def panel(ax, R, alphas, title: str, unit: str) -> None:
    ax.set_facecolor(style.SURFACE)
    ax.set_axisbelow(True)
    ax.grid(color=style.GRID, lw=0.5, axis="y")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(style.GRID)
    ax.tick_params(labelsize=8, colors=style.MUTED, length=3)
    ax.axhline(0, color=style.MUTED, lw=0.8, zorder=1)

    x = np.arange(len(alphas), dtype=float)
    for corrected, _lab, col in ARMS:
        curves = {}
        for direction, ls, mk in DIRECTIONS:
            vals = [cell(R["clean"], direction, corrected, a) for a in alphas]
            keep = [i for i, v in enumerate(vals) if len(v) >= 2]
            m = np.array([np.mean(vals[i]) for i in keep])
            e = np.array([mean_sem(vals[i])[1] for i in keep])
            curves[direction] = (np.array(keep, float), m)
            ax.errorbar(keep, m, yerr=e, fmt=mk, ls=ls, ms=4.2, lw=1.7, color=col,
                        mec=col, mfc=col, ecolor=col, elinewidth=0.9, capsize=2,
                        zorder=4 if corrected else 3)
        # The separation between the two directions, as area: that fan IS the efficacy,
        # and shading it says so without a second panel of up-minus-down.
        if set(curves) == {"up", "down"} and len(curves["up"][0]) == len(curves["down"][0]):
            ax.fill_between(curves["up"][0], curves["down"][1], curves["up"][1],
                            color=col, alpha=0.1, lw=0, zorder=2)

    ax.set_xticks(x)
    ax.set_xticklabels([("0" if a == 0 else f"{a:.2f}".lstrip("0")) for a in alphas],
                       fontsize=8)
    ax.set_xlim(-0.35, len(alphas) - 0.55)
    ax.set_title(title, fontsize=10.5, color=style.INK, loc="left", pad=7)
    ax.set_ylabel(unit, fontsize=8.5, color=style.MUTED, labelpad=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--outdir", default="docs/figures")
    args = ap.parse_args()

    runs = []
    for leaf, title, unit in RUNS:
        d = Path(args.root) / leaf
        path = find_run_csv(d)
        run_property(list(csv.DictReader(open(path))), path)      # validates the property
        runs.append((load(d, 0.0, None), title, unit))
    grids = {tuple(sorted({r["alpha"] for r in R["clean"]})) for R, _t, _u in runs}
    if len(grids) != 1:
        raise SystemExit(f"runs do not share an alpha grid: {sorted(grids)}")
    alphas = sorted(grids.pop())

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 4.0))
    fig.patch.set_facecolor(style.SURFACE)
    for ax, (R, title, unit) in zip(axes, runs):
        panel(ax, R, alphas, title, unit)
        n = max(len(cell(R["clean"], d, True, alphas[-1])) for d, _l, _m in DIRECTIONS)
        print(f"{title}: n={n} at the top alpha, grid={['%.3f' % a for a in alphas]}")

    from matplotlib.lines import Line2D
    proxies = [Line2D([], [], color=c, lw=2.2, label=l) for _c, l, c in ARMS] + \
              [Line2D([], [], color=style.MUTED, lw=1.6, ls=ls, marker=mk, ms=4,
                      label=f"steered {d}") for d, ls, mk in DIRECTIONS]
    fig.suptitle("Steering three whole-sequence properties, in both directions",
                 fontsize=11.5, color=style.INK, x=0.008, ha="left", y=0.985)
    fig.text(0.008, 0.925,
             "ESM-2-8M. 40 held-out start proteins per direction, 30 decoding rounds, "
             "t_start 0.7, degenerate sequences gated out.",
             fontsize=8.5, color=style.MUTED, ha="left", va="top")
    fig.legend(handles=proxies, loc="upper right", bbox_to_anchor=(0.995, 0.995),
               ncol=2, frameon=False, fontsize=8.5, handlelength=2.2,
               columnspacing=1.4, labelcolor=style.INK)
    fig.text(0.5, 0.055,
             "steering strength alpha, in units of the contrast vector's norm "
             "(relative mode, so one x position is one perturbation size in all three panels)",
             fontsize=8.5, color=style.INK, ha="center")
    fig.text(0.008, 0.012,
             "Steering-attributable change: each arm differenced against its own alpha=0 "
             "run. Bars: SEM over start proteins. Panels share the alpha grid; their y "
             "units differ and are not comparable.",
             fontsize=7, color=style.MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.105, 1, 0.885))
    out = Path(args.outdir) / "so3_steering_effect.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, facecolor=style.SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
