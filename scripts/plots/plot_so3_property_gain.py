#!/usr/bin/env python
"""SO3's property figure: the steering-attributable property change, by edit budget.

A presentation cut of `plot_c1_property.py`, and it imports that module's loader so the
statistic has ONE definition: `steering_attributable` dGRAVY per init protein,
direction-signed, each arm differenced against its OWN alpha=0 row, degenerate rows
gated, bootstrapped over the shared init proteins.

TWO DIFFERENCES FROM C1'S FIGURE, both so this one can be read without its caption:

1. BOTH HOSTS CARRY THE 1B PRIOR (8M and 650M), where C1's pair is 8M/500M against
   650M/1B. C1 keeps that pair because it is what the workshop figure was published with;
   here the prior is held fixed, so the two panels differ in host alone. That is also the
   only pair for which the 1% budget exists on disk.
2. FOUR BUDGETS, 1 / 2.5 / 5 / 10 % of L per round over 10 rounds (~13 / 34 / 67 / 134
   residues rewritten at the held-out median L=134). The 1% cell is chain_dose_f1.sh's,
   still missing from C1's own CELLS list.

The gap between the arms is SHADED rather than only labelled: the figure's claim is the
separation, and a band shows it at every budget at once. Levels are comparable between
the panels (same prior, same alpha in raw units), which is why one y axis is shared.

Usage (CPU, no queue):
  python scripts/plots/plot_so3_property_gain.py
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
from plot_c1_property import ALPHA, SEED_SD, cell_levels  # noqa: E402
from glp_plm.eval.steering_properties import PROPERTIES  # noqa: E402
from plot_alpha7_families import BASE, GPS_BASE  # noqa: E402

#: (panel title, run root, name tag, colour). Both carry the 1B prior -- see the module
#: docstring. The 8M tag is `_8m1b_prior1b`, never `_8m1b_dose` (§64: that family kept the
#: 500M checkpoint and is byte-identical to the 500M cells).
HOSTS = [("ESM-2-8M", "runs/esm8m_1b_stream_d24_steer", "_8m1b_prior1b", style.ORANGE_MID),
         ("ESM-2-650M", "runs/esm650m_1b_stream_d24_steer", "_650m1b", style.PURPLE_DARK)]
#: (label, leaf fragment, approx residues rewritten over 10 rounds at median L=134).
CELLS = [("1%", "r10_f1_n20", 13), ("2.5%", "r10_f2.5_n20", 34),
         ("5%", "r10_f5_n20", 67), ("10%", "r10_f10_n20", 134)]


def load(n_boot: int, seed: int, prop: str = "gravy") -> list[tuple]:
    #: The leaf infix is NOT the property key for gravy (its runs are named `hydro`),
    #: so the name comes from the registry rather than from the key.
    leaf = PROPERTIES[prop].leaf
    out = []
    for title, root, tag, col in HOSTS:
        rows = []
        for clabel, frag, edits in CELLS:
            run = f"{root}/steering_diffmean_{leaf}_hre_random_{prop}_{frag}{tag}"
            if not os.path.isdir(run):
                print(f"{title}: {clabel} not on disk ({run})")
                continue
            lv, n, gap = cell_levels(run, n_boot, seed, prop=prop)
            if not lv:
                print(f"{title}: {clabel} has no usable rows")
                continue
            rows.append((clabel, edits, lv, n, gap))
            print(f"{title} {clabel} (~{edits} edits): n={n} "
                  f"baseline={lv[BASE][0]:+.3f} corrected={lv[GPS_BASE][0]:+.3f} "
                  f"gap={gap[0]:+.3f} [{gap[1]:+.3f}, {gap[2]:+.3f}]")
        if rows:
            out.append((title, col, rows))
    return out


def panel(ax, title: str, col: str, rows: list[tuple], show_y: bool,
          unit: str = "GRAVY") -> None:
    ax.set_facecolor(style.SURFACE)
    ax.set_axisbelow(True)
    ax.grid(color=style.GRID, lw=0.5, axis="y")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(style.GRID)
    ax.tick_params(labelsize=8.5, colors=style.MUTED, length=3)
    ax.axhline(0, color=style.GRID, lw=1, zorder=1)

    # CATEGORICAL X, with a zero-edit anchor prepended. The budgets are ~13/34/67/134,
    # so a linear axis crowds the left and a log one cannot show 0 at all. Even spacing
    # also stops the eye reading the slope between budgets as a rate.
    #
    # THE ANCHOR IS A DEFINITION, NOT A MEASUREMENT, and is drawn as such (hollow dot, no
    # error bar, its own tick label): with no residues rewritten the sequence is the init
    # protein, so the steering-attributable change is exactly 0 for both arms. It is here
    # because without it both curves begin mid-air at the 1% budget and the growth from
    # nothing is invisible.
    x = np.arange(len(rows) + 1, dtype=float)
    base = np.array([0.0] + [lv[BASE][0] for _c, _e, lv, _n, _g in rows])
    corr = np.array([0.0] + [lv[GPS_BASE][0] for _c, _e, lv, _n, _g in rows])

    # The separation, as area. Drawn under the lines so neither marker is dimmed.
    ax.fill_between(x, base, corr, color=col, alpha=0.13, lw=0, zorder=2)

    for arm, ls, mk, fill in ((BASE, (0, (1.6, 1.8)), "D", style.SURFACE),
                              (GPS_BASE, "-", "o", col)):
        m = np.array([lv[arm][0] for _c, _e, lv, _n, _g in rows])
        lo = m - np.array([lv[arm][1] for _c, _e, lv, _n, _g in rows])
        hi = np.array([lv[arm][2] for _c, _e, lv, _n, _g in rows]) - m
        ax.plot(x, np.r_[0.0, m], ls=ls, lw=1.9, color=col, zorder=3)
        ax.errorbar(x[1:], m, yerr=[lo, hi], fmt=mk, ls="none", ms=6, color=col,
                    mec=col, mfc=fill, mew=1.4, ecolor=col, elinewidth=1.1,
                    capsize=2.5, zorder=4)
    ax.plot([0], [0], "o", ms=5, mfc=style.SURFACE, mec=style.MUTED, mew=1.2, zorder=4)

    # ONE number per panel, at the widest budget: the figure's claim is the separation,
    # and the shaded band already carries it at every budget. The 5% and 10% gaps agree
    # to 0.01 at both hosts, so a second label would repeat this one.
    _c, _e, lv, _n, g = rows[-1]
    ax.annotate(f"{g[0]:+.2f}", xy=(x[-1], 0.5 * (lv[BASE][0] + lv[GPS_BASE][0])),
                xytext=(7, 0), textcoords="offset points", fontsize=9, color=col,
                fontweight="bold", va="center", ha="left", zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels(["0\nnone"] + [f"{c}\n~{int(e)}" for c, e, _lv, _n, _g in rows],
                       fontsize=8.5)
    ax.set_xlim(-0.35, len(rows) + 0.42)
    ax.set_title(title, fontsize=10.5, color=style.INK, loc="left", pad=8)
    if show_y:
        ax.set_ylabel(f"steering-attributable change in {unit}", fontsize=9.5,
                      color=style.INK)
    else:
        ax.tick_params(labelleft=False)


def figure(grid, n_boot: int, prop: str = "gravy"):
    fig, axes = plt.subplots(1, len(grid), figsize=(9.6, 4.5), sharey=True)
    axes = np.atleast_1d(axes)
    fig.patch.set_facecolor(style.SURFACE)
    for i, ((title, col, rows), ax) in enumerate(zip(grid, axes)):
        panel(ax, title, col, rows, show_y=(i == 0),
              unit=PROPERTIES[prop].unit)
    # Legend drawn from neutral proxies, not from a panel's artists: colour is the host
    # here, so an orange key beside both panels would read as "this row is the 8M one".
    from matplotlib.lines import Line2D
    proxies = [Line2D([], [], color=style.INK, ls=(0, (1.6, 1.8)), lw=1.8, marker="D",
                      ms=5.5, mfc=style.SURFACE, mec=style.INK, mew=1.3,
                      label="no correction (Huang-style default)"),
               Line2D([], [], color=style.INK, ls="-", lw=1.8, marker="o", ms=5.5,
                      mfc=style.INK, mec=style.INK, label="+ GLP correction")]
    fig.suptitle(f"{PROPERTIES[prop].label}: change from steering, with and without "
                 "the GLP correction",
                 fontsize=11.5, color=style.INK, x=0.008, ha="left", y=0.985)
    fig.text(0.008, 0.922,
             "Both hosts carry the 1B-activation prior; steering strength alpha = 5 (raw); "
             "n = 39 held-out start proteins per point.\nEach arm differenced against its own "
             "alpha=0 run; bars are 95% CI. At zero edits both arms are zero by construction.",
             fontsize=8.5, color=style.MUTED, ha="left", va="top")
    fig.text(0.5, 0.04, "edit budget: % of L masked per round x 10 rounds "
                        "(~ residues rewritten)",
             fontsize=9, color=style.INK, ha="center")
    leg = axes[0].legend(handles=proxies, loc="upper left", frameon=False,
                         fontsize=8.5, handlelength=2.4, labelcolor=style.INK,
                         borderaxespad=0.6, handletextpad=0.7)
    for t in leg.get_texts():
        t.set_color(style.INK)
    fig.tight_layout(rect=(0, 0.075, 1, 0.885))
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="docs/figures")
    ap.add_argument("--property", default="gravy", choices=sorted(PROPERTIES))
    args = ap.parse_args()
    grid = load(args.n_boot, args.seed, args.property)
    if not grid:
        raise SystemExit("no dose cells on disk")
    #: gravy keeps the published filename; the other two get their own, so a
    #: regenerated gravy panel never silently replaces a charge one.
    suffix = "" if args.property == "gravy" else f"_{args.property}"
    out = Path(args.outdir) / f"so3_property_gain{suffix}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = figure(grid, args.n_boot, args.property)
    fig.savefig(out, dpi=220, facecolor=style.SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
