#!/usr/bin/env python
"""C1's figure: how much property the correction buys over the baseline, by host and budget.

ONE cell family -- the r10 proportional grid, 2.5 / 5 / 10 % of L masked per round over 10
rounds (`chain_logs/chain_dose_r10.sh`) -- at both hosts, with the two methods that grid
ran: the Huang-style default `random + naive` (the baseline) and the same with the GLP
correction applied to every masked position.

ONE statistic throughout: `steering_attributable` property change per init protein,
direction-signed, differenced against that arm's own alpha=0 row, degenerate rows gated
out, bootstrapped over the shared init proteins. The definition lives in
`glp_plm.eval.steering_properties` / `plot_nu_tradeoff`; nothing here redefines it.

WHY A BUDGET AXIS AND NOT A STEERING AXIS. 60.1 showed R and T matter only through their
product, so 10 rounds x {2.5, 5, 10}% is three points of R x T (~34 / 67 / 134 edits at
the gravy held-out median L=134), not three strengths of push. The push is alpha and it is
fixed at 5 raw here. The x label says edits for that reason.

WHY THE SHAPE IS THE POINT. 61 put the between-run SD of this contrast at 0.047, and every
cell on this branch is a single seed. A gap that moves with the budget by more than that
is evidence a seed term cannot manufacture, which one pooled mean is not.

THE TWO HOSTS CARRY DIFFERENT PRIORS (8M: 500M activations; 650M: 1B) and alpha=5 raw is a
~27% larger perturbation in ||h|| units at 8M (56), so the two hosts' LEVELS are not
comparable vertically. What is comparable is each host's gap against its own baseline.

Usage (CPU, no queue):
  python scripts/plots/plot_c1_property.py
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
from glp_plm.eval.steering_properties import load_prop  # noqa: E402
from plot_nu_tradeoff import bootstrap, ci  # noqa: E402
from plot_cell_tradeoff_by_alpha import per_init_at  # noqa: E402
from plot_alpha7_families import BASE, GPS_BASE  # noqa: E402

ALPHA = 5.0
#: The budget the alpha panel is drawn at -- the only one both hosts have run so far, and
#: the largest, where the gap is widest. Index into CELLS.
ALPHA_PANEL_CELL = "10%"
#: Every alpha these cells ran. alpha=0 is ZERO BY CONSTRUCTION for both arms:
#: `steering_attributable` differences each arm against its OWN alpha=0 row, so the panel's
#: origin is a definition, not a measurement. Said in the subtitle, drawn so the two
#: informative alphas are not floating.
ALPHAS = [0.0, 1.0, 5.0]
#: 61.1, measured from the two replicate pairs on disk. Property axis only.
SEED_SD = 0.047

#: (label, run root, name tag, colour). The tag is what keeps a host's cells from
#: colliding with another family's in RunLogger's leaf-keyed metrics dir.
HOSTS = [("ESM-2-8M - prior 500M", "runs/uniref50_500m_4096_d24_steering", "_dose",
          style.ORANGE_MID),
         ("ESM-2-650M - prior 1B", "runs/esm650m_1b_stream_d24_steer", "_650m1b",
          style.PURPLE_DARK)]
#: The same grid at 8M against the 1B prior. HOSTS pairs 8M with the 500M prior and 650M
#: with the 1B one, so a difference between those two panels confounds host with prior
#: budget; this family removes the confound, and HOSTS_ALL is the three-way list for
#: figures that want both comparisons at once. Kept beside HOSTS rather than folded into
#: it so C1's own figure keeps the two curves it was published with.
#:
#: THE TAG IS `_8m1b_prior1b`, NOT `_8m1b_dose` (§64). chain_dose_8m1b.sh set the 1B config
#: without GLP_TRAINED_RUN, so submit_huang_regime.sh kept its 500M checkpoint default and
#: the `_8m1b_dose` cells are byte-identical to the 500M ones -- a panel built on them
#: would draw the 500M prior twice and call one of them 1B. chain_gps0_dose.sh regenerates
#: the family under this tag with the checkpoint stated.
HOST_8M_1B = ("ESM-2-8M - prior 1B", "runs/esm8m_1b_stream_d24_steer", "_8m1b_prior1b",
              style.ORANGE_DARK)
HOSTS_ALL = [HOSTS[0], HOST_8M_1B, HOSTS[1]]
#: (label, leaf fragment, approx edits over 10 rounds at the held-out median L=134).
CELLS = [("2.5%", "r10_f2.5_n20", 34), ("5%", "r10_f5_n20", 67), ("10%", "r10_f10_n20", 134)]
#: The two methods the grid ran. Linestyle, not colour, separates them: colour is the host.
METHODS = [(BASE, "baseline (random + naive)", ":", "D"),
           (GPS_BASE, "+ GLP correction", "-", "o")]


def _frame(ax):
    ax.set_facecolor(style.SURFACE)
    ax.tick_params(labelsize=8, colors=style.MUTED)
    ax.grid(color=style.GRID, lw=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(style.GRID)


def _arms(run: str, prop: str = "gravy"):
    """Both arms of one cell. `prop` is the CSV suffix, i.e. the STEERED property.

    Defaulted to gravy so C1's own published figure is byte-identical; the parameter
    exists because the dose grid now runs charge and instability too, and `per_init_at`
    reads `delta_prop` rather than `delta_gravy`, so nothing below this line is
    property-specific.
    """
    arms = {}
    for arm, corrected in (("naive", False), ("corrected", True)):
        d = load_prop(run, prop, corrected)
        if d is not None:
            arms[f"random|{arm}"] = d
    return arms


def cell_levels(run: str, n_boot: int, seed: int, alpha: float = ALPHA,
                prop: str = "gravy"):
    """{arm: (mean, lo, hi)}, n shared inits, and the paired corrected-minus-naive gap.

    The levels are the PROPERTY axis (column 0 of the bootstrap); the `plddt` column is
    carried along so a caller can read the trade-off off the same resamples. An unfolded
    cell therefore still yields property levels -- `bootstrap` averages with `nanmean` --
    which is what lets the dose grid be read before its folding stage finishes.
    """
    arms = _arms(run, prop)
    cells = {k: per_init_at(d, alpha) for k, d in arms.items()
             if alpha in set(d["alpha"].astype(float))}
    cells = {k: v for k, v in cells.items() if len(v)}
    if BASE not in cells or GPS_BASE not in cells:
        return {}, 0, None
    shared, means, draws = bootstrap(cells, "plddt", n_boot, seed)
    lv = {k: (m[0], *ci(draws[k][:, 0])) for k, m in means.items()}
    dd = draws[GPS_BASE][:, 0] - draws[BASE][:, 0]
    return lv, len(shared), (float(np.median(dd)), *ci(dd))


def load_alpha_panel(n_boot: int, seed: int):
    """Same statistic, one budget, swept over alpha instead of over the budget."""
    frag = {c: f for c, f, _e in CELLS}[ALPHA_PANEL_CELL]
    out = []
    for hlabel, root, tag, col in HOSTS:
        run = f"{root}/steering_diffmean_hydro_hre_random_gravy_{frag}{tag}"
        if not os.path.isdir(run):
            print(f"{hlabel}: alpha panel cell {ALPHA_PANEL_CELL} not on disk")
            continue
        rows = []
        for a in ALPHAS:
            lv, n, gap = cell_levels(run, n_boot, seed, alpha=a)
            if not lv:
                continue
            rows.append((a, lv, n, gap))
            print(f"{hlabel} alpha={a:g} @ {ALPHA_PANEL_CELL}: n={n} "
                  f"baseline={lv[BASE][0]:+.3f} corrected={lv[GPS_BASE][0]:+.3f} "
                  f"gap={gap[0]:+.3f} [{gap[1]:+.3f}, {gap[2]:+.3f}]")
        if rows:
            out.append((hlabel, col, rows))
    return out


def load_grid(n_boot: int, seed: int):
    out = []
    for hlabel, root, tag, col in HOSTS:
        rows = []
        for clabel, frag, edits in CELLS:
            run = f"{root}/steering_diffmean_hydro_hre_random_gravy_{frag}{tag}"
            if not os.path.isdir(run):
                print(f"{hlabel}: {clabel} not on disk yet ({run})")
                continue
            lv, n, gap = cell_levels(run, n_boot, seed)
            if not lv:
                print(f"{hlabel}: {clabel} has no usable rows")
                continue
            rows.append((clabel, edits, lv, n, gap))
            print(f"{hlabel} {clabel} (~{edits} edits): n={n} "
                  f"baseline={lv[BASE][0]:+.3f} corrected={lv[GPS_BASE][0]:+.3f} "
                  f"gap={gap[0]:+.3f} [{gap[1]:+.3f}, {gap[2]:+.3f}]")
        if rows:
            out.append((hlabel, col, rows))
    return out


def fig_dose(grid, apanel, n_boot: int):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), sharey=True)
    fig.patch.set_facecolor(style.SURFACE)
    ax = axes[0]
    _frame(ax)

    order = {c: i for i, (c, _f, _e) in enumerate(CELLS)}
    for hlabel, col, rows in grid:
        # Never draw a segment across a budget that has not run: a line from 2.5% to 10%
        # with no 5% cell asserts a point that does not exist. Contiguous groups only.
        groups, cur = [], []
        for r in rows:
            if cur and order[r[0]] != order[cur[-1][0]] + 1:
                groups.append(cur); cur = []
            cur.append(r)
        if cur:
            groups.append(cur)
        for arm, mlabel, ls, mk in METHODS:
            for gi, grp in enumerate(groups):
                ed = [e for _c, e, _lv, _n, _g in grp]
                m = [lv[arm][0] for _c, _e, lv, _n, _g in grp]
                lo = [lv[arm][0] - lv[arm][1] for _c, _e, lv, _n, _g in grp]
                hi = [lv[arm][2] - lv[arm][0] for _c, _e, lv, _n, _g in grp]
                # Open marker = baseline, filled = corrected, so the pair reads without
                # the legend. One label per arm, on the first group only.
                ax.errorbar(ed, m, yerr=[lo, hi], fmt=mk, ls=ls, ms=6, lw=1.6, color=col,
                            mec=col, mfc=col if arm == GPS_BASE else style.SURFACE,
                            ecolor=col, elinewidth=1.1, capsize=2.5,
                            label=f"{hlabel} - {mlabel}" if gi == 0 else None, zorder=3)
        # The gap drawn where it is read: a tie between the two arms at each budget.
        for _c, e, lv, _n, g in rows:
            ax.annotate("", xy=(e, lv[GPS_BASE][0]), xytext=(e, lv[BASE][0]),
                        arrowprops=dict(arrowstyle="-", color=col, lw=0.9, alpha=0.55))
            ax.annotate(f"{g[0]:+.2f}", (e, 0.5 * (lv[BASE][0] + lv[GPS_BASE][0])),
                        textcoords="offset points", xytext=(6, -3), fontsize=7.5,
                        color=col, fontweight="bold")

    ax.axhline(0, color=style.BASELINE, lw=0.8)
    ax.set_xscale("log")
    # A log axis otherwise draws 4x10^1 / 6x10^1 minors straight through the cell labels.
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([e for _c, _f, e in CELLS])
    ax.set_xticklabels([f"{c}\n~{e}" for c, _f, e in CELLS], fontsize=8.5)
    ax.set_xlabel("edit budget: % of L masked per round x 10 rounds  (~ residues rewritten)",
                  fontsize=9, color=style.SECONDARY)
    ax.set_ylabel("property gain  (steering-attributable dGRAVY)", fontsize=9,
                  color=style.SECONDARY)
    ns = sorted({n for _h, _c, rows in grid for _cl, _e, _lv, n, _g in rows})
    ax.set_title(f"a. over edit budget, at alpha=5 raw\nn={ns[0] if len(ns) == 1 else ns}"
                 " shared init proteins per cell\nbold labels: the paired corrected -"
                 f" naive gap (between-run SD {SEED_SD})",
                 fontsize=8.8, color=style.SECONDARY, loc="left")
    ax.legend(fontsize=7.4, frameon=False, loc="upper left", labelcolor=style.SECONDARY)

    # ------------------------------------------------------- right: the same, over alpha
    ax = axes[1]
    _frame(ax)
    for hlabel, col, rows in apanel:
        al = [a for a, _lv, _n, _g in rows]
        for arm, mlabel, ls, mk in METHODS:
            m = [lv[arm][0] for _a, lv, _n, _g in rows]
            lo = [lv[arm][0] - lv[arm][1] for _a, lv, _n, _g in rows]
            hi = [lv[arm][2] - lv[arm][0] for _a, lv, _n, _g in rows]
            ax.errorbar(al, m, yerr=[lo, hi], fmt=mk, ls=ls, ms=6, lw=1.6, color=col,
                        mec=col, mfc=col if arm == GPS_BASE else style.SURFACE,
                        ecolor=col, elinewidth=1.1, capsize=2.5, zorder=3)
        for a, lv, _n, g in rows:
            if a == 0.0:
                continue
            ax.annotate("", xy=(a, lv[GPS_BASE][0]), xytext=(a, lv[BASE][0]),
                        arrowprops=dict(arrowstyle="-", color=col, lw=0.9, alpha=0.55))
            ax.annotate(f"{g[0]:+.2f}", (a, 0.5 * (lv[BASE][0] + lv[GPS_BASE][0])),
                        textcoords="offset points", xytext=(6, -3), fontsize=7.5,
                        color=col, fontweight="bold")
    ax.axhline(0, color=style.BASELINE, lw=0.8)
    ax.set_xticks(ALPHAS)
    ax.set_xticklabels([f"{a:g}" for a in ALPHAS], fontsize=8.5)
    ax.set_xlabel("steering strength (alpha, raw)", fontsize=9, color=style.SECONDARY)
    ax.set_title(f"b. over steering strength, at one budget ({ALPHA_PANEL_CELL} x 10 rounds)\n"
                 "alpha=0 is zero by construction: each arm is differenced\nagainst its own"
                 " alpha=0 row",
                 fontsize=8.8, color=style.SECONDARY, loc="left")

    fig.text(0.012, 0.012, "steering-attributable, direction-signed, degenerate rows gated, "
             f"{n_boot} bootstrap draws over init proteins.\nHosts are NOT comparable "
             "vertically: different prior, and alpha=5 raw is a ~27% larger perturbation "
             "at 8M.", fontsize=6.8, color=style.MUTED, ha="left", va="bottom")
    fig.suptitle("Property gain per method, against its own baseline, at two hosts.",
                 fontsize=10.5, color=style.INK, x=0.012, ha="left", y=0.992)
    fig.tight_layout(rect=(0, 0.06, 1, 0.955))
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="docs/figures")
    args = ap.parse_args()

    grid = load_grid(args.n_boot, args.seed)
    apanel = load_alpha_panel(args.n_boot, args.seed)
    if not grid:
        raise SystemExit("no dose cells on disk")
    out = Path(args.outdir) / "c1_property_gain.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = fig_dose(grid, apanel, args.n_boot)
    fig.savefig(out, dpi=200, facecolor=style.SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
