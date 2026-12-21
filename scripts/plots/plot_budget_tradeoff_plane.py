#!/usr/bin/env python
"""`alpha7_tradeoff_plane` with the EDIT BUDGET as the swept variable instead of alpha.

Same plane, same arms, same statistic as `plot_alpha7_families.py` -- which this imports
from, so BASE/GPS_BASE/GPS_0, their colours and markers, the per-init frames and the
coherent bootstrap all have one definition. Two things change:

  alpha7_tradeoff_plane_<metric>   path = alpha 0.25 -> 5, at ONE cell (R8 x T4)
  this one                         path = 1 -> 10% of L per round, at ONE alpha (5)

WHY IT IS A DIFFERENT DECODING FAMILY, not just a different sweep. The alpha grid ran on
the RxT cells, which mask a FIXED COUNT of T residues per round. These runs are the
general masked-Gibbs schedule, masking a FRACTION of L per round over 10 rounds, so a
budget here scales with the protein. The two are not points on one axis and must not be
drawn on one: 12.1 (rounds) and 49 (site rules by round count) both show the schedule
changes the answer, not only the amount of rewriting.

THREE ARMS, NOT FIVE. `relatedness` -- Huang et al.'s own site rule, and the blue pair of
the alpha figure -- was never run on the fractional grid, at any host. The draw loop skips
absent arms rather than substituting a cell from another schedule, so those two simply do
not appear; the subtitle says so rather than leaving a reader to assume they were null.

TWO FAMILIES, NOT FOUR. Only the two 1B-prior hosts ran `off_manifold` on this grid. The
8M/500M family has `random` alone (and no 1% cell), which would be a panel with no GPS-0
and so no §41 comparison; 650M/100M ran none of it.

ALPHA IS FIXED AT 5 and is RAW. One property, so the norm is a constant and raw alpha is
harmless here -- but it is not comparable to the relative grid of `so3_steering_effect`.

Usage (CPU, no queue):
    python scripts/plots/plot_budget_tradeoff_plane.py
    python scripts/plots/plot_budget_tradeoff_plane.py --metric ptm
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import _bootstrap  # noqa: F401,E402

from glp_plm.experiments import style  # noqa: E402
from glp_plm.eval.steering_properties import load_prop  # noqa: E402
from plot_nu_tradeoff import bootstrap, ci  # noqa: E402
from plot_cell_tradeoff_by_alpha import per_init_at  # noqa: E402
from plot_alpha7_families import ARMS, BASE, GPS_0, GPS_BASE, _frame  # noqa: E402

#: (panel label, run root, cell tag). Both carry the 1B-activation prior -- see the module
#: docstring for why the other two families of the alpha figure are absent. The 8M tag is
#: `_8m1b_prior1b`, never `_8m1b_dose`: §64, that family kept the 500M checkpoint.
FAMILIES = [
    ("ESM-2-8M · prior 1B", "runs/esm8m_1b_stream_d24_steer", "_8m1b_prior1b"),
    ("ESM-2-650M · prior 1B", "runs/esm650m_1b_stream_d24_steer", "_650m1b"),
]
#: (label, leaf fragment, ~residues rewritten over 10 rounds at the held-out median L=134).
#: The count is for reading the axis only; nothing is computed from it.
BUDGETS = [("1%", "r10_f1_n20", 13), ("2.5%", "r10_f2.5_n20", 34),
           ("5%", "r10_f5_n20", 67), ("10%", "r10_f10_n20", 134)]
ALPHA = 5.0

#: THE TWO GRIDS, and the site rules are not on both.
#:
#: `frac` is the fractional masked-Gibbs schedule (10 rounds x a % of L), which is the
#: general loop -- but only `random` and `off_manifold` ever ran on it, so it compares two
#: site rules and cannot show that a THIRD behaves differently. `rxt` is the original
#: Huang-regime grid, nine (R, T) cells masking a fixed count per round, where all three
#: rules ran -- `relatedness` is Huang et al.'s own rule, so this is the grid on which the
#: site-selection axis is actually verified against the published one. It exists at the
#: 8M/500M family only.
#:
#: Keeping both is the point: the frac grid says what the method does on the general loop,
#: the rxt grid says that the thing being varied is the site rule. Neither substitutes for
#: the other and no path is ever drawn across them.
GRIDS = {
    "frac": dict(families=FAMILIES, budgets=BUDGETS,
                 sweep="1% → 10% of L masked per round, 10 rounds",
                 note="`relatedness` was never run on this grid: absent, not null",
                 suffix=""),
    "rxt": dict(
        families=[("ESM-2-8M · prior 500M", "runs/uniref50_500m_4096_d24_steering", "")],
        # Ordered by the product R x T, which is the budget; cells that tie on it keep
        # their (R, T) order. 60.1: the nine collapse onto one curve ordered by the
        # product, so this is the order the path is a curve in.
        budgets=sorted(((f"{k}x{t}", f"r{k}_t{t}_n20", k * t)
                        for k in (4, 8, 16) for t in (2, 4, 8)), key=lambda b: b[2]),
        sweep="4x2 → 16x8, i.e. 8 → 128 residues rewritten",
        note="all three site rules ran here, so the site axis is verified against the "
             "published rule",
        suffix="_rxt"),
}
#: Drawn at each arm's WIDEST budget, the end of its path.
ENDPOINT_LABEL = {BASE: "random+naive\n(baseline)", GPS_BASE: "GPS-base", GPS_0: "GPS-0"}


def load_family(root: str, tag: str, budgets):
    """{arm key: {budget label: per-init frame at ALPHA}} for one family."""
    arms: dict[str, dict] = {}
    for rule in ("random", "off_manifold", "relatedness"):
        for blabel, frag, _edits in budgets:
            run = f"{root}/steering_diffmean_hydro_hre_{rule}_gravy_{frag}{tag}"
            if not os.path.isdir(run):
                continue
            for arm, corrected in (("naive", False), ("corrected", True)):
                d = load_prop(run, "gravy", corrected)
                if d is None or ALPHA not in set(d["alpha"].astype(float)):
                    continue
                pi = per_init_at(d, ALPHA)
                # A cell whose folds have not landed is all-NaN on the metric column;
                # keeping it would put the path's vertex at nan and drop the whole arm.
                if not len(pi):
                    continue
                arms.setdefault(f"{rule}|{arm}", {})[blabel] = pi
    return arms


def levels(arms, metric: str, n_boot: int, seed: int, budgets) -> pd.DataFrame:
    """Cell means per (budget, arm), bootstrapped ONE BUDGET AT A TIME.

    The resample is shared across the arms OF ONE BUDGET, never across budgets: the arms
    of a budget are paired on the same init proteins, so that is the comparison the
    interval belongs to. Pooling budgets would tie cells that are separate runs.
    """
    rows = []
    for blabel, _frag, edits in budgets:
        cells = {k: v[blabel] for k, v in arms.items() if blabel in v}
        cells = {k: v for k, v in cells.items() if len(v)}
        if BASE not in cells:
            continue
        shared, means, draws = bootstrap(cells, metric, n_boot, seed)
        for k, m in means.items():
            lo_e, hi_e = ci(draws[k][:, 0])
            lo_f, hi_f = ci(draws[k][:, 1])
            rows.append({"budget": blabel, "edits": edits, "arm": k,
                         "n": len(shared), "eff": m[0], "fold": m[1],
                         "eff_lo": lo_e, "eff_hi": hi_e,
                         "fold_lo": lo_f, "fold_hi": hi_f})
    return pd.DataFrame(rows)


def fig_plane(per_family, metric: str, ylab: str, n: int, g) -> plt.Figure:
    order = [b for b, _f, _e in g["budgets"]]
    fig, axes = plt.subplots(1, len(per_family),
                             figsize=(max(4.7 * len(per_family) + 0.6, 10.4), 4.8),
                             sharey=False)
    axes = np.atleast_1d(axes)
    fig.patch.set_facecolor(style.SURFACE)

    for ax, (label, lv) in zip(axes, per_family):
        _frame(ax)
        # Crosshair at the Huang-style default's WIDEST budget, the analogue of the alpha
        # figure's alpha=5 crosshair: the published default run as hard as this grid runs.
        b = lv[(lv["arm"] == BASE) & (lv["budget"] == order[-1])]
        if len(b):
            ax.axvline(float(b["eff"].iloc[0]), color=style.GRID, lw=1.0, zorder=1)
            ax.axhline(float(b["fold"].iloc[0]), color=style.GRID, lw=1.0, zorder=1)
        for key, (arm_lab, marker, _arm, col, ls) in ARMS.items():
            s = lv[lv["arm"] == key].copy()
            if not len(s):
                continue
            s["o"] = s["budget"].map(order.index)
            s = s.sort_values("o")
            ax.plot(s["eff"], s["fold"], color=col, lw=1.2, alpha=0.55, zorder=3, ls=ls)
            # Marker area grows with the budget, as it grows with alpha in the alpha
            # figure, so the sweep's DIRECTION is visible without reading the labels.
            ax.scatter(s["eff"], s["fold"], s=18 + 26 * s["o"].to_numpy(float),
                       marker=marker, color=col, edgecolors=style.SURFACE,
                       linewidths=0.9, zorder=4, label=arm_lab)
            for _, r in s.iterrows():
                ax.annotate(r["budget"], (r["eff"], r["fold"]), textcoords="offset points",
                            xytext=(0, -11), fontsize=6.4, color=col, ha="center",
                            alpha=0.85, zorder=5)
            top = s[s["budget"] == s["budget"].iloc[-1]]
            if len(top) and key in ENDPOINT_LABEL:
                ax.annotate(ENDPOINT_LABEL[key],
                            (float(top["eff"].iloc[0]), float(top["fold"].iloc[0])),
                            textcoords="offset points", xytext=(7, 5), fontsize=7.0,
                            color=col, fontweight="bold", zorder=6)
        ax.set_title(label, fontsize=9.5, color=style.INK)
        ax.set_xlabel("steering-attributable ΔGRAVY", fontsize=8, color=style.SECONDARY)
        ax.set_ylabel(f"foldability ({ylab}, clean rows)", fontsize=8,
                      color=style.SECONDARY)

    # Only the arms actually drawn: `relatedness` has no cell on this grid, and a key for
    # it would read as "run and flat" rather than "never run".
    drawn = {k for k in ARMS if any((lv["arm"] == k).any() for _l, lv in per_family)}
    handles = [plt.Line2D([], [], ls="", marker=m, color=c, markersize=7, label=lab)
               for k, (lab, m, _a, c, _ls) in ARMS.items() if k in drawn]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(
        "The (efficacy, foldability) plane, swept over the EDIT BUDGET\n"
        f"gravy, α=5 raw, n={n} inits per cell · each path runs {g['sweep']}, "
        "marker size growing in the budget\n"
        "diamond = random, circle = off_manifold, square = relatedness (Huang et al.'s "
        f"own rule)\n{g['note']} · crosshair = the Huang-style default at the widest "
        "budget · cell means, no CIs drawn",
        fontsize=8.5, color=style.INK, y=0.995, va="top")
    fig.tight_layout(rect=(0, 0.07, 1, 0.99))
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="plddt", choices=["plddt", "ptm"])
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="docs/figures")
    ap.add_argument("--grid", choices=sorted(GRIDS), default="frac")
    args = ap.parse_args()
    ylab = {"plddt": "pLDDT", "ptm": "pTM"}[args.metric]
    g = GRIDS[args.grid]

    per_family, ns = [], []
    for label, root, tag in g["families"]:
        arms = load_family(root, tag, g["budgets"])
        if BASE not in arms:
            print(f"skip {label}: no fractional cells on disk under {root} {tag}")
            continue
        lv = levels(arms, args.metric, args.n_boot, args.seed, g["budgets"])
        if not len(lv):
            print(f"skip {label}: no budget has the baseline arm folded")
            continue
        per_family.append((label, lv))
        ns.append(int(lv["n"].max()))
        print(f"\n{label}: {sorted(set(lv['arm']))}")
        for b, _f, e in g["budgets"]:
            s = lv[lv["budget"] == b]
            if not len(s):
                continue
            bits = " | ".join(f"{r['arm']}: {r['eff']:+.3f} / {r['fold']:.1f}"
                              for _, r in s.iterrows())
            print(f"  {b:>5} (~{e:3d} edits, n={int(s['n'].iloc[0])}): {bits}")
    if not per_family:
        raise SystemExit("no families found on disk")

    out = Path(args.outdir) / f"budget_tradeoff_plane{g['suffix']}_{args.metric}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = fig_plane(per_family, args.metric, ylab, min(ns), g)
    fig.savefig(out, dpi=200, facecolor=style.SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
