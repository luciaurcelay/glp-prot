#!/usr/bin/env python
"""The seven-alpha R8xT4 gravy grid at FOUR GLP families: host crossed with prior budget.

What this reads. The `_a7` / `_8m1b_a7` / `_650m_a7` / `_650m1b_a7` cells written by
chain_alpha7.sh + chain_8m1b.sh + chain_a7_fix.sh (2026-11-24), 560 folded rows per cell,
alphas 0,0.25,0.5,1,2,3,5. alpha=0 is each arm's own per-init baseline, so efficacy is
steering-attributable (§13 finding 1) and the pairing is per (direction, init).

Why four families rather than §56's two hosts. `off_manifold` ranks residues by the GLP's
OWN density and the correction is the same model, so the prior's training budget is not a
nuisance parameter -- it is the operator. §56 compared an 8M host whose GLP saw 500M
activations against a 650M host whose GLP saw 100M, confounding host with budget. The 2x2
here holds each fixed in turn.

Two figures:
  alpha7_contrast_curves_<metric>.png
      GPS-0's two half-contrasts and the whole method against the Huang-style baseline, as
      a function of alpha, one line per family, on both axes of the §41 criterion. Bands are 95% coherent-bootstrap CIs ON THE CONTRAST
      (paired resamples of the shared inits), so band-excludes-zero IS the significance
      test here -- unlike cell_tradeoff_by_alpha.py, whose bars are on cell means.
  alpha7_tradeoff_plane_<metric>.png
      The (efficacy, foldability) plane per family, with each arm's alpha sweep drawn as a
      path from alpha=0.25 to alpha=5, so the sweep direction is visible rather than one
      alpha being picked.

Hue = host (orange 8M, purple 650M); shade + linestyle = the prior's activation budget.
Families are therefore separable without colour (the ORANGE_DARK/PURPLE_DARK adjacency is
below style.py's normal-vision dE floor).

Usage:
    python scripts/plots/plot_alpha7_families.py
    python scripts/plots/plot_alpha7_families.py --metric ptm
"""
from __future__ import annotations

import argparse
import os
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from glp_plm.experiments import style
from glp_plm.eval.steering_properties import load_prop
from plot_nu_tradeoff import bootstrap, ci
from plot_cell_tradeoff_by_alpha import per_init_at

# (label, run root, cell tag, colour, linestyle)
FAMILIES = [
    ("ESM-2-8M · prior 500M", "runs/uniref50_500m_4096_d24_steering", "_a7",
     style.ORANGE_LIGHT, "--"),
    ("ESM-2-8M · prior 1B", "runs/esm8m_1b_stream_d24_steer", "_8m1b_a7",
     style.ORANGE_DARK, "-"),
    ("ESM-2-650M · prior 100M", "runs/esm650m_100m_4096_d24_steer", "_650m_a7",
     style.PURPLE_LIGHT, "--"),
    ("ESM-2-650M · prior 1B", "runs/esm650m_1b_stream_d24_steer", "_650m1b_a7",
     style.PURPLE_DARK, "-"),
]
ALPHAS = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0]

#: Edit-budget grids this figure can be drawn on. `cell` is the run-name fragment and
#: `tags` says, per family label, which cell tag that family's run carries on THIS grid —
#: a family absent from `tags` has no cell on the grid and is dropped.
#:
#: r16_t2 is the SAME 32-edit budget as r8_t4 split the other way (§38's Huang-regime
#: sweep), but it was run before the seven-alpha grid, so it has three alphas (0, 1, 5)
#: and therefore TWO interior points per path, and it exists only at the 500M/100M prior
#: budgets — there is no 1B-prior cell on it, so `--families 1b` is empty there.
GRIDS = {
    "r8_t4": {"cell": "r8_t4", "alphas": ALPHAS,
              "tags": {"ESM-2-8M · prior 500M": "_a7", "ESM-2-8M · prior 1B": "_8m1b_a7",
                       "ESM-2-650M · prior 100M": "_650m_a7",
                       "ESM-2-650M · prior 1B": "_650m1b_a7"}},
    "r16_t2": {"cell": "r16_t2", "alphas": [1.0, 5.0],
               "tags": {"ESM-2-8M · prior 500M": "", "ESM-2-650M · prior 100M": "_650m"}},
}
#: Set in main() from --grid; the cell fragment every run name is built from.
CELL = "r8_t4"

BASE = "random|naive"            # the Huang-style default
GPS_BASE = "random|corrected"    # + the correction
GPS_0 = "off_manifold|corrected"  # + density site selection = GPS-0

# The two halves GPS-0 decomposes into, plus the whole.
CONTRASTS = [
    ("the correction\nGPS-base − Huang default", GPS_BASE, BASE),
    ("the site selection\nGPS-0 − GPS-base", GPS_0, GPS_BASE),
    ("the whole method\nGPS-0 − Huang default", GPS_0, BASE),
]
#: Text drawn at each arm's alpha=5 endpoint.
ENDPOINT_LABEL = {BASE: "random+naive\n(baseline)", GPS_BASE: "GPS-base",
                  GPS_0: "GPS-0", "relatedness|corrected": "relatedness\n(Huang)"}
#: (label, marker, arm, colour). `off_manifold|naive` is deliberately absent from the
#: PLANE: it is the site rule with no correction, which the contrast figure shows carries
#: nothing on either axis, and a fourth path made the panels unreadable. It is still
#: loaded and still used by `the site selection` contrast.
#:
#: Colour is per ARM KEY, not per naive/corrected. Sharing one colour between GPS-base and
#: GPS-0 and distinguishing them by marker shape alone was unreadable at this point size
#: -- and those two are the comparison the figure exists for.
#: `relatedness` is Huang et al.'s own site rule (their Algorithm 1), so it is the
#: published baseline this whole comparison is against and it gets its own hue rather
#: than sharing the arm colours. It exists ONLY for the 8M/500M family right now, so it
#: is absent from the other three panels; the draw loop skips arms with no rows.
#: (label, marker, arm, colour, linestyle)
ARMS = {BASE: ("random + naive (baseline)", "D", "naive", style.ORANGE_MID, ":"),
        GPS_BASE: ("GPS-base (random + corr)", "D", "corrected", style.PURPLE_LIGHT, ":"),
        GPS_0: ("GPS-0 (off_man + corr)", "o", "corrected", style.PURPLE_DARK, "-"),
        "relatedness|naive": ("relatedness + naive", "s", "naive", style.BLUE_LIGHT, "--"),
        "relatedness|corrected": ("relatedness + corr (Huang)", "s", "corrected",
                                  style.BLUE_DARK, "--")}


def load_family(root: str, tag: str):
    """{arm key: per-init frame} for every alpha, for one family."""
    arms = {}
    for rule in ("random", "off_manifold", "relatedness"):
        # `relatedness` was run before the seven-alpha grid and exists only as the
        # 3-alpha cell (0/1/5), untagged. Fall back to it so Huang et al.'s own rule can
        # be drawn at all; its path then has TWO interior points (α=1, α=5) against the
        # others' six, which the subtitle states. Everything else still requires the
        # tagged cell, so no other arm can silently come from a different run.
        run = f"{root}/steering_diffmean_hydro_hre_{rule}_gravy_{CELL}_n20{tag}"
        if rule == "relatedness" and not os.path.isdir(run):
            alt = f"{root}/steering_diffmean_hydro_hre_{rule}_gravy_{CELL}_n20"
            if os.path.isdir(alt):
                run = alt
        for arm, corrected in (("naive", False), ("corrected", True)):
            d = load_prop(run, "gravy", corrected)
            if d is not None:
                arms[f"{rule}|{arm}"] = d
    return arms


def contrasts_and_levels(arms, metric: str, n_boot: int, seed: int):
    """Per alpha: paired contrast draws for each pair in CONTRASTS, and cell means."""
    rows, levels = [], []
    for alpha in ALPHAS:
        # Only ask for alphas an arm actually ran: `relatedness` comes from the 3-alpha
        # cell, and per_init_at on a missing alpha raises rather than returning empty.
        cells = {k: per_init_at(d, alpha) for k, d in arms.items()
                 if alpha in set(d["alpha"].astype(float))}
        cells = {k: v for k, v in cells.items() if len(v)}
        if BASE not in cells:
            continue
        shared, means, draws = bootstrap(cells, metric, n_boot, seed)
        for k, m in means.items():
            lo_e, hi_e = ci(draws[k][:, 0])
            lo_f, hi_f = ci(draws[k][:, 1])
            levels.append({"alpha": alpha, "arm": k, "n": len(shared),
                           "eff": m[0], "fold": m[1],
                           "eff_lo": lo_e, "eff_hi": hi_e,
                           "fold_lo": lo_f, "fold_hi": hi_f})
        for name, hi, lo in CONTRASTS:
            if hi not in cells or lo not in cells:
                continue
            row = {"alpha": alpha, "contrast": name, "n": len(shared)}
            for axis, col in (("eff", 0), ("fold", 1)):
                dd = draws[hi][:, col] - draws[lo][:, col]
                c_lo, c_hi = ci(dd)
                row[axis] = float(np.median(dd))
                row[f"{axis}_lo"], row[f"{axis}_hi"] = c_lo, c_hi
            rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(levels)


def _frame(ax):
    ax.set_facecolor(style.SURFACE)
    ax.tick_params(labelsize=7.5, colors=style.MUTED)
    ax.grid(color=style.GRID, lw=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(style.GRID)


def fig_curves(per_family, metric: str, ylab: str, n: int) -> plt.Figure:
    fig, axes = plt.subplots(len(CONTRASTS), 2, figsize=(10.2, 9.6), sharex=True)
    fig.patch.set_facecolor(style.SURFACE)
    axis_lab = [("eff", "Δ steering-attributable ΔGRAVY"), ("fold", f"Δ {ylab}")]

    for r, (name, _, _) in enumerate(CONTRASTS):
        for c, (axis, lab) in enumerate(axis_lab):
            ax = axes[r][c]
            _frame(ax)
            ax.axhline(0.0, color=style.INK, lw=0.9, alpha=0.45, zorder=2)
            for (label, _, _, col, ls), (con, _lv) in per_family.items_pairs():
                s = con[con["contrast"] == name].sort_values("alpha")
                if not len(s):
                    continue
                ax.fill_between(s["alpha"], s[f"{axis}_lo"], s[f"{axis}_hi"],
                                color=col, alpha=0.11, lw=0, zorder=3)
                ax.plot(s["alpha"], s[axis], color=col, ls=ls, lw=1.7, zorder=4,
                        marker="o", markersize=3.6, label=label)
                # Filled ring where the paired CI clears zero -- the cell's own test.
                sig = s[(s[f"{axis}_lo"] > 0) | (s[f"{axis}_hi"] < 0)]
                ax.scatter(sig["alpha"], sig[axis], s=54, facecolors="none",
                           edgecolors=col, linewidths=1.6, zorder=5)
            ax.set_xscale("log")
            ax.minorticks_off()
            ax.set_xticks(ALPHAS)
            ax.set_xticklabels([f"{a:g}" for a in ALPHAS])
            ax.set_ylabel(lab, fontsize=8, color=style.SECONDARY)
            if r == 0:
                ax.set_title(["efficacy axis", "foldability axis"][c],
                             fontsize=9.5, color=style.INK)
            if r == len(CONTRASTS) - 1:
                ax.set_xlabel("steering strength α", fontsize=8,
                              color=style.SECONDARY)
        axes[r][0].text(-0.20, 0.5, name, transform=axes[r][0].transAxes,
                        rotation=90, va="center", ha="center", fontsize=9,
                        color=style.INK, fontweight="bold")

    handles = [plt.Line2D([], [], color=col, ls=ls, lw=1.8, marker="o",
                          markersize=4, label=label)
               for label, _, _, col, ls in FAMILIES]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(
        f"GPS-0 decomposed against steering strength, at {len(FAMILIES)} GLP families "
        f"({_grid_label()}, gravy, n={n} inits per cell)\n"
        "host crossed with the prior's activation budget · bands are 95% "
        "coherent-bootstrap CIs ON THE CONTRAST (paired); a ringed marker is a cell "
        "whose CI clears zero\nefficacy is differenced against each arm's own α=0 "
        f"run; {ylab} is the absolute mean over clean (non-degenerate) rows",
        fontsize=8.5, color=style.INK, y=0.995, va="top")
    fig.tight_layout(rect=(0.03, 0.05, 1, 1.0))
    return fig


def fig_plane(per_family, metric: str, ylab: str, n: int) -> plt.Figure:
    fig, axes = plt.subplots(1, len(FAMILIES),
                             figsize=(max(3.3 * len(FAMILIES) + 0.4, 8.2), 4.2),
                             sharey=True)
    axes = np.atleast_1d(axes)
    fig.patch.set_facecolor(style.SURFACE)
    arm_cols = style.STEERING_ARM_COLORS

    for ax, ((label, _, _, _col, _ls), (_con, lv)) in zip(axes,
                                                          per_family.items_pairs()):
        _frame(ax)
        b = lv[(lv["arm"] == BASE) & (lv["alpha"] == ALPHAS[-1])]
        if len(b):
            ax.axvline(float(b["eff"].iloc[0]), color=style.GRID, lw=1.0, zorder=1)
            ax.axhline(float(b["fold"].iloc[0]), color=style.GRID, lw=1.0, zorder=1)
        for key, (arm_lab, marker, arm, col, ls) in ARMS.items():
            s = lv[lv["arm"] == key].sort_values("alpha")
            if not len(s):
                continue
            ax.plot(s["eff"], s["fold"], color=col, lw=1.2, alpha=0.55, zorder=3, ls=ls)
            ax.scatter(s["eff"], s["fold"], s=18 + 26 * np.arange(len(s)),
                       marker=marker, color=col, edgecolors=style.SURFACE,
                       linewidths=0.9, zorder=4, label=arm_lab)
            # Every named arm gets its text, the baseline included: three similar paths
            # in one panel are easy to mix up, and the baseline in particular is the one
            # everything else is read against.
            top = s[s["alpha"] == ALPHAS[-1]]
            if len(top) and key in ENDPOINT_LABEL:
                x, y = float(top["eff"].iloc[0]), float(top["fold"].iloc[0])
                # An endpoint high in the panel would put its two-line label over the
                # panel title, so the text goes BELOW the marker there. Decided from the
                # data, not per figure: the r16_t2 grid moves these points around.
                lo, hi = lv["fold"].min(), lv["fold"].max()
                high = (y - lo) > 0.90 * max(hi - lo, 1e-9)
                nlines = ENDPOINT_LABEL[key].count("\n") + 1
                dy = -(4 + 8 * nlines) if high else 5
                ax.annotate(ENDPOINT_LABEL[key], (x, y),
                            textcoords="offset points", xytext=(7, dy), fontsize=7.0,
                            color=col, fontweight="bold")
        ax.set_title(label, fontsize=9.5, color=style.INK)
        ax.set_xlabel("steering-attributable ΔGRAVY", fontsize=8,
                      color=style.SECONDARY)
    axes[0].set_ylabel(f"foldability ({ylab}, clean rows)", fontsize=8,
                       color=style.SECONDARY)

    handles = [plt.Line2D([], [], ls="", marker=m, color=c, markersize=7,
                          label=lab) for lab, m, _a, c, _ls in ARMS.values()]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, 0.0))
    # THE relatedness CAVEAT IS DERIVED, NOT TYPED. It used to be the literal string
    # "(8M/500M only, α=1 and 5)", which was true of the four-family figure when it was
    # written and is false of --families 1b, where that rule has the full seven-alpha
    # grid at both hosts. A claim baked into a PNG goes stale against its own panel.
    rel = "relatedness|corrected"
    fams = [lab for (lab, *_r), (_c, lv) in per_family.items_pairs()
            if (lv["arm"] == rel).any()]
    ras = sorted({float(a) for (_s, (_c, lv)) in per_family.items_pairs()
                  for a in lv[lv["arm"] == rel]["alpha"]})
    if not fams:
        rel_note = "square = relatedness (no cell on this grid)"
    elif ras == sorted(ALPHAS) and len(fams) == len(list(per_family.items_pairs())):
        rel_note = "square = relatedness"
    else:
        where = "all families" if len(fams) == len(list(per_family.items_pairs())) \
            else "/".join(f.split("·")[-1].strip() for f in fams) + " only"
        rel_note = (f"square = relatedness ({where}, "
                    f"α={', '.join(f'{a:g}' for a in ras)})")
    npts = "" if len(ALPHAS) > 2 else f" ({len(ALPHAS)} points)"
    # This middle line is assembled from the data (grid, alpha range, which families
    # carry `relatedness`), so its LENGTH varies between figures and it has overflowed
    # the canvas before. Wrap it rather than trusting it to fit.
    markers = (f"each path runs α={ALPHAS[0]:g} → {ALPHAS[-1]:g}{npts} with marker size "
               f"growing in α · diamond = random sites, circle = off_manifold, {rel_note}")
    fig.suptitle(
        f"The (efficacy, foldability) plane per family, swept over α ({_grid_label()}, "
        f"gravy, n={n} inits per cell)\n"
        + "\n".join(textwrap.wrap(markers, 108)) + "\n"
        "crosshair = the Huang-style default at α=5 · cell means, no CIs drawn — "
        "read differences off the curve figure",
        fontsize=8.5, color=style.INK, y=0.995, va="top")
    fig.tight_layout(rect=(0, 0.08, 1, 0.98))
    return fig


def _grid_label() -> str:
    """'R8×T4' from the cell fragment — typed once, in GRIDS, and nowhere else."""
    r, t = CELL.split("_")
    return f"R{r[1:]}×T{t[1:]}"


class _Pairs(dict):
    """FAMILIES-ordered iteration over (family spec, (contrasts, levels))."""

    def items_pairs(self):
        for spec in FAMILIES:
            if spec[0] in self:
                yield spec, self[spec[0]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="plddt", choices=["plddt", "ptm"])
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="docs/figures")
    # The 2x2 of host x prior budget is the point of the four panels, so dropping two of
    # them is a deliberate narrowing, not a default: `1b` keeps the prior fixed at 1B and
    # leaves host as the only difference, which is the pair the paper reports. It writes
    # its own file rather than overwriting the 2x2.
    ap.add_argument("--families", default="all", choices=["all", "1b"])
    # The edit budget. r8_t4 is the grid every §38+ cell uses; r16_t2 is the same 32
    # edits split the other way, and it predates the seven-alpha grid -- see GRIDS.
    ap.add_argument("--grid", default="r8_t4", choices=sorted(GRIDS))
    args = ap.parse_args()
    ylab = {"plddt": "pLDDT", "ptm": "pTM"}[args.metric]

    global CELL
    grid = GRIDS[args.grid]
    CELL = grid["cell"]
    ALPHAS[:] = grid["alphas"]
    # A family keeps its colour and linestyle and only its cell tag changes with the
    # grid; one with no cell on this grid is dropped here rather than failing later.
    FAMILIES[:] = [(lab, root, grid["tags"][lab], col, ls)
                   for (lab, root, _t, col, ls) in FAMILIES if lab in grid["tags"]]
    stem_suffix = "" if args.grid == "r8_t4" else f"_{args.grid}"
    if args.families == "1b":
        FAMILIES[:] = [f for f in FAMILIES if "1B" in f[0]]
        stem_suffix += "_1b"
    if not FAMILIES:
        raise SystemExit(f"--grid {args.grid} has no cells for --families {args.families}")

    per_family, ns = _Pairs(), []
    for label, root, tag, _col, _ls in FAMILIES:
        arms = load_family(root, tag)
        if BASE not in arms:
            print(f"skip {label}: no cells on disk under {root}{tag}")
            continue
        con, lv = contrasts_and_levels(arms, args.metric, args.n_boot, args.seed)
        per_family[label] = (con, lv)
        ns.append(int(lv["n"].max()))
        print(f"{label}: {len(con)} contrast rows, n={lv['n'].max()} shared inits")
    if not per_family:
        raise SystemExit("no families found on disk")
    n = ns[0] if len(set(ns)) == 1 else min(ns)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for fn, stem in ((fig_curves, "alpha7_contrast_curves"),
                     (fig_plane, "alpha7_tradeoff_plane")):
        fig = fn(per_family, args.metric, ylab, n)
        out = outdir / f"{stem}{stem_suffix}_{args.metric}.png"
        fig.savefig(out, dpi=200, facecolor=style.SURFACE)
        plt.close(fig)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
