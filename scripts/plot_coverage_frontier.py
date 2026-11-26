#!/usr/bin/env python
"""How much of the protein each arm has to rewrite to reach a given property change.

The claim this draws: the corrected arm reaches the same property change while touching
LESS of the sequence. Axes are chosen so that reads directly -- x is the property target,
y is the coverage needed to hit it, and the better arm is the LOWER curve.

An arm can reach a target two ways: edit more of the protein, or push harder (alpha). The
frontier allows both, so each arm is represented by its best setting rather than by one
arbitrary cell: every (cell, alpha) pair it ran is a point at
(coverage, property change), and the frontier is the smallest coverage among the points
that reach the target. That is the estimator the paper's sentence describes.

COVERAGE, not edit count. Masking draws T of L positions every round WITH replacement
(19.1: the schedule deviates from Huang et al. 4.1.1, which specifies without), so R x T
counts edit OPERATIONS and over-counts how much of the protein is touched. The expected
distinct fraction is 1 - (1 - T/L)^R, computed per cell from that cell's own mean length.
A cell with R=16, T=8 does 128 operations on a ~134-residue protein and still only
reaches ~62% coverage.

Targets are 0.25 / 0.50 / 0.75 / 1.00 dGRAVY -- the same four `plot_hre_matched_efficacy`
preregistered, reused so this figure cannot be accused of choosing them after seeing the
answer. A target beyond an arm's reach yields no point and the arm's curve stops there,
which is itself informative: the baseline runs out of grid before the corrected arm does.

Uncertainty is a bootstrap over the held-out starting proteins, resampled COHERENTLY: one
resample of the init ids is applied to every cell, every alpha and both arms, so the
ratio between the two arms' coverages stays paired and the protein-to-protein variance
cancels instead of being counted twice.

No fold metric enters. This figure is about reach, not foldability -- those are separate
claims and `plot_correction_matched_efficacy.py` draws the other one.

Usage (CPU, no queue):
  python scripts/plot_coverage_frontier.py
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
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap  # noqa: F401,E402

from glp_plm.experiments import style  # noqa: E402
from adhoc_property_axis_hre import load_prop  # noqa: E402
from plot_cell_tradeoff_by_alpha import per_init_at  # noqa: E402

NAIVE, CORRECTED = "naive", "corrected"
#: Preregistered in plot_hre_matched_efficacy.TARGETS, reused verbatim.
TARGETS = [0.25, 0.50, 0.75, 1.00]

#: (label, run root, name tag, extra name tag for the proportional cells).
FAMILIES = [
    ("ESM-2-8M · prior 500M", "runs/uniref50_500m_4096_d24_steering", "", "_dose"),
    ("ESM-2-650M · prior 100M", "runs/esm650m_100m_4096_d24_steer", "_650m", None),
]
#: (rounds, sites) with an absolute site count, and (rounds, fraction) with a proportional
#: one. Both forms land in the same coverage formula.
COUNT_CELLS = [(4, 2), (4, 4), (4, 8), (8, 2), (8, 4), (8, 8), (16, 2), (16, 4), (16, 8)]
FRAC_CELLS = [(10, 0.025), (10, 0.05), (10, 0.10)]

ARM_STYLE = {NAIVE: ("baseline (no correction)", ":", "D"),
             CORRECTED: ("+ GLP correction", "-", "o")}


def _frame(ax):
    ax.set_facecolor(style.SURFACE)
    ax.tick_params(labelsize=8, colors=style.MUTED)
    ax.grid(color=style.GRID, lw=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(style.GRID)


def load_family(root: str, tag: str, frac_tag):
    """[(coverage, {arm: per-init frame of eff})] over every (cell, alpha) that ran."""
    pts = []
    specs = [(f"r{k}_t{t}", k, t, None, tag) for k, t in COUNT_CELLS]
    if frac_tag is not None:
        specs += [(f"r{k}_f{f * 100:g}", k, None, f, frac_tag) for k, f in FRAC_CELLS]
    for leaf, rounds, sites, frac, use_tag in specs:
        run = f"{root}/steering_diffmean_hydro_hre_random_gravy_{leaf}_n20{use_tag}"
        if not os.path.isdir(run):
            continue
        frames, lengths = {}, []
        for arm, corrected in ((NAIVE, False), (CORRECTED, True)):
            d = load_prop(run, "gravy", corrected)
            if d is None or not len(d):
                frames = {}
                break
            frames[arm] = d
            if "length" in d:
                lengths.append(float(pd.to_numeric(d["length"], errors="coerce").mean()))
        if not frames:
            continue
        L = float(np.mean(lengths)) if lengths else 134.0
        # Per-round fraction: given directly by a proportional cell, T/L for a count cell.
        f = frac if frac is not None else sites / L
        coverage = 1.0 - (1.0 - min(f, 1.0)) ** rounds
        alphas = sorted(set(frames[NAIVE]["alpha"].astype(float))
                        & set(frames[CORRECTED]["alpha"].astype(float)))
        for a in alphas:
            if a == 0.0:          # zero by construction for both arms
                continue
            per = {}
            for arm in (NAIVE, CORRECTED):
                pi = per_init_at(frames[arm], a)
                if len(pi):
                    per[arm] = pi["eff"]
            if len(per) == 2:
                pts.append((coverage, leaf, a, per))
    return pts


def frontier(cols, idx, targets):
    """Smallest coverage reaching each target, for one arm, on one resample."""
    reach = [(cov, float(np.nanmean(v[idx]))) for cov, v in cols]
    out = []
    for t in targets:
        ok = [cov for cov, e in reach if e >= t]
        out.append(min(ok) if ok else np.nan)
    return out


def analyse(pts, n_boot: int, seed: int):
    shared = None
    for _c, _l, _a, per in pts:
        for s in per.values():
            shared = s.index if shared is None else shared.intersection(s.index)
    shared = np.array(sorted(shared))
    cols = {arm: [(cov, per[arm].loc[shared].to_numpy(float)) for cov, _l, _a, per in pts]
            for arm in (NAIVE, CORRECTED)}
    point = {arm: frontier(cols[arm], np.arange(len(shared)), TARGETS)
             for arm in cols}
    rng = np.random.default_rng(seed)
    draws = {arm: np.full((n_boot, len(TARGETS)), np.nan) for arm in cols}
    ratio = np.full((n_boot, len(TARGETS)), np.nan)
    for b in range(n_boot):
        idx = rng.integers(0, len(shared), len(shared))
        for arm in cols:
            draws[arm][b] = frontier(cols[arm], idx, TARGETS)
        ratio[b] = draws[NAIVE][b] / draws[CORRECTED][b]
    return point, draws, ratio, len(shared)


def fig(panels, n_boot: int):
    fig_, axes = plt.subplots(1, len(panels), figsize=(5.9 * len(panels), 5.2),
                              sharey=True)
    axes = np.atleast_1d(axes)
    fig_.patch.set_facecolor(style.SURFACE)
    colours = {NAIVE: style.ORANGE_MID, CORRECTED: style.PURPLE_DARK}

    for ax, (label, point, draws, ratio, n) in zip(axes, panels):
        _frame(ax)
        for arm, (alab, ls, mk) in ARM_STYLE.items():
            y = np.array(point[arm], dtype=float)
            lo = np.nanpercentile(draws[arm], 2.5, axis=0)
            hi = np.nanpercentile(draws[arm], 97.5, axis=0)
            ok = np.isfinite(y)
            ax.errorbar(np.array(TARGETS)[ok], 100 * y[ok],
                        yerr=[100 * (y[ok] - lo[ok]), 100 * (hi[ok] - y[ok])],
                        fmt=mk, ls=ls, ms=6.5, lw=1.7, color=colours[arm],
                        mec=colours[arm],
                        mfc=colours[arm] if arm == CORRECTED else style.SURFACE,
                        ecolor=colours[arm], elinewidth=1.1, capsize=2.5,
                        label=alab, zorder=3)
            # A target the arm cannot reach anywhere on its grid. Staggered by arm, and
            # kept out of the legend's corner, so two arms failing the same target do
            # not print on top of each other.
            ylab = 98 if arm == NAIVE else 90
            for t, v in zip(TARGETS, y):
                if not np.isfinite(v):
                    ax.annotate("out of reach", (t, ylab), ha="center", va="top",
                                fontsize=6.8, color=colours[arm])
        for i, t in enumerate(TARGETS):
            a, b = point[CORRECTED][i], point[NAIVE][i]
            if not (np.isfinite(a) and np.isfinite(b)):
                continue
            rl, rh = np.nanpercentile(ratio[:, i], [2.5, 97.5])
            ax.annotate("", xy=(t, 100 * a), xytext=(t, 100 * b),
                        arrowprops=dict(arrowstyle="-", color=style.INK, lw=0.9,
                                        alpha=0.5))
            ax.annotate(f"{b / a:.1f}x\n[{rl:.1f}, {rh:.1f}]",
                        (t, 50 * (a + b)), textcoords="offset points", xytext=(7, -4),
                        fontsize=7, color=style.INK, fontweight="bold")
        ax.set_ylim(0, 102)
        ax.set_xticks(TARGETS)
        ax.set_xlabel("property target (dGRAVY)", fontsize=9, color=style.SECONDARY)
        ax.set_ylabel("% of the protein rewritten to reach it", fontsize=9,
                      color=style.SECONDARY)
        ax.set_title(f"{label}\nn={n} shared init proteins - lower is better",
                     fontsize=8.8, color=style.SECONDARY, loc="left")
        ax.legend(fontsize=7.8, frameon=False, loc="lower right",
                  labelcolor=style.SECONDARY)

    fig_.suptitle("To reach the same property change, the corrected arm rewrites less of"
                  " the protein.", fontsize=10.5, color=style.INK, x=0.012, ha="left",
                  y=0.992)
    fig_.text(0.012, 0.012, "Each arm is its BEST setting: the smallest coverage among all"
              " (budget, steering strength) cells that reach the target. Coverage is the"
              f" expected distinct fraction 1-(1-T/L)^R, not the edit count.\n{n_boot}"
              " bootstrap draws over init proteins, resampled coherently so the ratio is"
              " paired; the frontier is a minimum over a discrete grid, so its interval is"
              " granular rather than smooth.\nDegenerate rows gated; no fold metric enters"
              " this figure. 'Out of reach' means no cell at any steering strength reached"
              " that target, not that the arm failed a test.",
              fontsize=6.8, color=style.MUTED, ha="left", va="bottom")
    fig_.tight_layout(rect=(0, 0.07, 1, 0.95))
    return fig_


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/figures/coverage_frontier.png")
    args = ap.parse_args()

    panels = []
    for label, root, tag, frac_tag in FAMILIES:
        pts = load_family(root, tag, frac_tag)
        if not pts:
            print(f"skip {label}: no cells on disk")
            continue
        point, draws, ratio, n = analyse(pts, args.n_boot, args.seed)
        print(f"{label}: {len(pts)} (cell, alpha) points, n={n} shared inits")
        for i, t in enumerate(TARGETS):
            a, b = point[CORRECTED][i], point[NAIVE][i]
            rl, rh = np.nanpercentile(ratio[:, i], [2.5, 97.5])
            print(f"  target {t:.2f}: corrected {100 * a:5.1f}%  baseline "
                  f"{100 * b:5.1f}%  ratio {b / a:.2f} [{rl:.2f}, {rh:.2f}]"
                  if np.isfinite(a) and np.isfinite(b) else
                  f"  target {t:.2f}: corrected {100 * a:5.1f}%  baseline out of reach")
        panels.append((label, point, draws, ratio, n))
    if not panels:
        raise SystemExit("nothing on disk")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    f = fig(panels, args.n_boot)
    f.savefig(out, dpi=200, facecolor=style.SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
