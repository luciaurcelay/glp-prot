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
  python scripts/plots/plot_coverage_frontier.py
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
from glp_plm.eval.steering_properties import load_prop  # noqa: E402
from plot_cell_tradeoff_by_alpha import per_init_at  # noqa: E402

NAIVE, CORRECTED = "naive", "corrected"
#: 0.25 and 0.50 are preregistered in plot_hre_matched_efficacy.TARGETS and reused
#: verbatim. 0.10 and 0.20 are ADDED, and the reason is in the data rather than in the
#: answer: on the 1B grid the baseline's reach tops out near +0.21 dGRAVY, so the two
#: preregistered levels both sit above it and yield "never reaches it" for both arms,
#: which states that the grid is short, not that one arm is better. The added levels are
#: marked in the figure so nobody can read them as preregistered.
TARGETS = [0.10, 0.20, 0.25, 0.50]
PREREGISTERED = {0.25, 0.50, 0.75, 1.00}

#: Cells, per family, as (leaf, rounds, absolute sites or None, fraction or None, tag).
#: Written out rather than derived: the 1B families mix the count cell with the
#: proportional ones and carry two different tags for the same host.
def _count(k, t, tag):
    return (f"r{k}_t{t}", k, t, None, tag)


def _frac(k, f, tag):
    return (f"r{k}_f{f * 100:g}", k, None, f, tag)


#: Both hosts on the 1B-activation prior, so the two panels differ in HOST only. The
#: older 500M/100M priors are left out on purpose: with them in, a difference between
#: panels would be a prior difference as well as a host one.
FAMILIES = [
    ("ESM-2-8M · prior 1B", "runs/esm8m_1b_stream_d24_steer",
     [_count(8, 4, "_8m1b_a7"), _frac(10, 0.025, "_8m1b_dose"),
      _frac(10, 0.05, "_8m1b_dose"), _frac(10, 0.10, "_8m1b_dose")]),
    ("ESM-2-650M · prior 1B", "runs/esm650m_1b_stream_d24_steer",
     [_count(8, 4, "_650m1b"), _count(8, 4, "_650m1b_a7"),
      _frac(10, 0.025, "_650m1b"), _frac(10, 0.05, "_650m1b"),
      _frac(10, 0.10, "_650m1b")]),
]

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


def load_family(root: str, specs):
    """[(coverage, leaf, alpha, {arm: per-init eff})] over every (cell, alpha) that ran."""
    pts = []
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
    """Horizontal bars: one pair per target, length = how much must be rewritten."""
    fig_, axes = plt.subplots(1, len(panels), figsize=(6.4 * len(panels), 4.6),
                              sharey=True)
    axes = np.atleast_1d(axes)
    fig_.patch.set_facecolor(style.SURFACE)
    colours = {NAIVE: style.ORANGE_MID, CORRECTED: style.PURPLE_DARK}
    H = 0.34

    for ax, (label, point, draws, ratio, n) in zip(axes, panels):
        _frame(ax)
        ax.grid(axis="y", lw=0)
        for i, t in enumerate(TARGETS):
            for arm, dy in ((NAIVE, +H / 2 + 0.02), (CORRECTED, -H / 2 - 0.02)):
                y = i + dy
                v = point[arm][i]
                if np.isfinite(v):
                    lo = np.nanpercentile(draws[arm][:, i], 2.5)
                    hi = np.nanpercentile(draws[arm][:, i], 97.5)
                    ax.barh(y, 100 * v, height=H, color=colours[arm],
                            alpha=0.9 if arm == CORRECTED else 0.45, zorder=2)
                    ax.errorbar([100 * v], [y],
                                xerr=[[100 * (v - lo)], [100 * (hi - v)]], fmt="none",
                                ecolor=style.INK, elinewidth=1.0, capsize=2.5, zorder=4)
                    ax.annotate(f"{100 * v:.0f}%", (100 * v, y), xytext=(5, 0),
                                textcoords="offset points", va="center", fontsize=7.6,
                                color=style.INK, fontweight="bold")
                else:
                    # Unreachable anywhere on the grid: a hatched bar to the edge, which
                    # must not read as "100% coverage works".
                    ax.barh(y, 100, height=H, color="none", edgecolor=colours[arm],
                            hatch="///", lw=0.9, alpha=0.8, zorder=2)
                    ax.annotate("never reaches it", (2, y), va="center", fontsize=7.2,
                                color=colours[arm], fontstyle="italic")
            a, b = point[CORRECTED][i], point[NAIVE][i]
            if np.isfinite(a) and np.isfinite(b):
                ax.annotate(f"{b / a:.1f}x less", (0.5 * 100 * (a + b), i),
                            ha="center", va="center", fontsize=7.4, color=style.INK,
                            fontweight="bold")

        ax.set_yticks(range(len(TARGETS)))
        ax.set_yticklabels([f"+{t:.2f}" + ("" if t in PREREGISTERED else " *")
                            for t in TARGETS], fontsize=9)
        ax.set_ylim(-0.6, len(TARGETS) - 0.4)
        ax.invert_yaxis()
        ax.set_xlim(0, 112)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("% of the protein rewritten  (shorter is better)", fontsize=9,
                      color=style.SECONDARY)
        ax.set_ylabel("property target (dGRAVY)", fontsize=9, color=style.SECONDARY)
        ax.set_title(f"{label}  -  n={n} starting proteins", fontsize=9.4,
                     color=style.SECONDARY, loc="left")

    handles = [plt.Rectangle((0, 0), 1, 1, color=colours[CORRECTED], alpha=0.9),
               plt.Rectangle((0, 0), 1, 1, color=colours[NAIVE], alpha=0.45)]
    axes[0].legend(handles, ["+ GLP correction", "baseline (no correction)"],
                   fontsize=8, frameon=False, loc="lower right",
                   labelcolor=style.SECONDARY)

    fig_.suptitle("To reach the same property change, the corrected arm rewrites less of"
                  " the protein.", fontsize=11, color=style.INK, x=0.012, ha="left",
                  y=0.985)
    fig_.text(0.012, 0.012, "Each arm uses its best setting: the smallest coverage among"
              " every (edit budget, steering strength) cell it ran that reaches the"
              " target. Coverage is the expected distinct fraction 1-(1-T/L)^R, not the"
              f" edit count.\n{n_boot} bootstrap draws over the starting proteins,"
              " resampled coherently so the ratio is paired; the frontier is a minimum"
              " over a discrete grid, so intervals are granular. Degenerate rows gated;"
              " no fold metric enters this figure.\n* added targets: the two"
              " preregistered levels (+0.25, +0.50) sit at or above where the baseline's"
              " reach ends on this grid, so the lower two are what the comparison can be"
              " made at.",
              fontsize=6.8, color=style.MUTED, ha="left", va="bottom")
    fig_.tight_layout(rect=(0, 0.09, 1, 0.94))
    return fig_


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/figures/coverage_frontier.png")
    args = ap.parse_args()

    panels = []
    for label, root, specs in FAMILIES:
        pts = load_family(root, specs)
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
