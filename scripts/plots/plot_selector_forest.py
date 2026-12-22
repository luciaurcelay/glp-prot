#!/usr/bin/env python
"""The selector verdict as one number per rule: how far above the trade-off line it sits.

`plot_selector_landscape.py` draws the plane the two axes span, which is the right figure
for "what does the landscape look like" and the wrong one for "which rule wins": fifteen
rules with overlapping intervals land in one cloud, and the reader is left estimating a
perpendicular distance to a line that is not drawn. This figure draws that distance
directly.

The quantity is the same one `adhoc_repair_contrasts.py` computes, generalized to every
rule: fit foldability against efficacy by OLS over the OTHER fourteen rules, and ask how
far this rule sits above its own prediction. Leave-one-out is not a refinement here, it is
the whole validity of the test -- a line fitted through a rule is partly fitted to the
thing being tested, and with fifteen points one rule can visibly tilt it.

Reading it:

  - ZERO is not "no effect". It means the rule bought foldability at exactly the exchange
    rate every other rule already offers -- i.e. it traded property for it and nothing
    more. That is the discard, and it is where almost every rule on this branch lands.
  - ABOVE zero with an interval clear of it is the only thing that would count as a
    selection rule that genuinely beats the trade-off.
  - The line's own slope is NEGATIVE (more efficacy costs foldability), which is why a
    raw height comparison in the landscape is misleading and this residual is not.

Intervals are a coherent bootstrap over the held-out init proteins -- one resample of the
init ids drives every rule at once, and the line is refitted inside each resample, so the
line's uncertainty is carried rather than assumed away.

Two things this figure deliberately does NOT do. It does not rank rules by efficacy (that
is the landscape's x axis, and `gain` wins it); a rule can sit on the line and still be
the one you want, because the line is a trade, not a failure. And it does not pool pLDDT
and pTM -- they disagree about which output is junk, and which one catches it depends on
the treatment (CLAUDE.md finding 3), so both panels are drawn and neither is summarized.

Usage:
    python scripts/plots/plot_selector_forest.py
    python scripts/plots/plot_selector_forest.py --out docs/figures/selector_forest.png
"""
from __future__ import annotations

import argparse

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import _bootstrap  # noqa: F401

from plot_nu_tradeoff import load, per_init, ci
from plot_selector_landscape import ARMS, FAMILY_STYLE, CELL
from glp_plm.experiments import style

#: Shortened for a y-axis tick; the landscape carries the long names.
SHORT = {
    r"gain ($\nu$=0)": r"gain ($\nu$=0)",
    r"gain $\nu$=0.25": r"gain $\nu$=0.25",
    r"gain $\nu$=0.5": r"gain $\nu$=0.5",
    r"gain $\nu$=1": r"gain $\nu$=1",
    r"gain $\nu$=2": r"gain $\nu$=2",
    "GPS-R repair": "GPS-R (repair)",
    "GPS-I interaction": "GPS-I (interaction)",
}


def residuals(arms: dict, names: list, metric: str, n_boot: int, seed: int):
    """Leave-one-out residual above the OLS trade-off line, per rule, bootstrapped."""
    shared = None
    for d in arms.values():
        shared = d.index if shared is None else shared.intersection(d.index)
    shared = np.array(sorted(shared))

    cols = {n: arms[n].loc[shared, ["eff", metric]].to_numpy(float) for n in names}
    means = {n: np.nanmean(cols[n], axis=0) for n in names}

    rng = np.random.default_rng(seed)
    draws = {n: np.empty((n_boot, 2)) for n in names}
    for b in range(n_boot):
        idx = rng.integers(0, len(shared), len(shared))
        for n in names:
            draws[n][b] = np.nanmean(cols[n][idx], axis=0)

    def loo(x: dict, target: str) -> float:
        others = [n for n in names if n != target]
        s, i0 = np.polyfit(np.array([x[n][0] for n in others]),
                           np.array([x[n][1] for n in others]), 1)
        return x[target][1] - (i0 + s * x[target][0])

    point = {n: loo(means, n) for n in names}
    boot = {n: np.empty(n_boot) for n in names}
    for b in range(n_boot):
        xb = {n: draws[n][b] for n in names}
        for n in names:
            boot[n][b] = loo(xb, n)
    return shared, point, boot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/figures/selector_forest.png")
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    arms, fams = {}, {}
    for label, run_dir, fam in ARMS:
        d = load(run_dir)
        if d is None:
            print(f"[forest] MISSING {label}: {run_dir}")
            continue
        arms[label], fams[label] = per_init(d), fam
    names = list(arms)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 6.4), sharey=True)
    order = None
    for ax, metric, unit in zip(axes, ("plddt", "ptm"), ("pLDDT", "pTM")):
        shared, point, boot = residuals(arms, names, metric, args.boot, args.seed)
        if order is None:  # rank once, by pLDDT, so both panels share a row order
            order = sorted(names, key=lambda n: point[n])

        print(f"\n=== residual above the leave-one-out trade-off line, {unit}")
        print(f"=== gravy {CELL}, corrected arm, n={len(shared)} inits, "
              f"{args.boot} coherent resamples")
        for n in reversed(order):
            lo, hi = ci(boot[n])
            flag = "  ABOVE" if lo > 0 else ("  BELOW" if hi < 0 else "")
            print(f"{n:24s} {point[n]:+7.3f} [{lo:+.3f},{hi:+.3f}]{flag}")

        for i, n in enumerate(order):
            lo, hi = ci(boot[n])
            color, marker = FAMILY_STYLE[fams[n]]
            clear = lo > 0 or hi < 0
            ax.plot([lo, hi], [i, i], "-", color=color, lw=1.6,
                    alpha=0.95 if clear else 0.5, zorder=2)
            ax.plot([point[n]], [i], marker, color=color, ms=7,
                    alpha=0.95 if clear else 0.6, zorder=3)

        ax.axvline(0, color=style.BASELINE, lw=1.2, zorder=1)
        ax.set_xlabel(f"{unit} above the trade-off line")
        ax.set_title(f"{unit}", fontsize=10, color=style.SECONDARY)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)

    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([SHORT.get(n, n) for n in order], fontsize=9)
    axes[0].set_ylim(-0.8, len(order) - 0.2)

    fig.suptitle("Does any selection rule beat the trade-off line it sits on?\n"
                 f"leave-one-out residual, gravy {CELL.replace('_', ' ')}, corrected arm, "
                 f"n={len(shared)} paired inits",
                 fontsize=11)
    fig.text(0.5, 0.015,
             "zero = bought foldability at exactly the exchange rate the other rules "
             "already offer; the line's slope is negative",
             ha="center", fontsize=8, color=style.MUTED)
    fig.tight_layout(rect=(0, 0.035, 1, 0.94))
    fig.savefig(args.out, dpi=200)
    print(f"\n[forest] wrote {args.out}")


if __name__ == "__main__":
    main()
