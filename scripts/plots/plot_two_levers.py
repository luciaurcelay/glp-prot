#!/usr/bin/env python
"""Two levers, two axes: the correction buys property change, the selection buys folding.

The 2x2 that every Huang-regime cell already contains but no figure draws: correction on
or off, crossed with uniform-random or off-manifold site selection, plotted in the plane
of the two outcomes the experiment cares about. If the two uses of the prior did the same job the
arrows would be parallel. They do not: the correction's is horizontal (property change at
no cost in folding) while the selection's points up and to the LEFT.

That leftward tilt is the figure's real content and it is not in the matched-efficacy
tables. Choosing sites by the prior trades property change for structure -- on charge it
gives up about a third of the effect to gain four points of pLDDT -- so this picture does
NOT show two free gains, and must not be captioned as if it did. It is why the selection
claim is stated at MATCHED efficacy (a regression with efficacy and composition as
covariates, +2.8 pLDDT), which is the estimator that removes the trade; the raw arrow
alone cannot separate "folds better" from "steered less".

Both arrows start from the same corner (naive + random, the condition with neither use of
the prior). The corrected+off-manifold point is drawn too, so a reader can see that the
two gains survive together without being told.

Efficacy is steering-attributable (each row differenced against its own arm's alpha=0 on
the same starting protein) and foldability is over clean rows only, the shared gate.
Pooled over the nine (R, T) budget cells of the Huang regime, so a point is a condition,
not a setting.

Usage:
    python scripts/plots/plot_two_levers.py --property charge
    python scripts/plots/plot_two_levers.py --property gravy --metric ptm
"""
from __future__ import annotations

import argparse
import statistics
from pathlib import Path
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import _bootstrap  # noqa: F401

from analyze_rounds_mask_grid import STEER_ROOT, attributable, load_cell, truthy
from glp_plm.eval.steering_properties import is_degenerate_row
from glp_plm.experiments import style

CELLS = [(4, 2), (4, 4), (4, 8), (8, 2), (8, 4), (8, 8), (16, 2), (16, 4), (16, 8)]
#: leaf prefix per property -- run_steering.py names the dir after the property, and
#: `gravy` is the one whose leaf is spelled differently from its column.
LEAF = {"gravy": "hydro", "charge": "charge", "instability": "instability"}


def condition(prop: str, rule: str, arm: bool, alpha: float,
              metric: str) -> Optional[Dict[str, float]]:
    """Mean (efficacy, foldability) over the budget grid for one condition."""
    col = f"delta_{prop}"
    effs, folds = [], []
    for (k, t) in CELLS:
        d = (STEER_ROOT /
             f"steering_diffmean_{LEAF[prop]}_hre_{rule}_{prop}_r{k}_t{t}_n20")
        if not (d / "fold_confidence.csv").exists():
            continue
        try:
            rows = load_cell(d)
        except SystemExit:
            continue
        if not rows or col not in rows[0]:
            continue
        eff = attributable(rows, col)
        if (alpha, arm) not in eff:
            continue
        sel = [r for r in rows
               if float(r["alpha"]) == alpha and truthy(r["corrected"]) == arm
               and not is_degenerate_row(r) and r[f"_{metric}"]]
        if not sel:
            continue
        effs.append(eff[(alpha, arm)])
        folds.append(statistics.fmean(float(r[f"_{metric}"]) for r in sel))
    if not effs:
        return None
    return {"eff": statistics.fmean(effs), "fold": statistics.fmean(folds),
            "n": len(effs)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--property", default="charge", choices=sorted(LEAF))
    ap.add_argument("--metric", default="plddt", choices=("plddt", "ptm"))
    ap.add_argument("--alpha", type=float, default=5.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    pts = {}
    for rule in ("random", "off_manifold"):
        for arm in (False, True):
            c = condition(args.property, rule, arm, args.alpha, args.metric)
            if c:
                pts[(rule, arm)] = c
    need = [("random", False), ("random", True), ("off_manifold", False)]
    missing = [k for k in need if k not in pts]
    if missing:
        raise SystemExit(f"missing conditions: {missing}")

    base = pts[("random", False)]
    fig, ax = plt.subplots(figsize=(6.4, 4.8))

    def arrow(to, color, label):
        ax.annotate("", xy=(to["eff"], to["fold"]), xytext=(base["eff"], base["fold"]),
                    arrowprops=dict(arrowstyle="-|>", lw=2.0, color=color,
                                    shrinkA=6, shrinkB=6))
        ax.plot([], [], color=color, lw=2.0, marker=">", label=label)

    arrow(pts[("random", True)], style.ORANGE_DARK,
          "correction on  (same sites)")
    arrow(pts[("off_manifold", False)], style.PURPLE_DARK,
          "prior picks the sites  (no correction)")

    for (rule, arm), p in pts.items():
        both = rule == "off_manifold" and arm
        ax.scatter(p["eff"], p["fold"], s=70 if both else 55, zorder=4,
                   color=style.INK if both else style.MUTED,
                   marker="D" if both else "o", edgecolor="white", lw=0.8)
    b = pts.get(("off_manifold", True))
    if b:
        ax.annotate("both", xy=(b["eff"], b["fold"]), fontsize=9,
                    xytext=(6, 6), textcoords="offset points", color=style.INK)
    ax.annotate("neither", xy=(base["eff"], base["fold"]), fontsize=9,
                xytext=(6, -14), textcoords="offset points", color=style.MUTED)

    ax.set_xlabel(f"property change  (steering-attributable $\\Delta${args.property})")
    ax.set_ylabel("fold confidence  " + ("(pLDDT)" if args.metric == "plddt" else "(pTM)"))
    ax.set_title(f"Raw condition means, {args.property}, $\\alpha$={args.alpha:g}, "
                 f"{base['n']} budget cells pooled", fontsize=10)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(frameon=False, fontsize=9, loc="best")
    fig.tight_layout()
    out = Path(args.out or f"docs/figures/two_levers_{args.property}_{args.metric}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    print(f"wrote {out}")
    for (rule, arm), p in sorted(pts.items()):
        print(f"  {rule:<13} {'corrected' if arm else 'naive':<10} "
              f"eff={p['eff']:+.4f}  fold={p['fold']:.3f}  cells={p['n']}")


if __name__ == "__main__":
    main()
