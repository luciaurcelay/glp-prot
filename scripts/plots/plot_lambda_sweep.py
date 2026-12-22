#!/usr/bin/env python
"""§39's question in one picture: does any interior lambda beat the boundary?

`--mask-selection composite` scores sites by `rank_property + lambda*rank_density`
(`run_steering.py`), so lambda=0 IS relatedness and lambda->inf IS off_manifold. Three
points of that axis were measured in §38 and were monotone increasing, which left an
interior maximum between lambda=1 and lambda=inf possible but unmeasured. §39 added
lambda in {3, 10} to bracket that gap, with the verdict fixed in advance.

This plots the axis itself: x is lambda (inf drawn at the right edge as a BOUNDARY, never
interpolated to), y is the matched-efficacy pLDDT offset against uniform random, one
panel per arm. The estimator is `plot_hre_matched_efficacy.bootstrap` -- imported, not
re-derived -- so this figure and that script's forest plot cannot drift apart.

Read the two dashed references together: zero is uniform random, and the purple band is
pure off-manifold's own interval. A composite point is only a win if it clears the BAND,
not the zero line -- beating random while losing to off-manifold is what §38's lambda=1
already did.

Usage:
    python scripts/plots/plot_lambda_sweep.py
    python scripts/plots/plot_lambda_sweep.py --metric ptm
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import _bootstrap  # noqa: F401

from glp_plm.experiments import style

from plot_hre_matched_efficacy import (ARMS, RULES, RULE_LAMBDA, bootstrap, ci, load)

#: Where lambda=inf is drawn. The axis is log-spaced in (1+lambda), and the boundary gets
#: its own tick past the last finite point rather than a coordinate on that scale.
INF_X = 30.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="plddt", choices=["plddt", "ptm"])
    ap.add_argument("--alphas", default="1,5")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    alphas = tuple(float(a) for a in args.alphas.split(","))
    data, comp, inits = load(args.metric, alphas)
    inits = sorted(inits)
    if not inits:
        raise SystemExit("no rows loaded")
    ylab = {"plddt": "pLDDT", "ptm": "pTM"}[args.metric]
    print(f"{len(inits)} starting proteins; alphas {alphas}; metric {ylab}; "
          f"{args.n_boot} bootstrap resamples")

    b = bootstrap(data, comp, inits, args.n_boot, args.seed)

    style.apply_style()
    plt.rcParams.update({"font.size": 7.5})
    arms_order = ["naive", "corrected"]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5), facecolor=style.SURFACE,
                             sharey=True)

    for ax, arm_name in zip(axes, arms_order):
        ax.set_facecolor(style.SURFACE)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(style.GRID)

        # Zero = uniform random, the reference level of the regression.
        ax.axhline(0.0, color=style.BASELINE, lw=1.0, ls="--", zorder=1)

        # Pure off-manifold's interval, as a band: the bar a composite point must clear
        # under §39's decision rule. The covariate-adjusted fit is the preregistered one.
        om = b["reg_c"][arm_name].get("off_manifold")
        if om:
            omm, omlo, omhi = ci(om)
            ax.axhspan(omlo, omhi, color=style.PURPLE_DARK, alpha=0.10, zorder=1)
            ax.axhline(omm, color=style.PURPLE_DARK, lw=1.0, ls=":", zorder=2)

        xs, labels = [], []
        for rule, label, col, marker in RULES:
            lam = RULE_LAMBDA.get(rule)
            if lam is None:            # uniform random is the reference, not a point
                continue
            vals = b["reg_c"][arm_name].get(rule)
            if not vals:
                continue
            dm, lo, hi = ci(vals)
            x = INF_X if lam == float("inf") else 1.0 + lam
            ax.plot([x, x], [lo, hi], color=col, lw=2.0, solid_capstyle="round",
                    zorder=3, alpha=0.9)
            ax.scatter([x], [dm], s=42, color=col, marker=marker, zorder=4,
                       edgecolors=style.SURFACE, linewidths=0.9)
            ax.annotate(f"{dm:+.2f}", (x, hi), textcoords="offset points",
                        xytext=(0, 5), ha="center", color=col, fontsize=6.5,
                        fontweight="bold")
            xs.append(x)
            labels.append("$\\infty$" if lam == float("inf") else f"{lam:g}")

        ax.set_xscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)
        ax.minorticks_off()
        ax.tick_params(colors=style.MUTED, labelsize=7)
        ax.set_title(arm_name, color=style.SECONDARY, fontsize=8)
        ax.margins(x=0.12)

    axes[0].set_ylabel(f"{ylab} vs uniform random\nat matched efficacy",
                       color=style.SECONDARY, fontsize=7.5)
    # States what is plotted, not what it means -- the verdict goes in the caption.
    fig.supxlabel("$\\lambda$ in composite selection  "
                  "(0 = relatedness $\\cdot$ $\\infty$ = off-manifold; "
                  "dotted band = off-manifold's own 95% CI)",
                  color=style.SECONDARY, fontsize=7.5)
    out = Path(args.out or f"docs/figures/lambda_sweep_{args.metric}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor=style.SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
