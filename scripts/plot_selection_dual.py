#!/usr/bin/env python
"""What site selection buys, on both axes at once: foldability AND edits spent.

At matched property change a selection rule can differ from uniform random in two ways
that are measured separately everywhere else in this project: how well the output folds
(pLDDT) and how many DISTINCT residues the loop had to touch to get there
(`sites_coverage`). This draws the same matched-efficacy margin on both, side by side,
so the trade -- or the absence of one -- is one glance instead of two scripts.

Both panels come from `plot_hre_matched_efficacy.bootstrap`, imported rather than
re-derived, with the same seed: the init resamples are therefore identical across the
two metrics and a rule's two bars are the same resampling of the same proteins.

Coverage is a legitimate OUTCOME here because the budget (R, T) is held fixed and the
rule decides what to spend it on. It would become a post-treatment matching variable
only if cells were matched ON it, which `plot_huang_regime`'s docstring refuses.

Reading it, and the two things the caption must carry:
  - Right is "fewer residues edited" in the coverage panel, so both panels point the
    same way. The quantity plotted is still the signed offset; the axis is flipped and
    labelled, nothing is negated in the statistics.
  - Every ranking rule saves coverage, INCLUDING the one that folds worst. Economy of
    edits and foldability do not travel together, so the coverage panel is not an
    explanation of the pLDDT panel and must not be captioned as one.

Usage:
    python scripts/plot_selection_dual.py
    python scripts/plot_selection_dual.py --arm naive
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import _bootstrap  # noqa: F401

from glp_plm.experiments import style

from plot_hre_matched_efficacy import RULES, bootstrap, ci, load

#: (metric, axis label, flip) -- `flip` inverts the axis so better reads rightward.
PANELS = [
    ("plddt", "pLDDT vs uniform random\n($\\rightarrow$ folds better)", False),
    ("coverage", "distinct residues edited, pp vs uniform random\n"
                 "($\\rightarrow$ edits fewer)", True),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="corrected", choices=["corrected", "naive"])
    ap.add_argument("--alphas", default="1,5")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/figures/selection_dual.png")
    args = ap.parse_args()

    alphas = tuple(float(a) for a in args.alphas.split(","))
    style.apply_style()
    plt.rcParams.update({"font.size": 7.5})
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.3), facecolor=style.SURFACE,
                             sharey=True)

    rules_plot = [r for r in RULES if r[0] != "random"]
    for ax, (metric, xlabel, flip) in zip(axes, PANELS):
        data, comp, inits = load(metric, alphas)
        inits = sorted(inits)
        if not inits:
            raise SystemExit(f"no rows loaded for {metric}")
        # Same seed for both metrics: the two panels resample the same proteins.
        b = bootstrap(data, comp, inits, args.n_boot, args.seed)
        print(f"\n{metric}: {len(inits)} starting proteins, {args.arm} arm "
              f"(composition-adjusted offsets vs uniform random)")

        ax.set_facecolor(style.SURFACE)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(style.GRID)
        ax.axvline(0.0, color=style.BASELINE, lw=1.0, ls="--", zorder=1)

        yticks, ylabels = [], []
        for ri, (rule, label, col, marker) in enumerate(rules_plot):
            vals = b["reg_c"][args.arm].get(rule)
            if not vals:
                continue
            # Coverage is a fraction in the CSV; percentage points read better and are
            # the units the surrounding text quotes.
            scale = 100.0 if metric == "coverage" else 1.0
            dm, lo, hi = (v * scale for v in ci(vals))
            sig = "*" if (lo > 0 or hi < 0) else ""
            print(f"  {label:>28} {dm:+7.2f} [{lo:+.2f}, {hi:+.2f}] {sig}")
            ax.plot([lo, hi], [ri, ri], color=col, lw=2.0, solid_capstyle="round",
                    zorder=3, alpha=0.9)
            ax.scatter([dm], [ri], s=40, color=col, marker=marker, zorder=4,
                       edgecolors=style.SURFACE, linewidths=0.9)
            ax.annotate(f"{dm:+.2f}", (dm, ri), textcoords="offset points",
                        xytext=(0, 7), ha="center", color=col, fontsize=6.5,
                        fontweight="bold")
            yticks.append(ri); ylabels.append(label)
        ax.set_yticks(yticks); ax.set_yticklabels(ylabels)
        ax.tick_params(colors=style.MUTED, labelsize=7)
        ax.set_xlabel(xlabel, color=style.SECONDARY, fontsize=7)
        if flip:
            ax.invert_xaxis()

    axes[0].invert_yaxis()
    axes[0].margins(y=0.35)
    fig.suptitle(f"site selection at matched property change ({args.arm} arm)",
                 color=style.SECONDARY, fontsize=8)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor=style.SURFACE)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
