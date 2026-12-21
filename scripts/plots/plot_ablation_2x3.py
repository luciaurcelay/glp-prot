#!/usr/bin/env python
"""The ablation: which use of the prior fixes which failure mode.

Activation steering in a PLM fails two separate ways -- the edit lands off the manifold
and the output head mostly ignores it, and the decoding loop destroys the fold while
rewriting. The claim is that one density model fixes one each, and this is the figure that
shows it, because the two effects fall on different axes of the same 2x4 design.

Read it as a dissociation, which is why the panels are side by side and share their rules:

  LEFT  (property change): the bars jump between arms and barely move across rules.
                           The correction is what creates the effect.
  RIGHT (fold confidence): the bars jump across rules and barely move between arms.
                           The site-selection rule is what preserves structure.

Each row is a property, so the dissociation is shown replicated rather than asserted.

Three of the four rules are one rule. `composite` scores sites by
`rank_property + lambda*rank_density`, so relatedness IS lambda=0 and off-manifold IS
lambda->inf (`run_steering.py:783`, pinned by `tests/test_composite_selection.py`). They
are ordered by lambda here because that is the axis, not because the panels are monotone
along it: on gravy the fold panel is (63.50 / 64.25 / 66.90, corrected), on charge it is
NOT -- the interior point sits below both ends (65.21 / 64.41 / 67.27). Read the two rows
against each other before describing the lambda axis; §39's monotone version was fitted
on gravy alone. `random` is the control and sits outside that axis, first.

Only lambda=1 is drawn. lambda=3 and 10 were run on gravy only (27 cells vs charge's 9),
and a rule present in one row but not the other would break the replication the two rows
exist to show; `plot_lambda_sweep.py` is where the full axis lives.

Two things the bars do NOT show and the caption must say. The selection gain is quoted
here raw, and raw it is partly a trade -- off-manifold steers somewhat less than random,
which is why the paper's number is the matched-efficacy regression (+1.8 GRAVY, +2.8
charge pLDDT, composition as covariate) and not the height difference drawn here. And
pLDDT is the gamed metric on hydrophobicity; pTM moves in only one of eight comparisons.

Raw, the composite bar can look like the mixture that wins. It is not: at matched
efficacy every lambda's estimate against off-manifold is NEGATIVE and composite was
discarded under a preregistered rule (steering_history.md §39.1). What these raw bars
show is that the lambda axis traces the trade-off curve, not that it beats it.

Usage:
    python scripts/plots/plot_ablation_2x3.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import _bootstrap  # noqa: F401

from plot_two_levers import LEAF, condition
from glp_plm.experiments import style

#: Control first, then the one composite axis in increasing lambda: relatedness (0),
#: composite (1), off-manifold (inf). See the module docstring on why only lambda=1.
RULES = [("random", "random"), ("relatedness", "relatedness\n($\\lambda$=0, published)"),
         ("composite", "composite\n($\\lambda$=1)"),
         ("off_manifold", "off-manifold\n($\\lambda\\to\\infty$, the prior)")]
#: Clean-row pLDDT of the 40 held-out natural starts this grid generates from (§38.1),
#: quoted so the zoomed fold axis cannot be read as a large effect.
NATURAL_PLDDT = 75.5

ARMS = [(False, "naive", "without the correction"),
        (True, "corrected", "with the correction")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--properties", default="gravy,charge")
    ap.add_argument("--alpha", type=float, default=5.0)
    ap.add_argument("--out", default="docs/figures/ablation_2x3.png")
    args = ap.parse_args()
    props = [p for p in args.properties.split(",") if p.strip()]

    fig, axes = plt.subplots(len(props), 2, figsize=(8.6, 3.0 * len(props) + 0.9),
                             squeeze=False)
    width = 0.36
    for row, prop in enumerate(props):
        data = {(r, arm): condition(prop, r, arm, args.alpha, "plddt")
                for r, _ in RULES for arm, _, _ in ARMS}
        if any(v is None for v in data.values()):
            missing = [k for k, v in data.items() if v is None]
            raise SystemExit(f"{prop}: missing conditions {missing}")
        for col, (key, ylab) in enumerate([("eff", f"$\\Delta${prop} (attributable)"),
                                           ("fold", "fold confidence (pLDDT)")]):
            ax = axes[row][col]
            for j, (arm, name, label) in enumerate(ARMS):
                xs = [i + (j - 0.5) * width for i in range(len(RULES))]
                ys = [data[(r, arm)][key] for r, _ in RULES]
                ax.bar(xs, ys, width=width, color=style.STEERING_ARM_COLORS[name],
                       zorder=3, label=label if (row == 0 and col == 0) else None)
            ax.set_xticks(range(len(RULES)))
            ax.set_xticklabels([lab for _, lab in RULES], fontsize=8)
            ax.set_ylabel(ylab, fontsize=9)
            ax.grid(axis="y", alpha=0.25, lw=0.6)
            if key == "fold":
                lo = min(data[k]["fold"] for k in data)
                hi = max(data[k]["fold"] for k in data)
                pad = max(1.0, 0.35 * (hi - lo))
                ax.set_ylim(lo - pad, hi + pad)   # folding differences are a few points
                # The fold axis cannot start at zero or the few-point differences that
                # are the whole result vanish -- but zoomed, a few points on a 0-100
                # scale look dramatic. The reference says how far off-scale the starting
                # proteins are, so a reader sees both the effect and its size: every
                # condition here sits well below natural, and the rules differ by a few
                # points inside that deficit.
                ax.annotate(f"natural starting proteins: {NATURAL_PLDDT:.1f}  (off scale)",
                            xy=(0.5, 0.955), xycoords="axes fraction", ha="center",
                            fontsize=7.5, color=style.MUTED)
            ax.set_title(("the correction creates the effect" if key == "eff"
                          else "the selection rule preserves the fold")
                         + f"   [{prop}]", fontsize=9, loc="left")
    axes[0][0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("One prior, two failure modes: which use fixes which", fontsize=11)
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
