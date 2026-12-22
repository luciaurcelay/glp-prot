#!/usr/bin/env python
"""The three contrasts, side by side, across hosts / priors / cells.

GPS-0 against the Huang-style default is the SUM of two one-thing-at-a-time changes:
apply the correction, and move where the mask goes. Reporting only the sum hides that at
650M/100M the two halves have opposite signs and partly cancel (§60.3's amendment, which
exists because that conflation was actually made). This figure puts all three on one axis
in every configuration measured, so a claim cannot be quoted without its contrast.

  - correction (random masking): naive -> corrected at matched sites
  - selection (corrected arm):   random -> off_manifold sites, correction on in both
  - GPS-0 vs default (the net):  the sum of the two

Rows are configurations: host x GLP checkpoint x cell. All at alpha=5 raw, gravy, gated,
paired on the init proteins each configuration shares, 4000 resamples. Raw alpha differs
by ~27% in ||h|| units between 8M and 650M (§56), so rows are not a clean host ladder --
they are the configurations that exist.

Usage:
    python scripts/plots/plot_contrast_forest.py
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _bootstrap  # noqa: F401,E402

from glp_plm.eval.steering_properties import load_prop  # noqa: E402
from plot_gps0_tradeoff import per_init_at  # noqa: E402

from glp_plm.experiments import style  # noqa: E402

#: (row label, runs root, cell tag, name tag, colour). Orange = 8M host, purple = 650M.
#: Rows 1-2 are the older priors each host was first measured with; rows 3-4 are the
#: MATCHED 1B pair -- same cell, same seven-alpha grid, same prior scale, two hosts, which
#: is the only clean host contrast on this branch. Row 5 is the one high-budget cell.
#: The 650M/1B r8xT4 run on the 0/1/5 grid is left out as a near-duplicate of row 4; it
#: agrees (net +0.24 pLDDT, +0.103 efficacy\*).
CONFIGS = [
    ("ESM-2-8M · GLP-500M · r8×T4  (32 edits)",
     "runs/uniref50_500m_4096_d24_steering", "r8_t4_n20", "", style.ORANGE_LIGHT),
    ("650M · GLP-100M · r8×T4  (32 edits)",
     "runs/esm650m_100m_4096_d24_steer", "r8_t4_n20", "_650m", style.PURPLE_LIGHT),
    ("ESM-2-8M · GLP-1B · r8×T4  (32 edits)",
     "runs/esm8m_1b_stream_d24_steer", "r8_t4_n20_8m1b_a7", "", style.ORANGE_DARK),
    ("650M · GLP-1B · r8×T4  (32 edits)",
     "runs/esm650m_1b_stream_d24_steer", "r8_t4_n20_650m1b_a7", "", style.PURPLE_DARK),
    ("650M · GLP-1B · r10×10%  (~134 edits)",
     "runs/esm650m_1b_stream_d24_steer", "r10_f10_n20", "_650m1b", style.PURPLE_MID),
]
#: (contrast label, treatment (rule, corrected), reference (rule, corrected)).
CONTRASTS = [
    ("correction\n(random masking)", ("random", True), ("random", False)),
    ("selection\n(corrected arm)", ("off_manifold", True), ("random", True)),
    ("GPS-0 vs default\n(the net = sum of the two)",
     ("off_manifold", True), ("random", False)),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--property", default="gravy")
    ap.add_argument("--alpha", type=float, default=5.0)
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/figures/contrast_forest.png")
    args = ap.parse_args()

    results = {}
    for label, root, cell, tag, color in CONFIGS:
        arms = {}
        for rule in ("random", "off_manifold"):
            for corrected in (True, False):
                run = (f"{root}/steering_diffmean_hydro_hre_{rule}_{args.property}"
                       f"_{cell}{tag}")
                d = load_prop(run, args.property, corrected)
                if d is None:
                    continue
                p = per_init_at(d, args.alpha)
                if len(p):
                    arms[(rule, corrected)] = p
        if len(arms) < 4:
            print(f"  SKIP {label}: only {len(arms)}/4 arms present")
            continue
        shared = sorted(set.intersection(*[set(p.index) for p in arms.values()]))
        rng = np.random.default_rng(args.seed)
        for cl, treat, ref in CONTRASTS:
            for metric in ("plddt", "eff"):
                a = arms[treat].loc[shared, metric].to_numpy(float)
                b = arms[ref].loc[shared, metric].to_numpy(float)
                x = (a - b)[np.isfinite(a - b)]
                dr = np.array([x[rng.integers(0, len(x), len(x))].mean()
                               for _ in range(args.boot)])
                lo, hi = np.percentile(dr, (2.5, 97.5))
                results[(label, cl, metric)] = (x.mean(), lo, hi, len(x))

    style.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.2), sharey=True)
    present = [c for c in CONFIGS if (c[0], CONTRASTS[0][0], "plddt") in results]
    n_cfg = len(present)

    for ax, metric, xlabel in (
            (axes[0], "plddt", "Δ pLDDT  (paired, 95% bootstrap CI)"),
            (axes[1], "eff", f"Δ steering-attributable Δ{args.property}")):
        ax.axvline(0, color=style.BASELINE, lw=1.2, zorder=1)
        yticks, ylabels = [], []
        for ci_, (cl, _t, _r) in enumerate(CONTRASTS):
            block = ci_ * (n_cfg + 1)
            for k, (label, _root, _cell, _tag, color) in enumerate(present):
                y = -(block + k)
                m, lo, hi, n = results[(label, cl, metric)]
                sig = not (lo <= 0 <= hi)
                ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], color=color, marker="o",
                            markersize=8 if sig else 6, capsize=3, lw=1.6 if sig else 1.1,
                            markerfacecolor=color if sig else "none", zorder=3)
                if ax is axes[0]:
                    yticks.append(y)
                    ylabels.append(label)
            if ax is axes[0]:
                yticks.append(-(block + n_cfg))
                ylabels.append("")
        if ax is axes[0]:
            ax.set_yticks(yticks)
            ax.set_yticklabels(ylabels, fontsize=8)
        ax.set_xlabel(xlabel)

    for ci_, (cl, _t, _r) in enumerate(CONTRASTS):
        y = -(ci_ * (n_cfg + 1) + (n_cfg - 1) / 2)
        axes[0].text(-0.56, y, cl, transform=axes[0].get_yaxis_transform(),
                     ha="center", va="center", fontsize=9, fontweight="bold",
                     color=style.INK)

    axes[0].set_title("(a) foldability", loc="left", fontsize=11)
    axes[1].set_title("(b) property", loc="left", fontsize=11)
    fig.suptitle(
        "Filled marker = 95% CI excludes zero. α=5 raw, gravy, corrected/naive as "
        "labelled, gated, paired on shared inits.\n"
        "The net is the SUM of the two contrasts above it — never quote it as if it "
        "were one of them.", fontsize=9, y=0.995)
    fig.tight_layout(rect=(0.1, 0, 1, 0.96))
    style.save_fig(fig, args.out)
    print(f"wrote {args.out}")

    print(f"\n{'configuration':<42s} {'contrast':<22s} {'ΔpLDDT':>24s} {'Δefficacy':>24s}")
    for label, _root, _cell, _tag, _c in present:
        for cl, _t, _r in CONTRASTS:
            p_ = results[(label, cl, "plddt")]
            e_ = results[(label, cl, "eff")]
            star = lambda v: "*" if not (v[1] <= 0 <= v[2]) else " "
            print(f"{label:<42s} {cl.replace(chr(10), ' '):<22s} "
                  f"{p_[0]:>+8.2f} [{p_[1]:+6.2f},{p_[2]:+6.2f}]{star(p_)} "
                  f"{e_[0]:>+8.3f} [{e_[1]:+6.3f},{e_[2]:+6.3f}]{star(e_)}")


if __name__ == "__main__":
    main()
