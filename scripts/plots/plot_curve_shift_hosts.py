#!/usr/bin/env python
"""Does GPS's site rule MOVE the trade-off curve, or only slide along it?

This is the claim GPS is actually for: more property gain for LESS foldability lost than
a random method -- not a better point on the same curve, a better curve. §60.1 showed the
nine (R, T) cells of the `random` rule collapse onto one curve per host ordered by the
edit budget, so "above that curve" is a well-posed question with a drawable answer.

Two readings, and the figure prints both because they rest on different assumptions:

  - **Budget-matched (primary, assumption-free).** Cells with the same R*T, `off_manifold`
    against `random`, paired on the init proteins. No curve is fitted, so a convex curve
    cannot manufacture a residual.
  - **Curve residual (summary).** The `random` cells fit a line in the (efficacy, pLDDT)
    plane and each `off_manifold` cell's vertical gap from it is bootstrapped coherently.
    Convenient for one number per cell, but it inherits the linearity assumption; where
    the two readings disagree, the budget-matched one wins.

Everything is alpha=5 RAW, corrected arm, gravy, gated (see §60's header on what raw alpha
does and does not license across hosts). At 650M only the three 32-edit `off_manifold`
cells exist, so that host is answered at one budget with three splits -- which §60.1's
null makes three replicates rather than three conditions.

Usage:
    python scripts/plots/plot_curve_shift_hosts.py
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _bootstrap  # noqa: F401,E402

from glp_plm.eval.steering_properties import load_prop  # noqa: E402
from plot_gps0_tradeoff import per_init_at  # noqa: E402

from glp_plm.experiments import style  # noqa: E402

HOSTS = [
    ("ESM-2-8M", "runs/uniref50_500m_4096_d24_steering", ""),
    ("ESM-2-650M", "runs/esm650m_100m_4096_d24_steer", "_650m"),
]
CELLS = [(r, t) for r in (4, 8, 16) for t in (2, 4, 8)]
RULE_LOOK = {
    "random": ("uniform random", style.MUTED, "o", "-"),
    "off_manifold": ("off-manifold (GPS-0's rule)", style.PURPLE_DARK, "s", "--"),
}


def cell(root: str, tag: str, rule: str, r: int, t: int, prop: str, alpha: float):
    run = f"{root}/steering_diffmean_hydro_hre_{rule}_{prop}_r{r}_t{t}_n20{tag}"
    d = load_prop(run, prop, True)
    if d is None:
        return None
    p = per_init_at(d, alpha)
    return p if len(p) else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--property", default="gravy")
    ap.add_argument("--alpha", type=float, default=5.0)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/figures/curve_shift_hosts.png")
    args = ap.parse_args()

    style.apply_style()
    fig, axes = plt.subplots(1, len(HOSTS), figsize=(12.6, 5.3), sharey=False)

    for ax, (host, root, tag) in zip(axes, HOSTS):
        rules = {}
        for rule in RULE_LOOK:
            rules[rule] = {c: cell(root, tag, rule, c[0], c[1], args.property,
                                   args.alpha) for c in CELLS}
            rules[rule] = {k: v for k, v in rules[rule].items() if v is not None}
        if not rules["off_manifold"]:
            continue
        shared = np.array(sorted(set.intersection(
            *[set(v.index) for r in rules for v in rules[r].values()])))

        print(f"\n######## {host}   ({len(shared)} inits, α={args.alpha:g} raw, "
              f"corrected arm, gated)")
        print("  --- budget-matched, paired, no curve fitted (PRIMARY) ---")
        print(f"  {'cell':>9s} {'budget':>7s} | {'Δefficacy':>22s} | {'ΔpLDDT':>24s}")
        rng = np.random.default_rng(args.seed)
        for c in sorted(rules["off_manifold"], key=lambda k: k[0] * k[1]):
            o = rules["off_manifold"][c].loc[shared]
            r_ = rules["random"][c].loc[shared]
            bits = []
            for metric in ("eff", "plddt"):
                x = (o[metric].to_numpy(float) - r_[metric].to_numpy(float))
                x = x[np.isfinite(x)]
                dr = np.array([x[rng.integers(0, len(x), len(x))].mean()
                               for _ in range(args.boot)])
                lo, hi = np.percentile(dr, (2.5, 97.5))
                bits.append(f"{x.mean():+6.3f} [{lo:+.2f},{hi:+.2f}] "
                            f"p={wilcoxon(x).pvalue:.2g}")
            print(f"  r{c[0]}×T{c[1]:<5d} {c[0]*c[1]:>7d} | {bits[0]:>22s} | "
                  f"{bits[1]:>24s}")

        # --- curve residual (summary reading) -------------------------------------
        R = {k: v.loc[shared, ["eff", "plddt"]].to_numpy(float)
             for k, v in rules["random"].items()}
        O = {k: v.loc[shared, ["eff", "plddt"]].to_numpy(float)
             for k, v in rules["off_manifold"].items()}

        def resid(idx):
            xs = np.array([np.nanmean(R[k][idx], axis=0) for k in R])
            b, a = np.polyfit(xs[:, 0], xs[:, 1], 1)
            return {k: float(np.nanmean(O[k][idx], axis=0)[1]
                             - (a + b * np.nanmean(O[k][idx], axis=0)[0])) for k in O}

        base = resid(np.arange(len(shared)))
        rng2 = np.random.default_rng(args.seed)
        draws = {k: [] for k in O}
        for _ in range(args.boot):
            for k, v in resid(rng2.integers(0, len(shared), len(shared))).items():
                draws[k].append(v)
        print("  --- vertical gap above the fitted random curve (summary) ---")
        for k in sorted(O, key=lambda c: c[0] * c[1]):
            d = np.array(draws[k])
            lo, hi = np.percentile(d, (2.5, 97.5))
            print(f"  r{k[0]}×T{k[1]:<5d} {base[k]:+7.2f} [{lo:+.2f}, {hi:+.2f}]")

        # --- panel -----------------------------------------------------------------
        for rule, (label, color, mk, ls) in RULE_LOOK.items():
            pts = sorted(((k[0] * k[1], np.nanmean(v, axis=0))
                          for k, v in (R if rule == "random" else O).items()),
                         key=lambda kv: kv[0])
            if not pts:
                continue
            ax.plot([v[0] for _b, v in pts], [v[1] for _b, v in pts], color=color,
                    lw=1.3, ls=ls, marker=mk, markersize=7, label=label, zorder=3)
        for k, v in O.items():
            m = np.nanmean(v, axis=0)
            ax.annotate(f"{k[0]}×{k[1]}", (m[0], m[1]), textcoords="offset points",
                        xytext=(5, 5), fontsize=7, color=style.MUTED)
        ax.set_xlabel(f"steering-attributable Δ{args.property}  "
                      f"(α={args.alpha:g}, raw)")
        ax.set_ylabel("pLDDT (clean rows)")
        ax.set_title(f"{host}", loc="left", fontsize=11)
        ax.legend(frameon=False, fontsize=8, loc="upper right")

    fig.suptitle(
        "Does the off-manifold site rule move the curve? Up-and-right of the random "
        "curve is the GPS claim; below it is the opposite. Corrected arm, gravy, gated, "
        "α=5 raw.", fontsize=9, y=0.99)
    fig.tight_layout()
    style.save_fig(fig, args.out)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
