#!/usr/bin/env python
"""Which (rounds x tokens) parametrisation trades property against foldability best,
at BOTH hosts?

The answer the figure is built to show is a negative one: within a matched edit budget
R*T, the split does not matter. Every budget-matched contrast is null at both hosts on
both axes (16 edits: r8xT2 - r4xT4 = -0.40 pLDDT, p=0.49 at 8M, +0.17, p=0.90 at 650M;
32 edits: the three splits are within 2.3 pLDDT and none separates; 64 edits: r8xT8 -
r16xT4 = -2.0, p=0.49 / -1.5, p=0.56). So the nine cells collapse onto ONE curve per
host, parameterised by the total number of edits, and the only real knob is where on that
curve you sit.

Two panels:
  (a) the trade-off plane -- efficacy against pLDDT, nine cells per host, cells sharing
      a budget drawn with the same marker so their coincidence is visible
  (b) the same cells against their edit budget, which is the axis that actually orders
      them

Everything is at alpha=5 RAW, the top of each run's 0/1/5 grid, corrected arm, `random`
masking, gravy, gated rows. Raw alpha is in units of 1/||v|| and ||v|| differs between
hosts (3.704 at 8M, 27.296 at 650M), so alpha=5 is ~65% of ||h|| at 8M against ~50% at
650M -- a ~27% residual mismatch that §56 documents and this figure does not fix. The
vertical offset between the two curves is therefore NOT a clean host comparison; the
SHAPE of each curve, and the within-budget collapse, are what this figure is for.

Usage:
    python scripts/plots/plot_budget_tradeoff_hosts.py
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

HOSTS = [
    ("ESM-2-8M", "runs/uniref50_500m_4096_d24_steering", "", style.ORANGE_MID, "o"),
    ("ESM-2-650M", "runs/esm650m_100m_4096_d24_steer", "_650m", style.PURPLE_DARK, "s"),
]
CELLS = [(r, t) for r in (4, 8, 16) for t in (2, 4, 8)]
#: Marker per edit budget, so cells that share a budget are visibly the same point.
BUDGET_MARKER = {8: "v", 16: "o", 32: "s", 64: "^", 128: "D"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", default="random")
    ap.add_argument("--property", default="gravy")
    ap.add_argument("--alpha", type=float, default=5.0)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/figures/budget_tradeoff_hosts.png")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    data = {}
    for host, root, tag, color, _mk in HOSTS:
        for r, t in CELLS:
            run = (f"{root}/steering_diffmean_hydro_hre_{args.rule}_{args.property}"
                   f"_r{r}_t{t}_n20{tag}")
            d = load_prop(run, args.property, True)
            if d is None:
                continue
            p = per_init_at(d, args.alpha)
            if not len(p):
                continue
            e = p["eff"].to_numpy(float)
            f = p["plddt"].to_numpy(float)
            ok = np.isfinite(e) & np.isfinite(f)
            e, f = e[ok], f[ok]
            if len(e) < 5:
                continue
            draws = np.array([(e[i].mean(), f[i].mean())
                              for i in (rng.integers(0, len(e), len(e))
                                        for _ in range(args.boot))])
            data[(host, r, t)] = {
                "eff": e.mean(), "plddt": f.mean(), "budget": r * t,
                "eff_ci": np.percentile(draws[:, 0], (2.5, 97.5)),
                "plddt_ci": np.percentile(draws[:, 1], (2.5, 97.5)),
            }

    style.apply_style()
    fig, (ax, ax_b) = plt.subplots(1, 2, figsize=(12.6, 5.2))

    for host, _root, _tag, color, _mk in HOSTS:
        pts = sorted(((k[1] * k[2], v) for k, v in data.items() if k[0] == host),
                     key=lambda kv: kv[0])
        if not pts:
            continue
        ax.plot([v["eff"] for _b, v in pts], [v["plddt"] for _b, v in pts],
                color=color, lw=1.0, alpha=0.45, zorder=1)
        for b, v in pts:
            ax.errorbar(v["eff"], v["plddt"],
                        xerr=[[v["eff"] - v["eff_ci"][0]], [v["eff_ci"][1] - v["eff"]]],
                        yerr=[[v["plddt"] - v["plddt_ci"][0]],
                              [v["plddt_ci"][1] - v["plddt"]]],
                        color=color, marker=BUDGET_MARKER.get(b, "o"), markersize=7,
                        capsize=2, lw=1.0, zorder=3)
        ax.plot([], [], color=color, marker="o", lw=1.0, label=host)

        ax_b.plot([b for b, _v in pts], [v["plddt"] for _b, v in pts],
                  color=color, lw=1.2, marker="o", markersize=5, label=host)

    for (host, r, t), v in data.items():
        if host != "ESM-2-8M":
            continue
        ax.annotate(f"{r}×{t}", (v["eff"], v["plddt"]), textcoords="offset points",
                    xytext=(5, -9), fontsize=7, color=style.MUTED)

    ax.set_xlabel(f"steering-attributable Δ{args.property}  (α={args.alpha:g}, raw)")
    ax.set_ylabel("pLDDT (clean rows)")
    ax.set_title("(a) one curve per host; marker shape = edit budget R×T",
                 loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="upper right")

    ax_b.set_xscale("log", base=2)
    ax_b.set_xticks([8, 16, 32, 64, 128])
    ax_b.set_xticklabels(["8", "16", "32", "64", "128"])
    ax_b.set_xlabel("edit budget R×T (total masked positions rewritten)")
    ax_b.set_ylabel("pLDDT (clean rows)")
    ax_b.set_title("(b) the budget is what orders the cells", loc="left", fontsize=10)
    ax_b.legend(frameon=False, fontsize=9)

    fig.suptitle(
        f"Nine (R, T) cells per host, corrected arm, {args.rule} masking, "
        f"{args.property}, gated. Cells sharing a budget coincide: within a budget the "
        f"split is null at both hosts.", fontsize=9, y=0.99)
    fig.tight_layout()
    style.save_fig(fig, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
