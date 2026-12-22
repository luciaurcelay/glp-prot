#!/usr/bin/env python
"""Section 5.2: the correction reaches a property target by rewriting less, and keeps
the foldability that the spared rewriting would have cost.

This is a MATCHED-PROPERTY comparison, not a matched-budget one. Comparing the two
arms at the same budget answers a different question and runs into the 100%-rewritten
cell, where the corrected arm's pLDDT rises on amino-acid composition rather than on
folding. Here neither arm is read at 100%: the corrected arm reaches the targets at
20-46% coverage, inside the range where its composition stays closer to natural than
the naive arm's.

Runs: the 1B prior with `--mask-without-replacement`, R=10, swept over the mask
fraction -- section 5.1's own prior and schedule. At R=10 without replacement the
mask fraction IS the budget, and coverage is read from `sites_coverage`.

  A  property gained against coverage, both arms. A horizontal line is a property
     target; where it crosses each arm is the rewriting that arm needs for it.
  B  foldability against coverage, both arms, with those two crossings carried down.
     The vertical distance between them is what the spared rewriting is worth.

Both read-offs are linear interpolation between measured budgets, which is stated on
the figure: with four budgets per arm the curve between them is not measured.

Usage:
    GLP_RUNS_ROOT=/path/to/runs python3 scripts/plots/plot_so3_edit_saving.py \
        --host 8m --property gravy --target 0.5 \
        --out docs/figures/so3_edit_saving_5.2.png
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: F401,E402

from analyze_rounds_mask_grid import summarise  # noqa: E402
from glp_plm.experiments import style  # noqa: E402

NAIVE = style.steering_arm_color(False)
CORR = style.steering_arm_color(True)
MASKS = ["01", "025", "05", "10"]
LEAF = "steering_diffmean_{tag}_mwin_random_{prop}_r10_m{m}_n20_norep_{host}"
HOSTS = {"8m": ("esm8m_1b_stream_d24_steer", "8m1b_prior1b"),
         "650m": ("esm650m_1b_stream_d24_steer", "650m1b")}
TAG = {"gravy": "hydro", "charge": "charge", "instability": "instability"}
PLAB = {"gravy": "$\\Delta$GRAVY divergence",
        "charge": "$\\Delta$charge per residue",
        "instability": "$\\Delta$Guruprasad index"}


def load(runs_root: Path, host: str, prop: str, alpha: float, metric: str):
    root, tag = HOSTS[host]
    cov, gain, fold = [], {False: [], True: []}, {False: [], True: []}
    for m in MASKS:
        d = runs_root / root / LEAF.format(tag=TAG[prop], prop=prop, m=m, host=tag)
        if not d.is_dir():
            continue
        s = summarise(d, f"delta_{prop}")
        if not s.get("n_folded"):
            continue
        rows = list(csv.DictReader(open(d / f"expB_diffmean_{prop}.csv")))
        g = {a: s["eff"].get((alpha, a)) for a in (False, True)}
        f = {a: s["fold_arm"].get((a, alpha), {}).get(metric) for a in (False, True)}
        if any(v is None for v in list(g.values()) + list(f.values())):
            continue
        cov.append(100 * float(rows[0].get("sites_coverage") or 0))
        for a in (False, True):
            gain[a].append(float(g[a]))
            fold[a].append(float(f[a]))
    o = np.argsort(cov)
    return (np.asarray(cov)[o],
            {a: np.asarray(gain[a])[o] for a in (False, True)},
            {a: np.asarray(fold[a])[o] for a in (False, True)})


def crossing(cov, gain, fold, target: float) -> Optional[tuple[float, float]]:
    """(coverage, foldability) where this arm's gain curve first reaches `target`."""
    for i in range(1, len(cov)):
        g0, g1 = gain[i - 1], gain[i]
        if (g0 - target) * (g1 - target) <= 0 and g1 != g0:
            t = (target - g0) / (g1 - g0)
            return (cov[i - 1] + t * (cov[i] - cov[i - 1]),
                    fold[i - 1] + t * (fold[i] - fold[i - 1]))
    return None


def _frame(ax) -> None:
    ax.set_facecolor(style.SURFACE)
    ax.grid(True, color=style.GRID, lw=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(style.GRID)
    ax.tick_params(colors=style.MUTED, labelsize=9)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", choices=tuple(HOSTS), default="8m")
    ap.add_argument("--property", choices=tuple(TAG), default="gravy")
    ap.add_argument("--metric", choices=("plddt", "ptm"), default="plddt")
    ap.add_argument("--alpha", type=float, default=5.0)
    ap.add_argument("--target", type=float, default=0.5,
                    help="the property target both arms are read at")
    ap.add_argument("--max-coverage", type=float, default=None,
                    help="only plot budgets up to this coverage percent. The regime "
                         "worth reporting is the one where proteins still fold: "
                         "beyond ~25%% here, pLDDT is already down in the 50s.")
    ap.add_argument("--out", default="docs/figures/so3_edit_saving_5.2.png")
    args = ap.parse_args()

    runs_root = Path(os.environ.get("GLP_RUNS_ROOT", "runs"))
    cov, gain, fold = load(runs_root, args.host, args.property, args.alpha, args.metric)
    if args.max_coverage is not None:
        keep = cov <= args.max_coverage
        cov = cov[keep]
        gain = {a: gain[a][keep] for a in gain}
        fold = {a: fold[a][keep] for a in fold}
    if len(cov) < 2:
        raise SystemExit("not enough folded budgets")

    xr = crossing(cov, gain[False], fold[False], args.target)
    xc = crossing(cov, gain[True], fold[True], args.target)

    style.apply_style()
    fig, (axg, axf) = plt.subplots(2, 1, figsize=(5.8, 7.2), facecolor=style.SURFACE,
                                   sharex=True)
    for a_ in (axg, axf):
        _frame(a_)

    for arm, col in ((False, NAIVE), (True, CORR)):
        axg.plot(cov, gain[arm], color=col, lw=1.9, zorder=3)
        axg.scatter(cov, gain[arm], s=46, color=col, edgecolor=style.SURFACE,
                    linewidth=1.1, zorder=5)
        axf.plot(cov, fold[arm], color=col, lw=1.9, zorder=3)
        axf.scatter(cov, fold[arm], s=46, color=col, edgecolor=style.SURFACE,
                    linewidth=1.1, zorder=5)

    axg.axhline(args.target, color=style.BASELINE, lw=1.2, ls=(0, (5, 4)), zorder=1)
    axg.annotate(f"property target {args.target:g}", (cov[-1], args.target),
                 xytext=(-2, 6), textcoords="offset points", ha="right",
                 color=style.MUTED, fontsize=8.5)
    for pt, col in ((xr, NAIVE), (xc, CORR)):
        if pt is None:
            continue
        c, f = pt
        axg.plot([c, c], [axg.get_ylim()[0], args.target], color=col, lw=1.1,
                 ls=(0, (2, 2)), alpha=0.8, zorder=2)
        axf.plot([c, c], [axf.get_ylim()[0], f], color=col, lw=1.1, ls=(0, (2, 2)),
                 alpha=0.8, zorder=2)
        axf.scatter([c], [f], s=96, facecolor=style.SURFACE, edgecolor=col,
                    linewidth=2.0, zorder=6)
        # The left read-off sits against the axis, so its label goes below-right.
        left = c < 0.5 * (cov[0] + cov[-1])
        axf.annotate(f"{c:.0f}% rewritten", (c, f),
                     xytext=(10, -14) if left else (10, 10),
                     ha="left", textcoords="offset points", color=style.INK,
                     fontsize=9)
    if xr and xc:
        axf.annotate("", xy=(xc[0], xc[1]), xytext=(xr[0], xr[1]),
                     arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.55",
                                     color=style.SECONDARY, lw=2.0, alpha=0.8,
                                     shrinkA=10, shrinkB=10))

    mlab = "pLDDT" if args.metric == "plddt" else "pTM"
    axg.set_ylabel(f"property gained ({PLAB[args.property]})", color=style.INK,
                   fontsize=10)
    axf.set_ylabel(f"foldability (clean {mlab})", color=style.INK, fontsize=10)
    axf.set_xlabel("rewriting: distinct residues rewritten (%)", color=style.INK,
                   fontsize=10)

    proxies = [Line2D([], [], color=NAIVE, lw=2.0, marker="o", ms=5, label="naive"),
               Line2D([], [], color=CORR, lw=2.0, marker="o", ms=5,
                      label="with the GLP correction"),
               Line2D([], [], color=style.MUTED, lw=0, marker="o", ms=7,
                      markerfacecolor=style.SURFACE, markeredgewidth=1.8,
                      label="read off at the target (interpolated)")]
    fig.legend(handles=proxies, loc="lower center", bbox_to_anchor=(0.5, -0.005),
               ncol=2, frameon=False, fontsize=8.5, handlelength=1.6,
               columnspacing=1.4, labelcolor=style.INK)
    fig.tight_layout(rect=(0, 0.085, 1, 1), h_pad=1.4)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, facecolor=style.SURFACE)

    print(f"wrote {out}  ({args.host}, {args.property}, 1B prior, no replacement, "
          f"alpha={args.alpha:g})")
    for i, c in enumerate(cov):
        print(f"  {c:5.1f}% rewritten | gain {gain[False][i]:+.3f}/{gain[True][i]:+.3f}"
              f" | {mlab} {fold[False][i]:6.2f}/{fold[True][i]:6.2f}  (nv/co)")
    if xr and xc:
        print(f"\n  at property {args.target:g}: naive needs {xr[0]:.0f}% rewriting "
              f"-> {mlab} {xr[1]:.2f}")
        print(f"  {' ' * len(f'at property {args.target:g}')}  corrected needs "
              f"{xc[0]:.0f}% -> {mlab} {xc[1]:.2f}")
        print(f"  saving {xr[0] - xc[0]:.0f} points of rewriting, "
              f"{xc[1] - xr[1]:+.2f} {mlab}")


if __name__ == "__main__":
    main()
