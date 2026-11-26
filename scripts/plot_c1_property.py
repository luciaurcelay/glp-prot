#!/usr/bin/env python
"""C1's figure: how much property each method gains, and how that scales with the budget.

Two panels, both on ONE statistic -- `steering_attributable` property change per init
protein, direction-signed, differenced against that arm's own alpha=0 row, degenerate rows
gated out, bootstrapped over init proteins (the definition in
`glp_plm.eval.steering_properties` / `plot_nu_tradeoff`, not a new one):

  LEFT   the four host x prior families at alpha=5 raw, one marker per arm, so the
         baseline (Huang-style `random + naive`), the correction, GPS-0 and -- where it
         exists -- Huang et al.'s own site rule can be read off against each other.
  RIGHT  the r10 dose grid at 8M: the same per-arm levels at three edit budgets
         (2.5 / 5 / 10 % of L per round x 10 rounds), with the corrected-minus-naive gap
         annotated at each.

Why the right panel exists: the left panel's margins are single-seed cells, and §61 put
the between-run SD of the property contrast at 0.047 (drawn as a band off each baseline).
A monotone gap across three budgets is a shape the seed term cannot manufacture, which is
a different kind of evidence from one pooled mean. It is a BUDGET axis, not a steering
axis -- §60.1 showed R and T matter only through their product -- so the x label says
edits, never "strength".

The panels are NOT comparable vertically: alpha=5 raw is a ~27% larger perturbation in
||h|| units at 8M than at 650M (§56), and the right panel's cells rewrite ~34-134
residues against the left's 32.

Usage (CPU, no queue):
  python scripts/plot_c1_property.py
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap  # noqa: F401,E402

from glp_plm.experiments import style  # noqa: E402
from adhoc_property_axis_hre import load_prop  # noqa: E402
from plot_nu_tradeoff import bootstrap, ci  # noqa: E402
from plot_cell_tradeoff_by_alpha import per_init_at  # noqa: E402
from plot_alpha7_families import FAMILIES, BASE, GPS_BASE, GPS_0, load_family  # noqa: E402

ALPHA = 5.0
#: §61.1, measured from the two replicate pairs on disk. Property axis only.
SEED_SD = 0.047

#: The 8M dose grid (chain_logs/chain_dose_r10.sh). (label, leaf fragment, approx edits at
#: the gravy held-out median L=134, over 10 rounds).
DOSE_ROOT = "runs/uniref50_500m_4096_d24_steering"
DOSE_TAG = "_dose"
DOSE_CELLS = [("2.5%", "r10_f2.5_n20", 34), ("5%", "r10_f5_n20", 67),
              ("10%", "r10_f10_n20", 134)]

ARM_STYLE = {BASE: ("random + naive (Huang-style default)", style.ORANGE_MID, "D"),
             GPS_BASE: ("+ correction (GPS-base)", style.PURPLE_LIGHT, "o"),
             GPS_0: ("+ correction + density sites (GPS-0)", style.PURPLE_DARK, "s"),
             "relatedness|corrected": ("relatedness + corr (Huang Alg. 1)",
                                       style.BLUE_DARK, "^")}


def _frame(ax):
    ax.set_facecolor(style.SURFACE)
    ax.tick_params(labelsize=8, colors=style.MUTED)
    ax.grid(color=style.GRID, lw=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(style.GRID)


def levels_at(arms, n_boot: int, seed: int):
    """{arm: (mean, lo, hi)} of the property axis at ALPHA, plus n shared inits."""
    cells = {k: per_init_at(d, ALPHA) for k, d in arms.items()
             if ALPHA in set(d["alpha"].astype(float))}
    cells = {k: v for k, v in cells.items() if len(v)}
    if BASE not in cells:
        return {}, 0, {}
    shared, means, draws = bootstrap(cells, "plddt", n_boot, seed)
    out = {k: (m[0], *ci(draws[k][:, 0])) for k, m in means.items()}
    # The gap is bootstrapped as a paired difference, not as two independent intervals.
    gaps = {}
    if GPS_BASE in draws:
        dd = draws[GPS_BASE][:, 0] - draws[BASE][:, 0]
        gaps["correction"] = (float(np.median(dd)), *ci(dd))
    return out, len(shared), gaps


def load_dose(n_boot: int, seed: int):
    rows = []
    for label, frag, edits in DOSE_CELLS:
        run = f"{DOSE_ROOT}/steering_diffmean_hydro_hre_random_gravy_{frag}{DOSE_TAG}"
        arms = {}
        for arm, corrected in (("naive", False), ("corrected", True)):
            d = load_prop(run, "gravy", corrected)
            if d is not None:
                arms[f"random|{arm}"] = d
        if BASE not in arms:
            print(f"skip dose {label}: no cells under {run}")
            continue
        lv, n, gaps = levels_at(arms, n_boot, seed)
        if not lv:
            continue
        rows.append((label, edits, lv, n, gaps))
    return rows


def fig_c1(fams, dose, n_boot: int):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4),
                             gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor(style.SURFACE)

    # ---------------------------------------------------------------- left: four families
    ax = axes[0]
    _frame(ax)
    xs = np.arange(len(fams))
    off = {BASE: -0.21, GPS_BASE: -0.07, GPS_0: 0.07, "relatedness|corrected": 0.21}
    for arm, (lab, col, mk) in ARM_STYLE.items():
        px, py, plo, phi = [], [], [], []
        for i, (label, lv, n, _g) in enumerate(fams):
            if arm not in lv:
                continue
            m, lo, hi = lv[arm]
            px.append(i + off[arm]); py.append(m); plo.append(m - lo); phi.append(hi - m)
        if not px:
            continue
        ax.errorbar(px, py, yerr=[plo, phi], fmt=mk, ms=5.5, color=col, mec=col,
                    ecolor=col, elinewidth=1.1, capsize=2.5, lw=0, label=lab, zorder=3)
    # The seed term, drawn where it is read: as a band around each baseline marker.
    for i, (label, lv, n, _g) in enumerate(fams):
        if BASE not in lv:
            continue
        b = lv[BASE][0]
        ax.add_patch(plt.Rectangle((i - 0.33, b - SEED_SD), 0.66, 2 * SEED_SD,
                                   color=style.BASELINE, alpha=0.35, lw=0, zorder=1))
    ax.set_xticks(xs)
    ax.set_xticklabels([f.replace(" · ", "\n") for f, _l, _n, _g in fams], fontsize=8)
    ax.set_ylim(-0.09, 0.345)
    ax.set_ylabel("property gain (steering-attributable ΔGRAVY)", fontsize=8.5,
                  color=style.SECONDARY)
    ax.axhline(0, color=style.BASELINE, lw=0.8)
    ns = sorted({n for _l, _lv, n, _g in fams})
    ax.set_title(f"At Huang et al.'s cell (R8 × T4), α=5 raw · n={ns[0] if len(ns)==1 else ns}"
                 " shared init proteins\ngrey band = ±1 between-run SD (0.047) around the"
                 " baseline", fontsize=8.5, color=style.SECONDARY, loc="left")
    ax.legend(fontsize=7.4, frameon=False, loc="upper right", labelcolor=style.SECONDARY)

    # ------------------------------------------------------------------- right: dose grid
    ax = axes[1]
    _frame(ax)
    if dose:
        ed = [e for _l, e, _lv, _n, _g in dose]
        for arm in (BASE, GPS_BASE):
            lab, col, mk = ARM_STYLE[arm]
            m = [lv[arm][0] for _l, _e, lv, _n, _g in dose]
            lo = [lv[arm][0] - lv[arm][1] for _l, _e, lv, _n, _g in dose]
            hi = [lv[arm][2] - lv[arm][0] for _l, _e, lv, _n, _g in dose]
            ax.errorbar(ed, m, yerr=[lo, hi], fmt=mk + "-", ms=5.5, color=col, mec=col,
                        ecolor=col, elinewidth=1.1, capsize=2.5, lw=1.3,
                        label=lab.split(" (")[0], zorder=3)
        # Gaps along the bottom, not above the points: at 2.5% the two arms nearly touch,
        # so an annotation anchored to their top lands in the legend.
        for label, e, lv, _n, gaps in dose:
            if "correction" not in gaps:
                continue
            g, glo, ghi = gaps["correction"]
            ax.annotate(f"gap {g:+.3f}\n[{glo:+.3f}, {ghi:+.3f}]",
                        (e, 0.02), xycoords=("data", "axes fraction"),
                        ha="center", va="bottom", fontsize=6.8, color=style.SECONDARY)
        ax.set_xscale("log")
        # A log axis draws its own 4x10^1 / 6x10^1 minors straight through the cell labels.
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks(ed)
        ax.set_xticklabels([f"{l}\n≈{e}" for l, e, _lv, _n, _g in dose], fontsize=8)
        ax.set_xlabel("edit budget: % of L per round × 10 rounds (≈ residues rewritten)",
                      fontsize=8.5, color=style.SECONDARY)
        ns = sorted({n for _l, _e, _lv, n, _g in dose})
        ax.set_title("ESM-2-8M · prior 500M, r10 dose grid, α=5 raw"
                     f" · n={ns[0] if len(ns)==1 else ns}\ngap = corrected − naive,"
                     " paired per init", fontsize=8.5, color=style.SECONDARY, loc="left")
        # Headroom below zero so the gap labels sit under the naive curve rather than on it.
        lo_all = min(lv[BASE][1] for _l, _e, lv, _n, _g in dose)
        hi_all = max(lv[GPS_BASE][2] for _l, _e, lv, _n, _g in dose)
        ax.set_ylim(lo_all - 0.30 * (hi_all - lo_all), hi_all + 0.06 * (hi_all - lo_all))
        # No tick below zero: the headroom is there to hold the gap labels, not to be read.
        ax.set_yticks([t for t in ax.get_yticks() if t >= 0 and t <= hi_all])
        ax.legend(fontsize=7.4, frameon=False, loc="upper left", labelcolor=style.SECONDARY)
    else:
        ax.text(0.5, 0.5, "dose grid: no cells on disk", ha="center", va="center",
                fontsize=9, color=style.MUTED, transform=ax.transAxes)
    ax.axhline(0, color=style.BASELINE, lw=0.8)

    fig.suptitle("Property gain per arm. Left: four host × prior families at one cell."
                 " Right: one family across three edit budgets.",
                 fontsize=10, color=style.INK, x=0.012, ha="left", y=0.995)
    fig.text(0.012, 0.012, f"steering-attributable, direction-signed, degenerate rows gated,"
             f" {n_boot} bootstrap draws over init proteins. Panels not comparable"
             " vertically (different perturbation in ‖h‖ units and different budget).",
             fontsize=6.8, color=style.MUTED, ha="left")
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="docs/figures")
    args = ap.parse_args()

    fams = []
    for label, root, tag, _c, _l in FAMILIES:
        arms = load_family(root, tag)
        lv, n, gaps = levels_at(arms, args.n_boot, args.seed)
        if not lv:
            print(f"skip {label}: no cells under {root}{tag}")
            continue
        fams.append((label, lv, n, gaps))
        g = gaps.get("correction")
        print(f"{label}: n={n} baseline={lv[BASE][0]:+.3f} "
              f"correction gap={g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}]" if g else label)
    dose = load_dose(args.n_boot, args.seed)
    for label, e, lv, n, gaps in dose:
        g = gaps.get("correction")
        print(f"dose {label} (~{e} edits): n={n} naive={lv[BASE][0]:+.3f} "
              f"corrected={lv[GPS_BASE][0]:+.3f} gap={g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}]")
    if not fams and not dose:
        raise SystemExit("nothing on disk")

    out = Path(args.outdir) / "c1_property_gain.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = fig_c1(fams, dose, args.n_boot)
    fig.savefig(out, dpi=200, facecolor=style.SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
