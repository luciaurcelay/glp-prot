#!/usr/bin/env python
"""rounds_mask_grid's two rows on the NO-REPLACEMENT rectangle: rounds on x.

Rows: what the budget buys (steering-attributable up-down divergence) and what it costs
(clean pLDDT). x is ROUNDS. One line per mask fraction, both arms on every line.

TWO FAMILIES, `--family`. `mwin500m` (default) is the original rectangle: the 500M
prior, gravy only, eight round counts x four mask FRACTIONS. `rxt1b` is the matched-
efficacy campaign (chain_logs/chain_me_rt_1b.sh): the 1B prior, all three properties,
R in {4,8,16} x T in {2,4,8} ABSOLUTE sites per round. The two differ in what a line
means -- a fraction of L against a fixed site count -- so they are never drawn in one
panel; at 10-20% of a median L=136 the two parameterisations overlap only around T=14+.
The r10 mask-fraction family at 1B has one round count and cannot carry this axis at all.

WHY ROUNDS AND COVERAGE ARE DIFFERENT AXES HERE AND NOT IN THE r10 FAMILY. Without
replacement each round takes fresh sites, so coverage is min(1, R x f). At a FIXED round
count that makes coverage a relabelling of the mask fraction, which is why the r10
figure has one axis. Varying R, the same coverage is reached by different (R, f) pairs
-- 10x5%, 5x10% and 2x20% all rewrite about half the protein with very different
numbers of passes -- so rounds is its own axis, and the lines crossing is the point.

Eight lines per panel. Identity is the mask fraction's HUE; the arm is linestyle plus
marker fill (hollow and dashed = naive), never color alone, so the four same-hue pairs
read as pairs and the vertical gap inside each is the correction's effect.

Divergence per arm is mean(up) - mean(down), each direction first differenced against
THAT ARM's own alpha=0 row for the same start, because the correction moves the
property on its own at alpha=0. Foldability is mean clean pLDDT at the same top alpha.

Usage:
  GLP_RUNS_ROOT=/path/to/runs python3 scripts/plots/plot_rounds_grid_norep.py
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: F401,E402

from plot_mask_grid_8m1b_norep import divergence  # noqa: E402
from glp_plm.experiments import style  # noqa: E402

#: family -> (default run root, rounds, [(line label value, dir token)], leaf pattern,
#: line-legend unit, x-axis note). `{r}`/`{m}`/`{suffix}` are filled per cell.
PROP_TOK = {"gravy": "hydro", "charge": "charge", "instability": "instability"}
PROP_UNIT = {"gravy": "$\\Delta$GRAVY", "charge": "$\\Delta$ charge per residue",
             "instability": "$\\Delta$ Guruprasad index"}
FAMILIES = {
    "mwin500m": dict(
        root="uniref50_500m_4096_d24_steering",
        rounds=[1, 2, 3, 5, 7, 10, 20, 30],
        lines=[(2.5, "m025"), (5.0, "m05"), (10.0, "m10"), (20.0, "m20")],
        leaf="steering_diffmean_{tok}_mwin_random_{prop}_r{r}_{m}_n20_norep{suffix}",
        unit="% per round",
        xnote="rounds (no replacement, so coverage $=$ rounds $\\times$ mask)"),
    "rxt1b": dict(
        root="esm8m_1b_stream_d24_steer",
        rounds=[4, 8, 16],
        lines=[(2, "t2"), (4, "t4"), (8, "t8")],
        leaf=("steering_diffmean_{tok}_hre_random_{prop}_r{r}_{m}_n20_me8m1b_norep"
              "{suffix}"),
        # The campaign parameterises the mask in ABSOLUTE sites, the r10 family in % of
        # L. The legend carries both so the two figures can be read in one language:
        # the % is T / median L (136 over the start set), i.e. nominal, while each run's
        # own coverage is measured per protein and printed on stderr.
        unit=" sites per round ($\\approx${pct:g}% of median $L$)",
        pct_of_L={2: 1.5, 4: 2.9, 8: 5.9},
        xnote="rounds (no replacement, so coverage $=$ rounds $\\times$ sites $/\\,L$)"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--family", default="mwin500m", choices=sorted(FAMILIES))
    ap.add_argument("--property", default="gravy",
                    help="one property, or a comma list for mask_grid's 2 x N layout "
                         "(one column per property, rounds on x in both rows)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    fam = FAMILIES[args.family]
    ROUNDS, MASKS, LEAF = fam["rounds"], fam["lines"], fam["leaf"]
    props = [p.strip() for p in args.property.split(",") if p.strip()]
    for pr in props:
        if pr not in PROP_TOK:
            raise SystemExit(f"unknown property {pr!r}")
    root = Path(args.root or (Path(os.environ.get("GLP_RUNS_ROOT", "runs"))
                              / fam["root"]))
    per_prop: dict = {}
    for prop in props:
        series: dict = {}
        print(f"\n== {prop} ==")
        for pct, m in MASKS:
            for r in ROUNDS:
                d = root / LEAF.format(tok=PROP_TOK[prop], prop=prop,
                                       r=r, m=m, suffix=args.suffix)
                if not d.is_dir():
                    continue
                got = divergence(d, f"delta_{prop}", args.n_boot, args.seed)
                if got is None:
                    continue
                vals, fold, cov, n = got
                for arm in (False, True):
                    series.setdefault((pct, arm), []).append(
                        (r, vals[arm][0], fold[(True, arm)][0], cov))
                print(f"{r:>3}x{pct:<5g}  (cov {cov:5.1f}%, n={n}): div naive "
                      f"{vals[False][0]:+6.3f} corr {vals[True][0]:+6.3f} | pLDDT "
                      f"{fold[(True, False)][0]:5.1f} / {fold[(True, True)][0]:5.1f}")
        if series:
            per_prop[prop] = series
    if not per_prop:
        raise SystemExit("no cells on disk")

    style.apply_style()
    cmap = plt.get_cmap("viridis")
    hue = {pct: cmap(0.08 + 0.74 * i / max(len(MASKS) - 1, 1))
           for i, (pct, _) in enumerate(MASKS)}
    ncol = len(per_prop)
    fig, axes = plt.subplots(2, ncol, figsize=(4.6 * ncol + 2.0, 7.2), sharex=True,
                             squeeze=False, facecolor=style.SURFACE)
    for ax in axes.ravel():
        ax.set_facecolor(style.SURFACE)
        ax.grid(True, color=style.GRID, lw=0.7, alpha=0.85)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(style.GRID)
        ax.tick_params(colors=style.MUTED, labelsize=9)

    for ci, (prop, series) in enumerate(per_prop.items()):
        for (pct, arm), v in sorted(series.items()):
            v.sort()
            col = hue[pct]
            ls = "-" if arm else (0, (4, 3))
            mfc = col if arm else style.SURFACE
            for ax, idx in ((axes[0][ci], 1), (axes[1][ci], 2)):
                ax.plot([p[0] for p in v], [p[idx] for p in v], color=col, lw=1.8,
                        ls=ls, marker="o", ms=5.0, mfc=mfc, mec=col, mew=1.4, zorder=3)
        axes[0][ci].axhline(0, color=style.BASELINE, lw=1.0, zorder=1)
        # Per column: the three properties have different units, so a shared y axis
        # would be a scale error, and the unit goes on each column's own label.
        axes[0][ci].set_ylabel("what it buys: divergence, up $-$ down\n"
                               f"({PROP_UNIT[prop]})", color=style.INK, fontsize=10)
        if ncol > 1:
            axes[0][ci].set_title(prop, color=style.INK, fontsize=10.5, pad=6)
        axes[1][ci].set_ylabel("what it costs: clean pLDDT", color=style.INK,
                               fontsize=10)
        axes[1][ci].set_xlabel(fam["xnote"], color=style.INK, fontsize=10)
        axes[1][ci].set_xscale("log")
        axes[1][ci].set_xticks(ROUNDS)
        axes[1][ci].set_xticklabels([str(r) for r in ROUNDS])
        axes[1][ci].minorticks_off()

    h = [Line2D([], [], color=hue[p], lw=2.4,
                label=f"{p:g}" + fam["unit"].format(pct=fam["pct_of_L"][p])
                if "pct_of_L" in fam else f"{p:g}{fam['unit']}")
         for p, _ in MASKS]
    h += [Line2D([], [], color=style.MUTED, lw=1.8, ls=(0, (4, 3)), marker="o", ms=5,
                 mfc=style.SURFACE, mec=style.MUTED, label="naive (hollow, dashed)"),
          Line2D([], [], color=style.MUTED, lw=1.8, marker="o", ms=5,
                 label="GLP-corrected (filled, solid)")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, -0.005), ncol=3,
               frameon=False, fontsize=8.5, labelcolor=style.INK, columnspacing=1.3)
    fig.tight_layout(rect=(0, 0.085, 1, 1))
    out = Path(args.out or f"docs/figures/rounds_grid_norep_{args.family}"
               f"_{'_'.join(props)}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, facecolor=style.SURFACE)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
