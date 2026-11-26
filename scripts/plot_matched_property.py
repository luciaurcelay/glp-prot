#!/usr/bin/env python
"""4.2's figure: at matched property, which arm folds better?

The trade-off plane, one panel per host: x is the property gain the arm actually achieved,
y is how well its output folds, and each arm's three points are its three edit budgets
(2.5 / 5 / 10 % of L per round x 10 rounds). Both axes use the statistic the rest of the
branch uses -- per-init, direction-signed, differenced against the arm's own alpha=0 row
for the property, degenerate rows gated, bootstrapped over the shared init proteins.

WHY THIS AND NOT A BUDGET-MATCHED BAR. The correction's effect IS efficacy, so at a matched
budget the two arms have not moved the same distance and their foldability is not
comparable (that is why 60.3's selector contrasts could be read budget-matched -- their
efficacy was null in every cell -- and this one cannot). The comparison has to be read
HORIZONTALLY: find where the baseline reaches the property the corrected arm reached, and
compare y there. The script prints that crossing and draws it.

WHAT WOULD MAKE IT A RESULT. The budget is what destroys structure (60.1: nine (R,T) cells
collapse onto one monotone curve per host). The corrected arm reaches a given property with
fewer edits, so IF foldability is a function of the budget alone, the saving should come
back as pLDDT and the corrected curve should sit ABOVE the baseline's at equal x. If the
two curves lie on top of each other, the decoding loop's fixed point ate the saving, which
is 13's finding 5 with a new measurement behind it.

THE BASELINE IS NOT MONOTONE IN PROPERTY AT 650M (+0.053 / +0.003 / +0.209 over the three
budgets), so a crossing is interpolated only between the two points that bracket the
target; outside that span the script refuses rather than extrapolating.

Single seed per cell. 61 puts the between-run SD of the foldability contrast at 2.31 pLDDT,
drawn as a bar, because a vertical gap smaller than that is not a result.

Usage (CPU, no queue; needs fold_confidence.csv in every cell):
  python scripts/plot_matched_property.py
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
from plot_alpha7_families import BASE, GPS_BASE  # noqa: E402
from plot_c1_property import ALPHA, CELLS, HOSTS, SEED_SD, _frame  # noqa: E402

#: 61.1, foldability axis. The property axis's own SD is SEED_SD.
SEED_SD_PLDDT = 2.31


def cell_point(run: str, n_boot: int, seed: int):
    """((prop, plddt) means, their CIs, n) for both arms at ALPHA, or None."""
    arms = {}
    for arm, corrected in (("naive", False), ("corrected", True)):
        d = load_prop(run, "gravy", corrected)
        if d is not None:
            arms[f"random|{arm}"] = d
    cells = {k: per_init_at(d, ALPHA) for k, d in arms.items()
             if ALPHA in set(d["alpha"].astype(float))}
    cells = {k: v for k, v in cells.items() if len(v)}
    if BASE not in cells or GPS_BASE not in cells:
        return None
    # A cell whose folds have not landed yet has an all-NaN plddt column; including it
    # would put a point at nan and silently drop the arm's line.
    for k, v in cells.items():
        if not np.isfinite(v["plddt"].to_numpy(dtype=float)).any():
            return None
    shared, means, draws = bootstrap(cells, "plddt", n_boot, seed)
    out = {}
    for k, m in means.items():
        out[k] = {"prop": m[0], "fold": m[1],
                  "prop_ci": ci(draws[k][:, 0]), "fold_ci": ci(draws[k][:, 1])}
    return out, len(shared)


def load_plane(n_boot: int, seed: int):
    panels = []
    for hlabel, root, tag, col in HOSTS:
        rows = []
        for clabel, frag, edits in CELLS:
            run = f"{root}/steering_diffmean_hydro_hre_random_gravy_{frag}{tag}"
            if not os.path.isdir(run):
                print(f"{hlabel}: {clabel} not on disk")
                continue
            got = cell_point(run, n_boot, seed)
            if got is None:
                print(f"{hlabel}: {clabel} has no folded rows yet -- skipped")
                continue
            pt, n = got
            rows.append((clabel, edits, pt, n))
            print(f"{hlabel} {clabel} (~{edits} ed, n={n}): "
                  f"baseline prop={pt[BASE]['prop']:+.3f} pLDDT={pt[BASE]['fold']:.1f} | "
                  f"corrected prop={pt[GPS_BASE]['prop']:+.3f} pLDDT={pt[GPS_BASE]['fold']:.1f}")
        if rows:
            panels.append((hlabel, col, rows))
    return panels


def crossing(rows, target_prop: float):
    """Baseline pLDDT and edit budget where it reaches `target_prop`, or None.

    Linear in (property, pLDDT) and in (property, log edits) between the two baseline
    points that BRACKET the target. No extrapolation: the 650M baseline is not monotone in
    property, so a fit through all three points would invent a crossing.
    """
    pts = sorted(((r[2][BASE]["prop"], r[2][BASE]["fold"], r[1]) for r in rows))
    for (x0, y0, e0), (x1, y1, e1) in zip(pts, pts[1:]):
        if x0 <= target_prop <= x1 and x1 > x0:
            t = (target_prop - x0) / (x1 - x0)
            return y0 + t * (y1 - y0), float(np.exp(np.log(e0) + t * (np.log(e1) - np.log(e0))))
    return None


def fig_plane(panels, n_boot: int):
    fig, axes = plt.subplots(1, len(panels), figsize=(5.9 * len(panels), 5.3))
    if len(panels) == 1:
        axes = [axes]
    fig.patch.set_facecolor(style.SURFACE)

    for ax, (hlabel, col, rows) in zip(axes, panels):
        _frame(ax)
        for arm, mlabel, ls, mk in ((BASE, "baseline (random + naive)", ":", "D"),
                                    (GPS_BASE, "+ GLP correction", "-", "o")):
            pts = sorted((r[2][arm]["prop"], r[2][arm]["fold"], r[0]) for r in rows)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, color=col, lw=1.6,
                    zorder=2)
            for r in rows:
                p = r[2][arm]
                ax.errorbar([p["prop"]], [p["fold"]],
                            xerr=[[p["prop"] - p["prop_ci"][0]], [p["prop_ci"][1] - p["prop"]]],
                            yerr=[[p["fold"] - p["fold_ci"][0]], [p["fold_ci"][1] - p["fold"]]],
                            fmt=mk, ms=6.5, color=col, mec=col,
                            mfc=col if arm == GPS_BASE else style.SURFACE,
                            ecolor=col, elinewidth=1.0, capsize=2, alpha=0.95,
                            label=mlabel if r is rows[0] else None, zorder=3)
                ax.annotate(r[0], (p["prop"], p["fold"]), textcoords="offset points",
                            xytext=(6, 5), fontsize=6.8, color=style.MUTED)

        # The horizontal read, at the corrected arm's cheapest cell.
        lo = min(rows, key=lambda r: r[1])
        tgt = lo[2][GPS_BASE]["prop"]
        cr = crossing(rows, tgt)
        if cr is not None:
            ybase, ebase = cr
            ycorr = lo[2][GPS_BASE]["fold"]
            ax.plot([tgt, tgt], [ybase, ycorr], color=style.INK, lw=1.0, ls="--", zorder=4)
            ax.plot([tgt], [ybase], "x", color=style.INK, ms=7, mew=1.6, zorder=5)
            ax.annotate(f"same property, {ebase / lo[1]:.1f}x the edits\n"
                        f"{ycorr - ybase:+.1f} pLDDT  (between-run SD {SEED_SD_PLDDT})",
                        (tgt, 0.5 * (ybase + ycorr)), textcoords="offset points",
                        xytext=(9, -4), fontsize=7.2, color=style.INK)
        else:
            ax.text(0.5, 0.04, "no bracketing baseline point for the matched-property read",
                    transform=ax.transAxes, ha="center", fontsize=7.2, color=style.MUTED)

        ns = sorted({r[3] for r in rows})
        ax.set_title(f"{hlabel}\nn={ns[0] if len(ns) == 1 else ns} shared init proteins per"
                     " cell - labels are the mask fraction per round",
                     fontsize=8.8, color=style.SECONDARY, loc="left")
        ax.set_xlabel("property gain (steering-attributable dGRAVY)", fontsize=9,
                      color=style.SECONDARY)
        ax.set_ylabel("foldability (mean pLDDT)", fontsize=9, color=style.SECONDARY)
        ax.legend(fontsize=7.6, frameon=False, loc="lower left", labelcolor=style.SECONDARY)

    fig.suptitle("At matched property, does the correction's budget saving come back as"
                 " structure?", fontsize=10.5, color=style.INK, x=0.012, ha="left", y=0.992)
    fig.text(0.012, 0.012, "Each path is one arm over three edit budgets, alpha=5 raw. Read"
             " HORIZONTALLY: at equal property the corrected arm uses fewer edits, and the"
             f" dashed tie is what that is worth in pLDDT.\n{n_boot} bootstrap draws over"
             " init proteins; single seed per cell.",
             fontsize=6.8, color=style.MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="docs/figures")
    args = ap.parse_args()

    panels = load_plane(args.n_boot, args.seed)
    if not panels:
        raise SystemExit("no folded dose cells on disk yet")
    out = Path(args.outdir) / "c2_matched_property.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = fig_plane(panels, args.n_boot)
    fig.savefig(out, dpi=200, facecolor=style.SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
