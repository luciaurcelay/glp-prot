#!/usr/bin/env python
"""The (efficacy, foldability) plane one cell at a time, faceted by alpha and by host.

Why faceted by alpha. Every reader descending from `adhoc_property_axis_hre.per_init_prop`
hardcodes alpha=5, so §56's 2x2 is an alpha=5 table that does not say so in its title. The
alpha=1 rows exist on disk for all eight cells and were never read. They do not agree:
contrasts change sign and significance between the two alphas (§51's alpha-dependence,
which was established for the correction's foldability effect, applies to the site-selection
contrast too). Pooling the two cancels, so they get a row each.

Reading the panels: the Huang-style default (`random+naive`) is the origin crosshair, so
up-and-right of it is better on both axes. The arrow drawn in each panel is GPS-base ->
GPS-0, i.e. the site-selection half inside the corrected arm -- the only thing that
separates the two methods, and the contrast §56 turns on.

Bars are 95% coherent-bootstrap intervals on the cell mean, not on the contrast; read a
difference off the printed table (`--print`), never off bar overlap.

Usage:
    python scripts/plots/plot_cell_tradeoff_by_alpha.py
    python scripts/plots/plot_cell_tradeoff_by_alpha.py --metric ptm
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from glp_plm.experiments import style
from glp_plm.eval.steering_properties import load_prop
from plot_nu_tradeoff import bootstrap, ci

HOSTS = [("ESM-2-8M", "runs/uniref50_500m_4096_d24_steering", "",
          ["random", "relatedness", "off_manifold"]),
         ("ESM-2-650M", "runs/esm650m_100m_4096_d24_steer", "_650m",
          ["random", "off_manifold"])]
ALPHAS = (1.0, 5.0)
BASE = "random|naive"
GPS_BASE, GPS_0 = "random|corrected", "off_manifold|corrected"

LABEL = {"random|naive": "random+naive\n(Huang default)",
         "random|corrected": "GPS-base\n(random+corr)",
         "relatedness|naive": "relatedness+naive",
         "relatedness|corrected": "relatedness+corr",
         "off_manifold|naive": "off_manifold+naive",
         "off_manifold|corrected": "GPS-0\n(off_man+corr)"}
MARKER = {"random": "D", "off_manifold": "o", "relatedness": "s"}
SHORT = {GPS_BASE: "GPS-base", GPS_0: "GPS-0"}


def per_init_at(d: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Per (direction, init): signed attributable gain + absolute fold metric AT `alpha`.

    The same body as `per_init_prop`, with the hardcoded 5.0 lifted to a parameter.
    alpha=0 stays the per-arm baseline that makes the gain steering-attributable.
    """
    out = []
    for direction, sign in (("up", 1.0), ("down", -1.0)):
        s = d[d["direction"] == direction]
        aa = s[s["alpha"] == alpha].set_index("init_sequence_id")
        a0 = s[s["alpha"] == 0.0].set_index("init_sequence_id")
        for i in aa.index.intersection(a0.index):
            out.append({"init": f"{direction}:{i}",
                        "eff": sign * (aa.loc[i, "delta_prop"] - a0.loc[i, "delta_prop"]),
                        "plddt": aa.loc[i, "plddt"], "ptm": aa.loc[i, "ptm"]})
    return pd.DataFrame(out).set_index("init")


def panel(root: str, tag: str, rules, alpha: float, metric: str, n_boot: int, seed: int):
    cells = {}
    for rule in rules:
        run = f"{root}/steering_diffmean_hydro_hre_{rule}_gravy_r8_t4_n20{tag}"
        for arm, corrected in (("naive", False), ("corrected", True)):
            d = load_prop(run, "gravy", corrected)
            if d is None:
                continue
            p = per_init_at(d, alpha)
            if len(p):
                cells[f"{rule}|{arm}"] = p
    if BASE not in cells:
        return None
    shared, means, draws = bootstrap(cells, metric, n_boot, seed)
    pts = {}
    for k in cells:
        pts[k] = {"x": means[k][0], "y": means[k][1],
                  "xci": ci(draws[k][:, 0]), "yci": ci(draws[k][:, 1])}
    sel = None
    if GPS_BASE in cells and GPS_0 in cells:
        sel = {}
        for ax, c in (("eff", 0), ("fold", 1)):
            dd = draws[GPS_0][:, c] - draws[GPS_BASE][:, c]
            sel[ax] = (float(np.median(dd)),) + ci(dd)
    return {"pts": pts, "sel": sel, "n": len(shared)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="plddt", choices=["plddt", "ptm"])
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    ylab = {"plddt": "pLDDT", "ptm": "pTM"}[args.metric]

    grid = {}
    for r, alpha in enumerate(ALPHAS):
        for c, (host, root, tag, rules) in enumerate(HOSTS):
            grid[(r, c)] = panel(root, tag, rules, alpha, args.metric,
                                 args.n_boot, args.seed)

    fig, axes = plt.subplots(len(ALPHAS), len(HOSTS), figsize=(9.6, 8.0))
    fig.patch.set_facecolor(style.SURFACE)
    cols = style.STEERING_ARM_COLORS

    for (r, c), d in grid.items():
        ax = axes[r][c]
        ax.set_facecolor(style.SURFACE)
        host = HOSTS[c][0]
        if d is None:
            ax.text(0.5, 0.5, "no cells on disk", transform=ax.transAxes,
                    ha="center", color=style.MUTED, fontsize=9)
            ax.set_title(f"{host} · α={ALPHAS[r]:g}", fontsize=9.5, color=style.INK)
            continue
        b = d["pts"][BASE]
        ax.axvline(b["x"], color=style.GRID, lw=1.0, zorder=1)
        ax.axhline(b["y"], color=style.GRID, lw=1.0, zorder=1)

        # GPS-base -> GPS-0: the site-selection half, the contrast §56 turns on.
        if GPS_BASE in d["pts"] and GPS_0 in d["pts"]:
            p0, p1 = d["pts"][GPS_BASE], d["pts"][GPS_0]
            ax.annotate("", xy=(p1["x"], p1["y"]), xytext=(p0["x"], p0["y"]),
                        arrowprops=dict(arrowstyle="->", color=style.INK, lw=1.3,
                                        alpha=0.55, shrinkA=7, shrinkB=7), zorder=2)
        for k, p in d["pts"].items():
            rule, arm = k.split("|")
            col = cols[arm]
            ax.errorbar(p["x"], p["y"],
                        xerr=[[p["x"] - p["xci"][0]], [p["xci"][1] - p["x"]]],
                        yerr=[[p["y"] - p["yci"][0]], [p["yci"][1] - p["y"]]],
                        fmt="none", ecolor=col, elinewidth=1.0, alpha=0.5, zorder=3)
            ax.scatter([p["x"]], [p["y"]], s=72, marker=MARKER[rule], color=col,
                       edgecolors=style.SURFACE, linewidths=1.2, zorder=4)
            if k in (GPS_BASE, GPS_0):
                ax.annotate(SHORT[k], (p["x"], p["y"]), textcoords="offset points",
                            xytext=(9, 6), fontsize=7.2, color=style.INK,
                            fontweight="bold")

        sel = d["sel"]
        if sel:
            def s(v):
                return "*" if (v[1] > 0 or v[2] < 0) else "ns"
            ax.text(0.02, 0.03,
                    f"GPS-0 − GPS-base:  Δeff {sel['eff'][0]:+.3f} {s(sel['eff'])}"
                    f"   Δ{ylab} {sel['fold'][0]:+.2f} {s(sel['fold'])}",
                    transform=ax.transAxes, fontsize=7, color=style.INK)
        ax.text(0.02, 0.95, f"n={d['n']} inits", transform=ax.transAxes,
                fontsize=6.8, color=style.MUTED, va="top")
        ax.set_title(f"{host} · α={ALPHAS[r]:g}", fontsize=9.5, color=style.INK)
        ax.tick_params(labelsize=7.5, colors=style.MUTED)
        ax.grid(color=style.GRID, lw=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(style.GRID)
        if r == len(ALPHAS) - 1:
            ax.set_xlabel("steering-attributable ΔGRAVY", fontsize=8,
                          color=style.SECONDARY)
        if c == 0:
            ax.set_ylabel(f"foldability ({ylab}, clean rows)", fontsize=8,
                          color=style.SECONDARY)

    handles = [plt.Line2D([], [], ls="", marker=MARKER[r], color=style.MUTED,
                          markersize=7, label=r) for r in MARKER]
    handles += [plt.Line2D([], [], ls="", marker="o", color=cols[a], markersize=7,
                           label=a) for a in ("naive", "corrected")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(
        "Property gain against foldability, one point per cell (R8×T4, gravy)\n"
        "rows are steering strength α · crosshair is the Huang-style default · "
        "arrow is GPS-base → GPS-0, the site-selection half\n"
        "bars are 95% CI on the cell mean, NOT on the difference — read differences "
        "off the boxed contrast",
        fontsize=8.5, color=style.INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.88))
    out = Path(args.out or f"docs/figures/cell_tradeoff_by_alpha_{args.metric}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=style.SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
