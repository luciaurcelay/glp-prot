#!/usr/bin/env python
"""Plot the rounds x mask grid: what the corrector buys, and what the decoder costs.

Three panels, because the two quantities have different units and a twin y-axis is the
single most common way to make a chart lie about which curve is "above" the other. The
left column shares its x axis (rounds at a fixed 10% mask) so the two panels read as one
figure; the right panel re-plots foldability against COVERAGE, which is what actually
governs it.

Panels:
  A  steering-attributable up-down property divergence vs rounds, naive and corrected
  B  clean-row pLDDT at alpha=0 vs rounds, naive and corrected (the operator's own cost,
     with no steering in it) plus the natural starting proteins as the zero
  C  clean-row pLDDT vs coverage over every folded cell, whatever (rounds, mask) produced
     it -- the test of whether coverage, not rounds, is the controlling variable

Colors are the first two slots of the reference categorical palette, in its fixed order
and unmodified (blue #2a78d6, orange #eb6834). The palette validator could not be run here
(no node on the login node), so no new color was invented: the documented-passing pair is
used as-is. Identity is never color-alone -- both panels carry a legend and the series are
direct-labeled at their right end.

Usage:
    GLP_RUNS_ROOT=runs python3 scripts/plot_rounds_mask_grid.py \
        --natural runs/uniref50_500m_4096_d24_steering/natural_starts_hydro \
        --out docs/figures/rounds_mask_grid.png
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import _bootstrap  # noqa: F401

from analyze_rounds_mask_grid import AUTO_CELLS, STEER_ROOT, summarise

SERIES = {"naive": "#2a78d6", "corrected": "#eb6834"}
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#d9d8d4"
SURFACE = "#fcfcfb"


def collect(root: Path, prop_col: str, require_fold: bool = True) -> list[dict]:
    out = []
    for (k, frac), leaf in sorted(AUTO_CELLS.items()):
        d = root / leaf
        if not d.is_dir():
            continue
        s = summarise(d, prop_col)
        if require_fold and not s["n_folded"]:
            continue                      # unfolded cells have no pLDDT to plot
        s["k"], s["frac"] = k, frac
        s["cover"] = 1.0 - (1.0 - frac) ** k
        out.append(s)
    return out



# Four mask fractions, in the palette's fixed order. Color encodes the fraction and
# NEVER its rank, so adding a fraction repaints nothing.
MASK_COLORS = {0.025: "#2a78d6", 0.05: "#eb6834", 0.10: "#1baf7a", 0.20: "#eda100"}


def figure_two(cells: list[dict], alphas: list[float], nat: Optional[dict],
               out: Path) -> None:
    """Rounds on x, mask fraction as the series, property AND pLDDT as the two rows.

    Both arms are drawn. Arm is a LINESTYLE (solid corrected, dashed + hollow naive) and
    mask fraction is the color, rather than eight colored series: four hues with a second
    channel stays readable and keeps identity off color alone, which eight hues would not.
    The vertical distance between a dashed and a solid line of the same color is what the
    corrector buys at that fraction, read directly off the panel.

    Round 0 is the un-decoded start in both rows: divergence 0 by construction, and the
    natural starts' pLDDT. The x axis is symlog so that 0 can appear at all.

    The pLDDT row is sparse on purpose rather than by omission: foldability needs the
    separate fold stage, and at the time of writing only the 10% series is complete. A
    fraction with one folded cell is drawn as a lone marker, not joined into a line that
    would imply a trend through a single point.
    """
    alphas = [a for a in alphas if a > 0]
    nat_pl = nat["plddt"] if (nat and nat.get("plddt")) else None
    fig, axes = plt.subplots(2, len(alphas), figsize=(5.4 * len(alphas), 6.4),
                             sharex=True, sharey="row", facecolor=SURFACE,
                             squeeze=False)
    # 0 is a plotted x position (the un-decoded start), so it needs a tick of its own --
    # taking the ticks from the cells alone draws the point and labels no origin.
    rounds_seen = [0] + sorted({c["k"] for c in cells})
    for j, alpha in enumerate(alphas):
        for i, row in enumerate(("property", "plddt")):
            ax = axes[i][j]
            ax.set_facecolor(SURFACE)
            ax.grid(True, color=GRID, lw=0.8, alpha=0.9)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(GRID)
            ax.tick_params(colors=INK2, labelsize=9)
            for frac in sorted(MASK_COLORS):
                sel = sorted((c for c in cells if abs(c["frac"] - frac) < 1e-9),
                             key=lambda c: c["k"])
                for arm in (True, False):
                    if row == "property":
                        pts = [(c["k"], c["eff"].get((alpha, arm))) for c in sel]
                        zero = 0.0
                    else:
                        pts = [(c["k"], c["fold_arm"].get((arm, alpha), {}).get("plddt"))
                               for c in sel]
                        zero = nat_pl
                    pts = [(k, v) for k, v in pts if v is not None]
                    if not pts:
                        continue
                    xs = ([0] if zero is not None else []) + [k for k, _ in pts]
                    ys = ([zero] if zero is not None else []) + [v for _, v in pts]
                    style = dict(color=MASK_COLORS[frac], marker="o", ms=5.5, zorder=3)
                    if arm:
                        style.update(ls="-", mec=SURFACE, mew=1.2,
                                     label=f"{100*frac:g}%")
                    else:
                        # hollow + dashed: the naive arm reads as the lighter of the pair
                        # at a glance, and the gap to its solid twin is the corrector
                        style.update(ls=(0, (4, 2.5)), mfc=SURFACE, mew=1.6, lw=1.6)
                    # one measured point: a marker, never a line implying a trend
                    if len(pts) == 1:
                        ax.plot([pts[0][0]], [pts[0][1]], ls="none",
                                **{k2: v2 for k2, v2 in style.items() if k2 != "ls"})
                    else:
                        ax.plot(xs, ys, lw=style.pop("lw", 2.0), **style)
            if row == "plddt" and nat_pl is not None:
                ax.axhline(nat_pl, color=INK2, lw=1.2, ls=(0, (5, 4)), zorder=2)
                if j == 0:
                    ax.annotate(f"natural starts ({nat_pl:.1f})", (0, nat_pl),
                                xytext=(4, -12), textcoords="offset points",
                                color=INK2, fontsize=8.5)
            if i == 0:
                ax.set_title(f"$\\alpha$={alpha:g}", color=INK, fontsize=10.5,
                             loc="left", pad=5)
            if j == 0:
                ax.set_ylabel("$\\Delta$gravy divergence" if i == 0
                              else "clean pLDDT",
                              color=INK, fontsize=10)
            if i == 1:
                ax.set_xscale("symlog", linthresh=1)
                ax.set_xlim(left=-0.22)
                ax.set_xticks(rounds_seen)
                ax.set_xticklabels([str(k) for k in rounds_seen])
                ax.set_xlabel("rounds; 0 = the un-decoded start", color=INK, fontsize=10)
    from matplotlib.lines import Line2D
    handles, labels = axes[0][-1].get_legend_handles_labels()
    handles += [Line2D([], [], color=INK2, ls="-", lw=2.0),
                Line2D([], [], color=INK2, ls=(0, (4, 2.5)), lw=1.6)]
    labels += ["corrected", "naive"]
    axes[0][-1].legend(handles, labels, frameon=False, fontsize=8.5, labelcolor=INK2,
                       loc="upper left", ncol=2, columnspacing=1.2,
                       title="masked per round          arm",
                       title_fontproperties={"size": 8.5})
    fig.suptitle("Both outcomes against rounds, for four mask fractions and both arms",
                 color=INK, fontsize=10.5, x=0.012, ha="left", y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", default=os.environ.get("GLP_RUNS_ROOT", "runs"))
    ap.add_argument("--property", default="gravy")
    ap.add_argument("--natural", help="folded natural-starts dir (the pLDDT zero)")
    ap.add_argument("--alpha", type=float, default=5.0,
                    help="alpha the property panel is read at (default 5)")
    ap.add_argument("--out", default="docs/figures/rounds_mask_grid.png")
    ap.add_argument("--out2", default="docs/figures/rounds_mask_alpha.png",
                    help="second figure: efficacy vs coverage, per mask fraction and alpha")
    args = ap.parse_args()

    # same column the table uses -- the per-row signed property change
    prop_col = f"delta_{args.property}"
    root = Path(args.runs_root) / STEER_ROOT.name
    cells = collect(root, prop_col)
    if not cells:
        raise SystemExit("no folded cells found")

    axis = sorted([c for c in cells if abs(c["frac"] - 0.10) < 1e-9], key=lambda c: c["k"])
    nat = summarise(Path(args.natural), prop_col) if args.natural else None

    fig = plt.figure(figsize=(11.0, 5.4), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 0.92], hspace=0.16, wspace=0.26,
                          left=0.07, right=0.97, top=0.88, bottom=0.11)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[1, 0], sharex=axA)
    axC = fig.add_subplot(gs[:, 1])

    for ax in (axA, axB, axC):
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, lw=0.8, alpha=0.9)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=9)

    # Round 0 is the un-decoded starting protein: no generation has happened, so the
    # property has not moved (divergence 0 by construction, not measured) and the
    # foldability is the natural starts' own. Both arms share it -- the correction cannot
    # have run either. It anchors the axis: without it panel B's fall has no origin and
    # r1's 72.2 reads as a level rather than as a 3-point drop already taken.
    ks = [0] + [c["k"] for c in axis]
    nat_plddt = nat["plddt"] if (nat and nat["plddt"]) else None

    # ---- A: what the corrector buys
    for arm, label in ((False, "naive"), (True, "corrected")):
        y = [0.0] + [c["eff"].get((args.alpha, arm)) for c in axis]
        axA.plot(ks, y, color=SERIES[label], lw=2.0, marker="o", ms=5.5,
                 mec=SURFACE, mew=1.2, label=label, zorder=3)
    axA.set_ylabel(f"$\\Delta${args.property} divergence", color=INK, fontsize=10)
    axA.set_title(f"A  What the corrector buys (attributable, $\\alpha$={args.alpha:g})",
                  color=INK, fontsize=10.5, loc="left", pad=6)
    axA.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper left")
    plt.setp(axA.get_xticklabels(), visible=False)

    # ---- B: what the operator costs, at alpha=0 so no steering is in it
    for arm, label in ((False, "naive"), (True, "corrected")):
        y = [nat_plddt] + [c["fold_arm"].get((arm, 0.0), {}).get("plddt") for c in axis]
        axB.plot(ks, y, color=SERIES[label], lw=2.0, marker="o", ms=5.5,
                 mec=SURFACE, mew=1.2, label=label, zorder=3)
    if nat and nat["plddt"]:
        axB.axhline(nat["plddt"], color=INK2, lw=1.2, ls=(0, (5, 4)), zorder=2)
        axB.annotate(f"natural starts ({nat['plddt']:.1f})",
                     (ks[-1], nat["plddt"]), xytext=(-4, -12),
                     textcoords="offset points", color=INK2, fontsize=8.5, ha="right")
    axB.set_xscale("symlog", linthresh=1)
    # symlog's linear stretch is symmetric about 0, so it reserves room for -1 that no
    # data can occupy; clip it or the axis opens with a quarter-panel of blank.
    axB.set_xlim(left=-0.22)
    axB.set_xticks(ks)
    axB.set_xticklabels([str(k) for k in ks])
    axB.set_xlabel("rounds (mask 10% per round); 0 = the un-decoded start", color=INK, fontsize=10)
    axB.set_ylabel("clean pLDDT at $\\alpha$=0", color=INK, fontsize=10)
    axB.set_title("B  What the decoding loop costs (both arms)", color=INK,
                  fontsize=10.5, loc="left", pad=6)
    axB.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower left")

    # ---- C: coverage is the controlling variable
    marks = {0.025: "^", 0.05: "s", 0.10: "o", 0.20: "D"}
    for c in cells:
        pl = c["fold_arm"].get((False, 0.0), {}).get("plddt")
        if pl is None:
            continue
        axC.plot(100 * c["cover"], pl, marker=marks.get(c["frac"], "o"), ms=8,
                 color=SERIES["naive"], mec=SURFACE, mew=1.4, zorder=3, ls="none")
        x = 100 * c["cover"]
        left = x > 80                      # otherwise the label leaves the axes
        dy = {0.025: 7, 0.10: -3}.get(c["frac"], -3) if 20 < x < 30 else -3
        axC.annotate(f"{c['k']}$\\times${100*c['frac']:g}%", (x, pl),
                     xytext=(-7 if left else 7, dy), textcoords="offset points",
                     color=INK2, fontsize=8.5, ha="right" if left else "left")
    if nat and nat["plddt"]:
        axC.axhline(nat["plddt"], color=INK2, lw=1.2, ls=(0, (5, 4)), zorder=2)
        axC.annotate("natural starts", (2, nat["plddt"]), xytext=(2, 5),
                     textcoords="offset points", color=INK2, fontsize=8.5)
    axC.set_xlim(0, 104)
    axC.set_xlabel("coverage: distinct residues rewritten (%)", color=INK, fontsize=10)
    axC.set_ylabel("clean pLDDT at $\\alpha$=0, naive arm", color=INK, fontsize=10)
    axC.set_title("C  pLDDT vs coverage, every folded cell", color=INK,
                  fontsize=10.5, loc="left", pad=6)
    # Marks where the near-linear stretch ends. Stated as geometry, not as a claim about
    # what causes it -- the caption's job, not the panel's.
    axC.axvspan(65, 104, color=GRID, alpha=0.45, zorder=0, lw=0)
    # top of the band: the bottom is where the two highest-coverage cells sit
    axC.annotate("beyond 65% coverage\npLDDT stops falling", (84, 0.80),
                 xycoords=("data", "axes fraction"), color=INK2, fontsize=8.5,
                 ha="center", va="bottom")

    all_alphas = sorted({a for c in cells for (a, _) in c["eff"]})
    figure_two(collect(root, prop_col, require_fold=False), all_alphas, nat,
                   Path(args.out2))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(f"wrote {out}")
    print("\ncells plotted:")
    for c in cells:
        print(f"  {c['k']:>3} x {100*c['frac']:>5.1f}%  cover {100*c['cover']:>5.1f}%  "
              f"pLDDT nai {c['fold_arm'].get((False,0.0),{}).get('plddt')}")


if __name__ == "__main__":
    main()
