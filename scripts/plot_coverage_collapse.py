#!/usr/bin/env python
"""The rounds x mask grid in three panels, by collapsing the two knobs into one.

The grid has five quantities -- rounds, mask fraction, property gain, foldability and
GLP loss -- which is why every faithful rendering of it so far needed eight to ten
panels and read as a wall of numbers. This script is the other move: show that two of
the five axes are ONE axis, and then spend the saved panels on the trade-off.

The reduction is coverage = 1-(1-f)^k, the expected fraction of positions rewritten at
least once (masking is with replacement). It is earned for efficacy and NOT for
foldability, and the figure says which is which rather than averaging over the
difference:

  * property gain vs coverage: R2 = 0.966 over all 29 cells (vs 0.890 for the edit
    budget k*f and 0.518 for rounds alone). Four mask fractions land on one curve.
  * foldability vs coverage: R2 = 0.895, statistically tied with budget's 0.902, and at
    matched coverage above ~40% the cells disagree by ~4-5 pLDDT. Paired on shared
    inits that gap is 20x5% over 10x10% +4.76 [+0.15, +9.36] p=0.14, and 5x20% over
    10x10% +3.79 [-0.69, +8.27] p=0.049 -- suggestive, UNRESOLVED at n=39. The matching
    low-coverage control is null (-0.12 and -1.79, both p>0.4), so the residual is a
    high-coverage phenomenon and not a scatter that is everywhere.

So panel A is a law, panel B is a law plus an open question, and the open question is
drawn (the matched-coverage cells are joined by a vertical bracket) instead of being
smoothed into a single trend line.

GLP loss deliberately gets NO axis. SS19.3 bans the absolute value as a quality metric,
SS30 extends that ban to within-trajectory monitoring, and the paired corrected-minus-
naive gap collapses on nothing (best R2 = 0.669 on coverage). A quantity that is banned
as a judgement and has no law in these coordinates does not earn a panel in the figure
contributors read first; it stays in the heatmap as the operator diagnostic it is.

Colors are the reference categorical palette's first four slots, unmodified, encoding
the mask fraction (never its rank, so adding a fraction repaints nothing). Identity is
never color-alone: every series is direct-labeled or legended.

Usage:
    python scripts/plot_coverage_collapse.py \
        --natural runs/uniref50_500m_4096_d24_steering/natural_starts_hydro \
        --out docs/figures/coverage_collapse.png
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import _bootstrap  # noqa: F401

from analyze_rounds_mask_grid import AUTO_CELLS, STEER_ROOT, summarise

MASK_COLORS = {0.025: "#2a78d6", 0.05: "#eb6834", 0.10: "#1baf7a", 0.20: "#eda100"}
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#d9d8d4"
SURFACE = "#fcfcfb"


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)


def fit(xs, ys):
    """Least-squares line; returns (slope, intercept, R2)."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    return b, a, 1 - ss_res / ss_tot


def collect(root: Path, prop_col: str, alpha: float) -> list[dict]:
    out = []
    for (k, frac), leaf in sorted(AUTO_CELLS.items()):
        d = root / leaf
        if not d.is_dir():
            continue
        s = summarise(d, prop_col)
        s["k"], s["frac"] = k, frac
        s["cover"] = 1.0 - (1.0 - frac) ** k
        s["prop"] = s["eff"].get((alpha, True))
        # Foldability MUST be read at the same alpha and the same arm as the gain above
        # it, because the figure tells the reader to pair the two panels vertically.
        # This panel used to show the naive arm at alpha=0 -- the decoding loop's own
        # cost, with neither steering nor the corrector in it -- which is a defensible
        # quantity on its own and the wrong one to put under a gain measured at alpha=5:
        # it overstated the foldability a setting actually delivers by up to 8.9 pLDDT
        # (10 rounds x 5%: 64.2 at alpha=0 naive, 55.4 at alpha=5 corrected), median
        # 2.4 over the 24 folded cells. The decoding-only floor is kept as a single grey
        # reference curve instead, so the gap it used to hide is now the thing on show.
        s["plddt"] = (s["fold_arm"].get((True, alpha)) or {}).get("plddt")
        s["plddt_nosteer"] = (s["fold_arm"].get((False, 0.0)) or {}).get("plddt")
        # Composition distance (pp from the natural amino-acid distribution) for the
        # same arm and alpha. Carried so panel B can mark the cells where a RISING
        # pLDDT coincides with the most damaged composition -- see FLAG_MARGIN.
        s["comp"] = s["comp_arm"].get((True, alpha))
        out.append(s)
    return out


def label(c: dict) -> str:
    return f"{c['k']}x{c['frac']*100:g}%"


def series(cells: list[dict], frac: float, xk: str, yk: str) -> list[dict]:
    """One mask fraction's cells, ordered by rounds, with both quantities present.

    Ordering by ROUNDS and not by x is what makes the connecting line a trajectory
    ("hold the mask fraction, turn the rounds knob") rather than a shape traced
    through a cloud. Coverage happens to be monotone in rounds, so the two orders
    agree here -- but only the rounds order stays meaningful if that ever stops
    being true.
    """
    sel = [c for c in cells if abs(c["frac"] - frac) < 1e-9
           and c.get(xk) is not None and c.get(yk) is not None]
    return sorted(sel, key=lambda c: c["k"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default=os.environ.get("GLP_RUNS_ROOT", "runs"))
    ap.add_argument("--property", default="gravy")
    ap.add_argument("--alpha", type=float, default=5.0)
    ap.add_argument("--natural", help="folded natural-starts dir (the pLDDT reference)")
    ap.add_argument("--out", default="docs/figures/coverage_collapse.png")
    args = ap.parse_args()

    root = Path(args.runs_root) / STEER_ROOT.name
    if not root.is_dir():
        root = STEER_ROOT
    cells = collect(root, f"delta_{args.property}", args.alpha)

    nat_plddt = None
    if args.natural:
        nat = summarise(Path(args.natural), f"delta_{args.property}")
        nat_plddt = nat["plddt"]

    # Two panels, not three. A trade-off panel in the (foldability, gain) plane was
    # tried and cut: both of its axes are driven by coverage, so the four trajectories
    # are near-collinear, cross each other, and read as spaghetti. The exchange rate is
    # recovered from these two panels by reading them vertically at one coverage, which
    # is the question a reader actually has ("if I rewrite 40% of the residues, what do
    # I get and what do I pay"). A gain/cost RATIO is deliberately not offered as the
    # third panel either -- same reason analyze_rounds_mask_grid.py refuses to print
    # one: where the cost CI spans zero the denominator is noise and the ratio is an
    # artifact of it.
    fig, (axA, axB) = plt.subplots(2, 1, figsize=(10.5, 7.4), sharex=True,
                                   facecolor=SURFACE,
                                   gridspec_kw={"hspace": 0.16})
    for ax in (axA, axB):
        style(ax)

    # --- A: efficacy collapses on coverage -----------------------------------
    pts = [c for c in cells if c["prop"] is not None]
    xs = [c["cover"] * 100 for c in pts]
    ys = [c["prop"] for c in pts]
    _, _, r2 = fit(xs, ys)
    # One line per mask fraction, each tracing the rounds knob. Four lines that lie on
    # top of each other IS the collapse -- a scatter makes the reader group the colors
    # mentally and then trust an R2 printed in the title; superimposed trajectories
    # show it directly, and would show a failure just as directly by separating.
    for frac in sorted(MASK_COLORS):
        sel = series(pts, frac, "cover", "prop")
        axA.plot([c["cover"] * 100 for c in sel], [c["prop"] for c in sel],
                 color=MASK_COLORS[frac], lw=1.8, marker="o", ms=5.0,
                 mec="white", mew=0.9, zorder=3, label=f"mask {frac*100:g}%")
    # A carries the legend, so no end-of-line labels here: the 2.5% and 5% series stop
    # mid-plot and their tags landed on top of the other two lines, which is the exact
    # confusion this panel exists to avoid. B has no legend and gets the end labels
    # instead, where the four lines have separated and there is room for them.
    axA.set_ylabel(f"property gained\n(Δ{args.property}, α={args.alpha:g})",
                   color=INK, fontsize=10)
    axA.set_title(f"A  Both knobs act only through coverage — four lines, one curve"
                  f"   (R²={r2:.3f}, n={len(pts)} cells)",
                  color=INK, fontsize=11, loc="left")
    axA.legend(frameon=False, fontsize=9, labelcolor=INK2, ncols=4, loc="upper left",
               title="each line holds the mask fraction and turns the rounds knob",
               title_fontsize=8.5, alignment="left")
    axA.get_legend().get_title().set_color(INK2)
    axA.tick_params(labelbottom=False)

    # --- B: foldability does not, above ~40% ---------------------------------
    fol = [c for c in cells if c["plddt"] is not None]
    xs2 = [c["cover"] * 100 for c in fol]
    ys2 = [c["plddt"] for c in fol]
    _, _, r2b = fit(xs2, ys2)
    if nat_plddt:
        axB.axhline(nat_plddt, color=INK2, lw=1.1, ls="--", zorder=2)
        axB.text(99, nat_plddt + 0.5, f"natural starts ({nat_plddt:.1f})",
                 color=INK2, fontsize=8.5, ha="right", va="bottom")
    # The decoding-only floor, as ONE aggregate curve rather than four more series:
    # the naive arm at alpha=0, which is what this panel used to plot. It is kept
    # because the distance down to the colored lines is the part of the cost that
    # belongs to the steering rather than to the loop -- and because the old version
    # of this figure silently showed this curve under a gain measured at alpha=5.
    ns = sorted((c for c in cells if c.get("plddt_nosteer") is not None),
                key=lambda c: c["cover"])
    if ns:
        axB.plot([c["cover"] * 100 for c in ns], [c["plddt_nosteer"] for c in ns],
                 color="#a9a8a4", lw=1.4, ls=":", marker="", zorder=2)
        mid = ns[len(ns) // 2]
        axB.annotate("no steering (α=0, naive):\nthe decoding loop's own cost",
                     (mid["cover"] * 100, mid["plddt_nosteer"]),
                     textcoords="offset points", xytext=(4, 12),
                     color="#86857f", fontsize=8)
    # pLDDT RISES again past ~85% coverage, and that must not be read as a recovery.
    # The two cells that do it (10x20%, 30x10%) are also the two whose composition has
    # moved furthest from natural -- 52.9 and 56.2pp against a 39-44pp band for every
    # other cell -- while the degeneracy gate still passes them (junk 2.1-2.9%). That
    # is the documented failure mode: whether a confidence metric catches junk depends
    # on whether that junk happens to be foldable, so a rising pLDDT on wrecked
    # composition is evidence about the metric, not about the protein. Flagged rather
    # than dropped, because dropping it would hide the very pattern worth seeing.
    comps = sorted(c["comp"] for c in fol if c.get("comp") is not None)
    FLAG_MARGIN = 6.0
    comp_cut = (comps[len(comps) // 2] + FLAG_MARGIN) if comps else None
    flagged = [c for c in fol if comp_cut and (c.get("comp") or 0) > comp_cut]
    for frac in sorted(MASK_COLORS):
        sel = series(fol, frac, "cover", "plddt")
        axB.plot([c["cover"] * 100 for c in sel], [c["plddt"] for c in sel],
                 color=MASK_COLORS[frac], lw=1.8, marker="o", ms=5.0,
                 mec="white", mew=0.9, zorder=3)
    if flagged:
        axB.scatter([c["cover"] * 100 for c in flagged], [c["plddt"] for c in flagged],
                    s=200, facecolors="none", edgecolors="#c0392b", lw=1.8, zorder=5)
        lo = min(flagged, key=lambda c: c["cover"])
        axB.annotate("composition wrecked (>%.0fpp from natural)\n"
                     "pLDDT rises on JUNK the gate still passes — not a recovery"
                     % comp_cut,
                     (lo["cover"] * 100, lo["plddt"]),
                     textcoords="offset points", xytext=(-14, 20),
                     color="#c0392b", fontsize=8.5, ha="right", fontweight="bold")
        print("  flagged (composition > %.1fpp): %s"
              % (comp_cut, ", ".join(f"{label(c)} comp={c['comp']:.1f} "
                                     f"pLDDT={c['plddt']:.1f}" for c in flagged)))
        if sel:
            end = sel[-1]
            axB.annotate(f"{frac*100:g}%", (end["cover"] * 100, end["plddt"]),
                         textcoords="offset points", xytext=(6, -1),
                         color=MASK_COLORS[frac], fontsize=8.5, fontweight="bold")
    # Draw the open question instead of smoothing it: bracket the cells that share a
    # coverage but disagree on pLDDT. These are the pairs the paired test could not
    # resolve (p 0.05-0.14), so they are marked as a question, not a finding.
    for lo, hi in ((0.38, 0.42), (0.63, 0.68)):
        grp = [c for c in fol if lo <= c["cover"] <= hi]
        if len(grp) < 2:
            continue
        x = sum(c["cover"] for c in grp) / len(grp) * 100
        ymin = min(c["plddt"] for c in grp)
        ymax = max(c["plddt"] for c in grp)
        axB.annotate("", xy=(x, ymin), xytext=(x, ymax),
                     arrowprops=dict(arrowstyle="<->", color=INK2, lw=1.0))
        axB.text(x + 1.5, (ymin + ymax) / 2, f"{ymax-ymin:.1f} pLDDT\nat equal coverage",
                 color=INK2, fontsize=8, va="center")
    axB.set_xlabel("coverage: distinct residues rewritten at least once (%)",
                   color=INK, fontsize=10)
    axB.set_ylabel(f"foldability\n(clean pLDDT, corrected, α={args.alpha:g})",
                   color=INK, fontsize=10)
    axB.set_title(f"B  ...and this is what it costs, at the SAME α as panel A "
                  f"  (R²={r2b:.3f}, n={len(fol)})",
                  color=INK, fontsize=11, loc="left")

    fig.suptitle(f"The decoding-loop grid in one variable: {len(cells)} "
                 "(rounds × mask) cells, coverage as the common axis\n"
                 f"read vertically at one coverage: what that edit budget buys (top) "
                 f"and what it costs (bottom), both at α={args.alpha:g}, corrected",
                 color=INK, fontsize=12, x=0.012, ha="left", y=1.005)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    print(f"wrote {out}  ({len(pts)} cells on A, {len(fol)} folded on B)")


if __name__ == "__main__":
    main()
