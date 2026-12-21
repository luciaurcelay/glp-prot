#!/usr/bin/env python
"""Edit saving, on BOTH 1B grids at once, with the foldability it does and does not buy.

`plot_so3_edit_saving.py` asks this on the four-cell mask sweep alone. This adds the
R x T campaign's nine cells, so each arm's curve rests on up to thirteen budgets instead
of four, and -- the reason it exists -- it DECOMPOSES the matched-property result, which
the two-panel version leaves the reader to do by eye and which reads as a contradiction
until it is written out:

    net at matched property  =  what the spared rewriting is worth  +  what the arm costs
                                (move left along the naive curve)     (vertical gap at the
                                                                       smaller budget)

Both terms are real and they have opposite signs. The correction reaches a property target
at a fraction of the rewriting, which is worth pLDDT because foldability falls with the
budget; and at ANY fixed budget the corrected arm sits at or slightly below the naive one.
"We rewrite less yet lose foldability" is the second term read without the first.

THE X AXIS IS EDITS, NOT COVERAGE, and the two families can therefore share it: the same
R x T buys the same foldability under either masking schedule while rewriting very
different fractions of the protein (so4_budget_law.png, panel B). Coverage is printed per
cell, never plotted here.

SATURATED CELLS ARE SHOWN BUT NOT INTERPOLATED THROUGH. Where coverage reaches ~90-100%
the corrected arm's pLDDT turns back UP on amino-acid composition rather than on folding
(SS13 finding 3, and the 16x8 cell where the two arms separate by 8 pLDDT with the sign
depending on alpha). Reading a target off a non-monotone curve is meaningless, so those
cells are drawn hollow and excluded from every read-off; `--max-coverage` controls where
that line sits.

Usage:
  GLP_RUNS_ROOT=/path/to/runs python3 scripts/plots/plot_edit_saving_rxt.py
"""
from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
from pathlib import Path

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
ARMC = {False: NAIVE, True: CORR}
PROPS = ("gravy", "charge", "instability")
TAG = {"gravy": "hydro", "charge": "charge", "instability": "instability"}
PLAB = {"gravy": "hydrophobicity ($\\Delta$GRAVY)",
        "charge": "charge ($\\Delta$ per residue)",
        "instability": "instability ($\\Delta$ index)"}
ROOT8 = "esm8m_1b_stream_d24_steer"
#: The two families, both 8M / 1B prior / without replacement / --mask-selection random.
MASK_SWEEP = [("1%", "m01"), ("2.5%", "m025"), ("5%", "m05"), ("10%", "m10")]
RXT = [(r, t) for r in (4, 8, 16) for t in (2, 4, 8)]


def cell_dirs(runs_root: Path, prop: str):
    root = runs_root / ROOT8
    out = []
    for lab, m in MASK_SWEEP:
        out.append((f"r10x{lab}", root / f"steering_diffmean_{TAG[prop]}_mwin_random_"
                                         f"{prop}_r10_{m}_n20_norep_8m1b_prior1b"))
    for (r, t) in RXT:
        out.append((f"r{r}xT{t}", root / f"steering_diffmean_{TAG[prop]}_hre_random_"
                                         f"{prop}_r{r}_t{t}_n20_me8m1b_norep"))
    return out


def load(runs_root: Path, prop: str, alpha: float):
    """[{label, edits, coverage, gain[arm], plddt[arm]}] over both families."""
    rows = []
    for label, d in cell_dirs(runs_root, prop):
        if not d.is_dir():
            print(f"  ! missing {d.name}", file=sys.stderr)
            continue
        gen = d / f"expB_diffmean_{prop}.csv"
        if not gen.exists():
            continue
        raw = list(csv.DictReader(gen.open()))
        # MEASURED edits and coverage, from the run's own columns -- never R x T as a
        # nominal product, because the loop rounds the per-round site count and the
        # no-replacement schedule stops once the pool is exhausted.
        edits = statistics.fmean([float(r["sites_edits"]) for r in raw if r.get("sites_edits")])
        cov = statistics.fmean([float(r["sites_coverage"]) for r in raw if r.get("sites_coverage")])
        s = summarise(d, f"delta_{prop}")
        if not s.get("n_folded"):
            continue
        rec = {"label": label, "edits": edits, "coverage": cov, "gain": {}, "plddt": {}}
        for arm in (False, True):
            rec["gain"][arm] = s["eff"].get((alpha, arm))
            f = s["fold_arm"].get((arm, alpha))
            rec["plddt"][arm] = f["plddt"] if f else None
        if all(rec["gain"][a] is not None and rec["plddt"][a] is not None
               for a in (False, True)):
            rows.append(rec)
    rows.sort(key=lambda r: r["edits"])
    return rows


def curve(rows, arm, key, max_cov):
    """(x, y) over the usable cells, averaging cells that share an edit count."""
    agg = {}
    for r in rows:
        if r["coverage"] > max_cov:
            continue
        agg.setdefault(round(r["edits"], 1), []).append(r[key][arm])
    xs = sorted(agg)
    return np.array(xs), np.array([statistics.fmean(agg[x]) for x in xs])


def invert(x, y, target):
    """Smallest x where the curve reaches `target`, by linear interpolation. None if it
    never does -- a target outside an arm's measured range is not extrapolated."""
    for i in range(1, len(x)):
        if (y[i - 1] - target) * (y[i] - target) <= 0 and y[i] != y[i - 1]:
            f = (target - y[i - 1]) / (y[i] - y[i - 1])
            return float(x[i - 1] + f * (x[i] - x[i - 1]))
    return None


def at(x, y, xq):
    return float(np.interp(xq, x, y)) if xq is not None else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", default=os.environ.get("GLP_RUNS_ROOT", "runs"))
    ap.add_argument("--alpha", type=float, default=5.0)
    ap.add_argument("--max-coverage", type=float, default=0.85,
                    help="cells above this coverage are drawn hollow and never read off")
    ap.add_argument("--out", default="docs/figures/edit_saving_rxt_8m1b.png")
    args = ap.parse_args()

    style.apply_style()
    fig, axes = plt.subplots(3, len(PROPS), figsize=(4.9 * len(PROPS), 10.4),
                             facecolor=style.SURFACE,
                             gridspec_kw={"height_ratios": [1.0, 1.0, 0.62]})

    def dress(ax):
        ax.set_facecolor(style.SURFACE)
        ax.grid(True, color=style.GRID, lw=0.7, alpha=0.85)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(style.GRID)
        ax.tick_params(colors=style.MUTED, labelsize=9)

    for col, prop in enumerate(PROPS):
        print(f"\n=== {prop} (alpha={args.alpha:g}) ===")
        rows = load(Path(args.runs_root), prop, args.alpha)
        if not rows:
            for r in range(3):
                axes[r][col].text(0.5, 0.5, "not on disk", ha="center", va="center",
                                  transform=axes[r][col].transAxes, color=style.MUTED)
            continue
        for r in rows:
            print(f"  {r['label']:>9}: edits {r['edits']:6.1f}  cov {100*r['coverage']:5.1f}%"
                  f"  gain {r['gain'][False]:+7.3f}/{r['gain'][True]:+7.3f}"
                  f"  pLDDT {r['plddt'][False]:5.1f}/{r['plddt'][True]:5.1f}"
                  + ("   [saturated, not read off]" if r["coverage"] > args.max_coverage else ""))

        gx = {a: curve(rows, a, "gain", args.max_coverage) for a in (False, True)}
        fx = {a: curve(rows, a, "plddt", args.max_coverage) for a in (False, True)}
        # The target is what the NAIVE arm reaches at its largest usable budget: the most
        # property the baseline can buy without saturating, which is the only target the
        # comparison can be read at without extrapolating one arm.
        target = float(gx[False][1].max())
        b_n = invert(*gx[False], target)
        b_c = invert(*gx[True], target)

        ax = axes[0][col]
        dress(ax)
        for arm in (False, True):
            ax.plot(*gx[arm], color=ARMC[arm], lw=1.9, zorder=3)
            for r in rows:
                ax.plot([r["edits"]], [r["gain"][arm]], marker="o", ms=5.5,
                        color=ARMC[arm], zorder=4,
                        mfc=style.SURFACE if r["coverage"] > args.max_coverage else ARMC[arm])
        ax.axhline(target, color=style.BASELINE, ls="--", lw=1.2, zorder=1)
        ax.annotate(f"target {target:.3g} = the naive arm's best\nusable budget",
                    xy=(0.03, 0.93), xycoords="axes fraction", va="top", fontsize=7.5,
                    color=style.SECONDARY)
        for b, arm in ((b_n, False), (b_c, True)):
            if b is not None:
                ax.axvline(b, color=ARMC[arm], ls=(0, (2, 3)), lw=1.2, zorder=1)
        ax.set_title(PLAB[prop], color=style.INK, fontsize=10.5, pad=6)
        ax.set_ylabel("property gained (divergence)", color=style.INK, fontsize=9.5)

        ax = axes[1][col]
        dress(ax)
        for arm in (False, True):
            ax.plot(*fx[arm], color=ARMC[arm], lw=1.9, zorder=3)
            for r in rows:
                ax.plot([r["edits"]], [r["plddt"][arm]], marker="o", ms=5.5,
                        color=ARMC[arm], zorder=4,
                        mfc=style.SURFACE if r["coverage"] > args.max_coverage else ARMC[arm])
        pn = at(*fx[False], b_n)
        pc = at(*fx[True], b_c)
        pn_at_bc = at(*fx[False], b_c)
        for b, arm, y in ((b_n, False, pn), (b_c, True, pc)):
            if b is not None:
                ax.axvline(b, color=ARMC[arm], ls=(0, (2, 3)), lw=1.2, zorder=1)
                ax.plot([b], [y], marker="o", ms=9, mfc="none", mew=2.0,
                        color=ARMC[arm], zorder=5)
        ax.set_ylabel("foldability (clean pLDDT)", color=style.INK, fontsize=9.5)
        if col == 0:
            ax.annotate("both read-offs are linear interpolation\nbetween measured budgets",
                        xy=(0.03, 0.06), xycoords="axes fraction", fontsize=7.5,
                        color=style.SECONDARY)
        ax.set_xlabel("rewriting: residue edits per protein (measured)",
                      color=style.INK, fontsize=9.5)

        # --- the decomposition, as its own panel: two terms and their sum
        ax = axes[2][col]
        dress(ax)
        if None in (b_n, b_c, pn, pc, pn_at_bc):
            ax.text(0.5, 0.5, "no bracketing pair at this target", ha="center",
                    va="center", transform=ax.transAxes, color=style.MUTED, fontsize=9)
            ax.set_xticks([])
            continue
        d_budget = pn_at_bc - pn        # moving left along the NAIVE curve
        d_arm = pc - pn_at_bc           # the arm's own gap at the smaller budget
        net = pc - pn
        print(f"  target {target:.3g}: naive needs {b_n:.0f} edits ({pn:.1f} pLDDT), "
              f"corrected {b_c:.0f} ({pc:.1f}) -> saving {b_n / b_c:.2f}x; "
              f"budget term {d_budget:+.1f} + arm term {d_arm:+.1f} = net {net:+.1f}")
        # A read-off is only as good as the curve it is read from. The naive arm barely
        # steers instability (CLAUDE.md: flat on that property), so its gain curve wanders
        # up and down and the budget at which it "reaches" a target is partly noise. Say
        # so on the panel rather than letting a 3.5x saving read like the gravy one.
        gn_x, gn_y = gx[False]
        pre = gn_y[gn_x <= b_n]
        wobbly = len(pre) > 2 and not np.all(np.diff(pre) >= -1e-9)
        if wobbly:
            ax.annotate("naive gain curve is non-monotone below the target:\n"
                        "this saving is a fragile read-off",
                        xy=(0.5, 0.04), xycoords="axes fraction", ha="center",
                        fontsize=7.5, color=style.CRITICAL)
        bars = [("fewer edits\n(naive curve)", d_budget, style.BASELINE),
                ("the arm itself\n(same budget)", d_arm, CORR),
                ("net at matched\nproperty", net, style.PURPLE_DARK)]
        for i, (lab, v, c) in enumerate(bars):
            ax.bar(i, v, color=c, width=0.62, zorder=3)
            ax.annotate(f"{v:+.1f}", xy=(i, v), xytext=(0, 3 if v >= 0 else -11),
                        textcoords="offset points", ha="center", fontsize=9,
                        color=style.INK)
        ax.axhline(0, color=style.SECONDARY, lw=1.0, zorder=2)
        ax.set_xticks(range(len(bars)))
        ax.set_xticklabels([b[0] for b in bars], fontsize=8, color=style.INK)
        ax.set_ylabel("pLDDT", color=style.INK, fontsize=9.5)
        ax.annotate(f"{b_n:.0f} $\\to$ {b_c:.0f} edits  ({b_n / b_c:.1f}$\\times$ less)",
                    xy=(0.5, 0.94), xycoords="axes fraction", ha="center", va="top",
                    fontsize=8.5, color=style.SECONDARY)

    fig.legend(handles=[Line2D([], [], color=NAIVE, lw=2.2, marker="o", ms=5.5,
                               label="naive"),
                        Line2D([], [], color=CORR, lw=2.2, marker="o", ms=5.5,
                               label="with the GLP correction"),
                        Line2D([], [], color=style.MUTED, lw=0, marker="o", ms=6.5,
                               mfc=style.SURFACE, mew=1.6,
                               label="hollow: coverage past the saturation line, "
                                     "shown but never read off"),
                        Line2D([], [], color=style.MUTED, lw=0, marker="o", ms=9,
                               mfc="none", mew=2.0,
                               label="read off at the target (interpolated)")],
               loc="lower center", bbox_to_anchor=(0.5, -0.004), ncol=2, frameon=False,
               fontsize=8.5, labelcolor=style.INK, columnspacing=1.6)
    fig.suptitle("8M, 1B prior, without replacement, $\\alpha=5$ - two families on one "
                 "edit axis: r10 $\\times$ {1, 2.5, 5, 10}% and the nine $R\\times T$ cells",
                 fontsize=9.5, color=style.SECONDARY)
    fig.tight_layout(rect=(0, 0.055, 1, 0.97))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, facecolor=style.SURFACE)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
