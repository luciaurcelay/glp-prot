#!/usr/bin/env python
"""`rounds_mask_grid` for the 8M/1B/no-replacement cells: what it buys and what it costs.

rounds_mask_grid.png is three panels: divergence vs ROUNDS, foldability vs rounds, and
foldability re-plotted against COVERAGE, which is what actually varies. Two of those
three do not exist here and one of them cannot:

  - the rounds axis is gone. At the 1B prior, without replacement, only r10 was run.
    The budget that varies is the mask fraction.
  - and WITHOUT REPLACEMENT AT A FIXED ROUND COUNT, COVERAGE IS 10 x THE MASK FRACTION
    EXACTLY. Each round takes fresh sites, so the two axes are the same axis up to a
    constant, and a "vs rounds" panel beside a "vs coverage" panel would be one plot
    drawn twice with relabelled ticks. That degeneracy is a property of the schedule:
    with replacement coverage is 1-(1-f)^R and the two do come apart.

So: one x axis, the MEASURED coverage, and the two rows rounds_mask_grid keeps apart --
what the budget buys (steering-attributable divergence) and what it costs (clean
pLDDT) -- over the three properties.

DIVERGENCE, not per-direction gain, because that is what SS5.1 reports: within one arm,
mean(delta up) - mean(delta down), each direction first differenced against THAT ARM's
own alpha=0 row for the same start. The correction moves the property on its own at
alpha=0, so a gain not differenced that way credits the steering with the operator's
drift.

Three panels, one per property, because all three ran in this family. They have
different units and must not share a y axis; divergence in pool-SD units would make
them comparable but is a different figure.

x is the LAUNCHED mask fraction per round. Without replacement each round takes fresh
sites, so over 10 rounds these rewrite a measured 9.3 / 25.3 / 49.5 / 99.0% of the
protein -- printed per cell, and the reason the last point is a whole-sequence rewrite
rather than a tenth of one.

Bands are 95% bootstrap intervals over the starting proteins, resampled once per draw
and applied to both directions, so up and down move together inside a draw as they do
in the divergence itself.

Usage:
  GLP_RUNS_ROOT=/path/to/runs python3 scripts/plots/plot_mask_grid_8m1b_norep.py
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

from analyze_rounds_mask_grid import load_cell, truthy  # noqa: E402
from glp_plm.experiments import style  # noqa: E402

#: (mask % per round, run-dir token).
MASKS = [(1.0, "m01"), (2.5, "m025"), (5.0, "m05"), (10.0, "m10")]
#: (column label, run-dir property token, delta column, axis unit).
PROPS = [("hydrophobicity", "hydro", "delta_gravy", "$\\Delta$GRAVY"),
         ("charge", "charge", "delta_charge", "$\\Delta$ charge per residue"),
         ("instability", "instability", "delta_instability",
          "$\\Delta$ Guruprasad index")]
LEAF = ("steering_diffmean_{tok}_mwin_random_{contrast}_r10_{m}_n20_norep"
        "_8m1b_prior1b{suffix}")
CONTRAST = {"hydro": "gravy", "charge": "charge", "instability": "instability"}


def divergence(run_dir: Path, dcol: str, n_boot: int, seed: int):
    """{arm: (divergence, (lo, hi))} and the cell's measured coverage, or None.

    Per arm: mean over starts of (up delta - its own alpha=0 up delta) minus the same
    for down. One resample of the starts per draw, shared by both arms and both
    directions.
    """
    rows = load_cell(run_dir)
    if not rows:
        return None
    alphas = sorted({float(r["alpha"]) for r in rows})
    top, zero = alphas[-1], alphas[0]
    base, cur = {}, {}
    for r in rows:
        key = (r["init_sequence_id"], r["direction"], truthy(r["corrected"]))
        a = float(r["alpha"])
        if a == zero:
            base[key] = float(r[dcol])
        elif a == top:
            cur[key] = float(r[dcol])
    starts = sorted({k[0] for k in cur})
    rowsarr = []
    for s in starts:
        vals = []
        ok = True
        for arm in (False, True):
            for d in ("up", "down"):
                k = (s, d, arm)
                if k not in cur or k not in base:
                    ok = False
                    break
                vals.append(cur[k] - base[k])
            if not ok:
                break
        if ok:
            rowsarr.append(vals)          # [n_up, n_down, c_up, c_down]
    if len(rowsarr) < 8:
        return None
    a = np.array(rowsarr)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n_boot, len(a)))
    dm = a[idx].mean(axis=1)
    out = {}
    for arm, (iu, idn) in ((False, (0, 1)), (True, (2, 3))):
        m = a[:, iu].mean() - a[:, idn].mean()
        dr = dm[:, iu] - dm[:, idn]
        out[arm] = (m, tuple(np.percentile(dr, [2.5, 97.5])))
    # Foldability at the same cell and the same top alpha: mean clean pLDDT per arm,
    # over BOTH directions, on its own resample. It is a different row count from the
    # divergence -- a row needs only its own pLDDT, not its alpha=0 partner -- so it
    # cannot ride the array above.
    fold = {}
    for a_ in (zero, top):
        for arm in (False, True):
            v = np.array([float(r["_plddt"]) for r in rows
                          if float(r["alpha"]) == a_ and truthy(r["corrected"]) is arm
                          and r["_plddt"]])
            if len(v) < 8:
                return None
            fi = rng.integers(0, len(v), (n_boot, len(v)))
            fold[(a_ == top, arm)] = (v.mean(),
                                      tuple(np.percentile(v[fi].mean(axis=1),
                                                          [2.5, 97.5])))
    cov = [float(r["sites_coverage"]) for r in rows if r.get("sites_coverage")]
    c = sum(cov) / len(cov) if cov else float("nan")
    return out, fold, (c * 100 if c <= 1.01 else c), len(a)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None)
    ap.add_argument("--suffix", default="", help="run-dir suffix, e.g. _s1")
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(args.root or (Path(os.environ.get("GLP_RUNS_ROOT", "runs"))
                              / "esm8m_1b_stream_d24_steer"))
    style.apply_style()
    fig, axes = plt.subplots(2, len(PROPS), figsize=(4.4 * len(PROPS), 7.0),
                             facecolor=style.SURFACE)
    nc, cc = style.steering_arm_color(False), style.steering_arm_color(True)

    def dress(ax):
        ax.set_facecolor(style.SURFACE)
        ax.grid(True, color=style.GRID, lw=0.7, alpha=0.85)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(style.GRID)
        ax.tick_params(colors=style.MUTED, labelsize=9)

    for col, (plabel, tok, dcol, unit) in enumerate(PROPS):
        div = {False: [], True: []}
        fol = {(False, False): [], (False, True): [],
               (True, False): [], (True, True): []}
        print(f"\n== {plabel} ==")
        for pct, m in MASKS:
            d = root / LEAF.format(tok=tok, contrast=CONTRAST[tok], m=m,
                                   suffix=args.suffix)
            got = divergence(d, dcol, args.n_boot, args.seed)
            if got is None:
                print(f"  {pct:>5}%: not on disk", file=sys.stderr)
                continue
            vals, fold, cov, n = got
            for arm in (False, True):
                div[arm].append((pct, *vals[arm]))
            for k, v in fold.items():
                fol[k].append((cov, *v))
            print(f"  {pct:>5}% (cov {cov:4.1f}%, n={n}): divergence naive "
                  f"{vals[False][0]:+7.3f} [{vals[False][1][0]:+7.3f}, "
                  f"{vals[False][1][1]:+7.3f}] | corr {vals[True][0]:+7.3f} "
                  f"[{vals[True][1][0]:+7.3f}, {vals[True][1][1]:+7.3f}]  ||  "
                  f"pLDDT a0 {fold[(False, False)][0]:5.1f}/"
                  f"{fold[(False, True)][0]:5.1f}  "
                  f"atop {fold[(True, False)][0]:5.1f}/{fold[(True, True)][0]:5.1f}")

        # --- row 1: what the budget BUYS, over the launched mask fraction ---
        ax = axes[0][col]
        dress(ax)
        ax.axhline(0, color=style.BASELINE, lw=1.0, zorder=1)
        for arm, c_, ls, mk in ((False, nc, (0, (4, 3)), "D"), (True, cc, "-", "o")):
            v = sorted(div[arm])
            if not v:
                continue
            x = [p[0] for p in v]
            ax.fill_between(x, [p[2][0] for p in v], [p[2][1] for p in v],
                            color=c_, alpha=0.14, lw=0, zorder=2)
            ax.plot(x, [p[1] for p in v], color=c_, lw=1.9, ls=ls, marker=mk, ms=5.5,
                    mec=style.SURFACE, mew=1.0, zorder=4)
        ax.set_xscale("log")
        ax.set_xticks([p for p, _ in MASKS])
        ax.set_xticklabels([f"{p:g}%" for p, _ in MASKS])
        ax.minorticks_off()
        ax.set_title(plabel, color=style.INK, fontsize=10.5, pad=6)
        ax.set_xlabel("mask per round (10 rounds)", color=style.INK, fontsize=9.5)
        ax.set_ylabel(f"divergence, up $-$ down ({unit})", color=style.INK,
                      fontsize=9.5)

        # --- row 2: what it COSTS, over coverage ---
        ax = axes[1][col]
        dress(ax)
        for (steer, arm), c_, ls, mk, a_ in (
                ((False, False), nc, (0, (1, 2)), "s", 0.55),
                ((False, True), cc, (0, (1, 2)), "s", 0.55),
                ((True, False), nc, (0, (4, 3)), "D", 1.0),
                ((True, True), cc, "-", "o", 1.0)):
            v = sorted(fol[(steer, arm)])
            if not v:
                continue
            x = [p[0] for p in v]
            if steer:
                ax.fill_between(x, [p[2][0] for p in v], [p[2][1] for p in v],
                                color=c_, alpha=0.13, lw=0, zorder=2)
            ax.plot(x, [p[1] for p in v], color=c_, lw=1.7, ls=ls, marker=mk, ms=5.0,
                    alpha=a_, mec=style.SURFACE, mew=1.0, zorder=4)
        ax.set_xlabel("coverage: distinct residues rewritten (%)", color=style.INK,
                      fontsize=9.5)
        ax.set_ylabel("clean pLDDT", color=style.INK, fontsize=9.5)

    fig.legend(handles=[Line2D([], [], color=nc, ls=(0, (4, 3)), lw=1.9, marker="D",
                               ms=5.5, label="naive"),
                        Line2D([], [], color=cc, lw=1.9, marker="o", ms=5.5,
                               label="with the GLP correction"),
                        Line2D([], [], color=style.MUTED, ls=(0, (1, 2)), lw=1.7,
                               marker="s", ms=5.0,
                               label=r"faint, dotted: the same arm at $\alpha{=}0$ "
                                     "-- the decoding loop's own cost, no steering")],
               loc="lower center", bbox_to_anchor=(0.5, -0.005), ncol=3, frameon=False,
               fontsize=8.5, columnspacing=1.6, labelcolor=style.INK)
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    out = Path(args.out or f"docs/figures/mask_grid_8m1b_norep{args.suffix}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, facecolor=style.SURFACE)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
