#!/usr/bin/env python
"""`rounds_mask_grid` panel A for the 8M/1B/no-replacement cells: divergence vs mask %.

Panel A of rounds_mask_grid.png puts steering-attributable up-down DIVERGENCE on y and
ROUNDS on x, at a fixed 10% mask. That x axis cannot be drawn here: at the 1B prior,
without replacement, only r10 was run. What varies is the mask fraction, so that is the
x axis -- the same quantity, over the budget axis this family actually has.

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
  GLP_RUNS_ROOT=/path/to/runs python3 scripts/plot_mask_grid_8m1b_norep.py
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
    cov = [float(r["sites_coverage"]) for r in rows if r.get("sites_coverage")]
    c = sum(cov) / len(cov) if cov else float("nan")
    return out, (c * 100 if c <= 1.01 else c), len(a)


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
    fig, axes = plt.subplots(1, len(PROPS), figsize=(4.4 * len(PROPS), 3.9),
                             facecolor=style.SURFACE)
    nc, cc = style.steering_arm_color(False), style.steering_arm_color(True)

    for ax, (plabel, tok, dcol, unit) in zip(np.atleast_1d(axes), PROPS):
        series = {False: [], True: []}
        print(f"\n== {plabel} ==")
        for pct, m in MASKS:
            d = root / LEAF.format(tok=tok, contrast=CONTRAST[tok], m=m,
                                   suffix=args.suffix)
            got = divergence(d, dcol, args.n_boot, args.seed)
            if got is None:
                print(f"  {pct:>5}%: not on disk", file=sys.stderr)
                continue
            vals, cov, n = got
            for arm in (False, True):
                series[arm].append((pct, *vals[arm]))
            print(f"  {pct:>5}% (cov {cov:4.1f}%, n={n}): "
                  f"naive {vals[False][0]:+7.3f} "
                  f"[{vals[False][1][0]:+7.3f}, {vals[False][1][1]:+7.3f}] | "
                  f"corr {vals[True][0]:+7.3f} "
                  f"[{vals[True][1][0]:+7.3f}, {vals[True][1][1]:+7.3f}]")

        ax.set_facecolor(style.SURFACE)
        ax.grid(True, color=style.GRID, lw=0.7, alpha=0.85)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(style.GRID)
        ax.tick_params(colors=style.MUTED, labelsize=9)
        ax.axhline(0, color=style.BASELINE, lw=1.0, zorder=1)
        for arm, col, ls, mk in ((False, nc, (0, (4, 3)), "D"), (True, cc, "-", "o")):
            s = sorted(series[arm])
            if not s:
                continue
            x = [v[0] for v in s]
            ax.fill_between(x, [v[2][0] for v in s], [v[2][1] for v in s],
                            color=col, alpha=0.14, lw=0, zorder=2)
            ax.plot(x, [v[1] for v in s], color=col, lw=1.9, ls=ls, marker=mk, ms=5.5,
                    mec=style.SURFACE, mew=1.0, zorder=4)
        ax.set_xscale("log")
        ax.set_xticks([p for p, _ in MASKS])
        ax.set_xticklabels([f"{p:g}%" for p, _ in MASKS])
        ax.minorticks_off()
        ax.set_title(plabel, color=style.INK, fontsize=10.5, pad=6)
        ax.set_xlabel("mask per round (10 rounds, no replacement)", color=style.INK,
                      fontsize=9.5)
        ax.set_ylabel(f"divergence, up $-$ down ({unit})", color=style.INK, fontsize=9.5)

    fig.legend(handles=[Line2D([], [], color=nc, ls=(0, (4, 3)), lw=1.9, marker="D",
                               ms=5.5, label="naive"),
                        Line2D([], [], color=cc, lw=1.9, marker="o", ms=5.5,
                               label="with the GLP correction")],
               loc="lower center", bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=False,
               fontsize=9, labelcolor=style.INK)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    out = Path(args.out or f"docs/figures/mask_grid_8m1b_norep{args.suffix}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, facecolor=style.SURFACE)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
