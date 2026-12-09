#!/usr/bin/env python
"""SS5.2's dominance plane for the 8M/1B/no-replacement cells.

`plot_so3_dominance.py`'s plane on the 5.2 data, with the two things it lacked.

IT WRITES A DIFFERENT FILE. plot_so3_dominance.py's own default output is
docs/figures/so3_dominance_5.2.png, and an earlier cut of this script defaulted to the
same path and overwrote it -- the 29-cell figure, silently, with a 4-point one. This one
is so3_dominance_budgets_8m1b_norep.png. The two are not substitutes: that figure is the
rounds x mask rectangle at the 500M prior, this is the four no-replacement budgets at
1B.

  - each arm is a CURVE over the edit budgets, not loose points, so the shape of the
    trade-off is visible rather than inferred by eye;
  - each curve carries a shaded REGION, its 95% bootstrap interval on foldability, so a
    1-2 pLDDT gap is not read as real;
  - and the arrows stay. One per budget, from that budget's naive arm to its corrected
    arm. The arms share the cell's starting proteins, budget and alpha, so the only
    difference between the ends of an arrow is whether `glp_correct` ran. An arrow
    pointing up-and-right is a budget where the extra property cost no foldability.

Bands are interpolated along the curve's CUMULATIVE ARC LENGTH, not over x, because
consecutive budgets can differ in property by almost nothing while foldability falls
several pLDDT -- over x that is a step, and the band becomes a wall.

Marker size is how much of the protein the budget rewrites, which is the quantity the
labels name and the one that makes the 10% cell what it is.

PRINTED, NOT DRAWN: the paired corrected-minus-naive intervals over the matched starts.
Pairing cancels the between-protein variance, so those resolve things these per-arm
bands do not -- overlap here is not evidence of no difference. Neither covers
generation-seed variance (SS62: up to 2.9 pLDDT in one cell); only a replicate does.

Usage:
  GLP_RUNS_ROOT=/path/to/runs python3 scripts/plot_so3_dominance_5_2.py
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

#: (label, mask token, coverage measured from the runs' own sites_coverage column).
CELLS = [("1%", "m01", 9.3), ("2.5%", "m025", 25.3),
         ("5%", "m05", 49.5), ("10%", "m10", 99.0)]
LEAF = ("steering_diffmean_hydro_mwin_random_gravy_r10_{m}_n20_norep"
        "_8m1b_prior1b{suffix}")


def cell(run_dir: Path, n_boot: int, seed: int):
    """Per-arm (property, pLDDT) means with the arms' foldability CIs, plus the paired
    difference, for one budget. None if the cell is not on disk or barely folded.

    One resample of the (start, direction) pairs per draw, applied to BOTH arms, so the
    two bands move together under a draw and the paired difference is taken on the same
    index. `down` property gains are flipped to positive, or a cell's two directions
    cancel and every point lands near zero.
    """
    rows = load_cell(run_dir)
    if not rows:
        return None
    alphas = sorted({float(r["alpha"]) for r in rows})
    top, zero = alphas[-1], alphas[0]
    # STEERING-ATTRIBUTABLE, not the raw gap. The correction moves the property on its
    # own at alpha=0 (+1.15 dGRAVY in the canonical run), so a corrected-minus-naive
    # difference taken on raw deltas credits the steering with the operator's drift.
    # Each arm is differenced against ITS OWN alpha=0 row for the same start and
    # direction, which is what `attributable` does and what the project reports.
    base: dict = {}
    for r in rows:
        if float(r["alpha"]) == zero:
            base[(r["init_sequence_id"], r["direction"],
                  truthy(r["corrected"]))] = float(r["delta_gravy"])
    per: dict = {}
    for r in rows:
        if float(r["alpha"]) != top or not r["_plddt"]:
            continue
        arm = truthy(r["corrected"])
        b = base.get((r["init_sequence_id"], r["direction"], arm))
        if b is None:
            continue
        sign = 1.0 if r["direction"] == "up" else -1.0
        per.setdefault((r["init_sequence_id"], r["direction"]), {})[arm] = (
            sign * (float(r["delta_gravy"]) - b), float(r["_plddt"]))
    both = [v for v in per.values() if True in v and False in v]
    if len(both) < 8:
        return None
    a = np.array([[v[False][0], v[False][1], v[True][0], v[True][1]] for v in both])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n_boot, len(a)))
    draws = a[idx].mean(axis=1)
    m = a.mean(axis=0)
    return dict(naive=(m[0], m[1]), corr=(m[2], m[3]),
                naive_ci=np.percentile(draws[:, 1], [2.5, 97.5]),
                corr_ci=np.percentile(draws[:, 3], [2.5, 97.5]),
                dprop=m[2] - m[0], dfold=m[3] - m[1],
                dprop_ci=np.percentile(draws[:, 2] - draws[:, 0], [2.5, 97.5]),
                dfold_ci=np.percentile(draws[:, 3] - draws[:, 1], [2.5, 97.5]),
                n=len(a))


def band(ax, pts, los, his, col) -> None:
    """Shade an arm's foldability interval along its own path."""
    if len(pts) < 2:
        return
    bx = np.array([p[0] for p in pts])
    mid = np.array([p[1] for p in pts])
    sx = (bx - bx.min()) / max(np.ptp(bx), 1e-9)
    sy = (mid - mid.min()) / max(np.ptp(mid), 1e-9)
    t = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(sx), np.diff(sy)))])
    tt = np.linspace(t[0], t[-1], 400)
    fx, flo, fhi = (np.interp(tt, t, v) for v in (bx, np.array(los), np.array(his)))
    ax.fill_between(fx, flo, fhi, color=col, alpha=0.13, lw=0, zorder=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None,
                    help="steer root; default $GLP_RUNS_ROOT/esm8m_1b_stream_d24_steer")
    ap.add_argument("--suffix", default="", help="run-dir suffix, e.g. _s1 for the "
                                                 "seed replicate")
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(args.root or (Path(os.environ.get("GLP_RUNS_ROOT", "runs"))
                              / "esm8m_1b_stream_d24_steer"))
    pts = []
    for label, m, cov in CELLS:
        c = cell(root / LEAF.format(m=m, suffix=args.suffix), args.n_boot, args.seed)
        if c is None:
            print(f"{label}: no usable rows -- skipped", file=sys.stderr)
            continue
        pts.append((label, cov, c))
        print(f"{label:>5} (cov {cov:4.1f}%, n={c['n']}): "
              f"naive {c['naive'][0]:+.3f}/{c['naive'][1]:.1f}  "
              f"corr {c['corr'][0]:+.3f}/{c['corr'][1]:.1f}  | paired "
              f"dProp {c['dprop']:+.3f} [{c['dprop_ci'][0]:+.3f}, {c['dprop_ci'][1]:+.3f}]"
              f"  dpLDDT {c['dfold']:+6.2f} "
              f"[{c['dfold_ci'][0]:+6.2f}, {c['dfold_ci'][1]:+6.2f}]")
    if not pts:
        raise SystemExit("no cells on disk")

    style.apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 5.0), facecolor=style.SURFACE)
    ax.set_facecolor(style.SURFACE)
    ax.grid(True, color=style.GRID, lw=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(style.GRID)
    ax.tick_params(colors=style.MUTED, labelsize=9)

    nc, cc = style.steering_arm_color(False), style.steering_arm_color(True)
    for key, cik, col, ls, mk in (("naive", "naive_ci", nc, (0, (4, 3)), "D"),
                                  ("corr", "corr_ci", cc, "-", "o")):
        arm = sorted(((p[2][key][0], p[2][key][1], p[2][cik], p[1]) for p in pts))
        band(ax, [(a[0], a[1]) for a in arm], [a[2][0] for a in arm],
             [a[2][1] for a in arm], col)
        ax.plot([a[0] for a in arm], [a[1] for a in arm], color=col, lw=1.9, ls=ls,
                zorder=3)
        ax.scatter([a[0] for a in arm], [a[1] for a in arm],
                   s=[40 + 1.4 * a[3] for a in arm], color=col, marker=mk,
                   edgecolor=style.SURFACE, linewidth=1.2, zorder=5)

    gspan = max(p[2]["corr"][0] for p in pts) - min(p[2]["naive"][0] for p in pts)
    fspan = (max(p[2]["corr"][1] for p in pts)
             - min(min(p[2]["corr"][1], p[2]["naive"][1]) for p in pts))
    for _label, _cov, c in pts:
        ax.annotate("", xy=c["corr"], xytext=c["naive"],
                    arrowprops=dict(arrowstyle="-|>", color=style.MUTED, lw=1.1,
                                    alpha=0.6, shrinkA=6, shrinkB=6), zorder=4)
    # Label on the side AWAY from the arrow's tail, so it never lands on the naive
    # marker it points from -- which is what the 5% label did when the side was chosen
    # from the x position alone.
    for label, cov, c in pts:
        dx = c["corr"][0] - c["naive"][0]
        dy = c["corr"][1] - c["naive"][1]
        norm = max((dx / max(gspan, 1e-9)) ** 2 + (dy / max(fspan, 1e-9)) ** 2, 1e-12)
        ux = (dx / max(gspan, 1e-9)) / norm ** 0.5
        uy = (dy / max(fspan, 1e-9)) / norm ** 0.5
        ax.annotate(f"{label}  ({cov:.0f}% rewritten)", c["corr"],
                    xytext=(13 * ux, 13 * uy + 4), textcoords="offset points",
                    ha="left" if ux >= 0 else "right",
                    va="bottom" if uy >= 0 else "top",
                    color=style.SECONDARY, fontsize=8.5)

    ax.set_xlabel("property gained (steering-attributable $\\Delta$GRAVY)",
                  color=style.INK, fontsize=10)
    ax.set_ylabel("foldability (mean pLDDT, clean rows)", color=style.INK, fontsize=10)
    fig.legend(handles=[Line2D([], [], color=nc, marker="D", ms=6, lw=1.9,
                               ls=(0, (4, 3)), label="naive"),
                        Line2D([], [], color=cc, marker="o", ms=6.5, lw=1.9,
                               label="with the GLP correction"),
                        Line2D([], [], color=style.MUTED, lw=1.1,
                               label="one budget, paired; size = fraction rewritten")],
               loc="lower center", bbox_to_anchor=(0.5, -0.004), ncol=3, frameon=False,
               fontsize=8.5, columnspacing=1.4, labelcolor=style.INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out = Path(args.out or f"docs/figures/so3_dominance_budgets_8m1b_norep{args.suffix}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, facecolor=style.SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
