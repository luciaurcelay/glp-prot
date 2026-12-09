#!/usr/bin/env python
"""SS5.2's dominance plane for the 8M/1B/no-replacement cells, in difference space.

ONE PANEL. x is how much more property the correction buys at a budget, y is what that
costs in foldability, both as the PAIRED corrected-minus-naive difference: the two arms
of a cell share its starting proteins, its budget and its alpha, so the only thing that
differs is whether `glp_correct` ran. The origin is "the correction changed nothing".

WHY THE DIFFERENCE AND NOT THE PLANE. Drawing each arm's own point and joining them with
an arrow -- what `plot_so3_dominance.py` panel A does -- shows each arm's own spread, and
most of that spread is between-protein variance that CANCELS in the paired difference.
Two overlapping clouds there can be a cleanly resolved difference here. The quadrants are
also only meaningful once the origin means something, and in difference space it does.

THE REGIONS. Right of the vertical line: the correction buys property. Above the
horizontal line: it also buys foldability. Upper right is therefore dominance, the
two-axis bar this project has used since SS41. Lower right is the ordinary trade-off --
more property, less foldability. Left of the line the correction is not even buying
property, and nothing else about that budget matters.

The bars are 95% paired bootstrap intervals over the starting proteins (4000 resamples,
shared across the two axes of a cell so a draw moves both together). They do NOT cover
generation-seed variance, which SS62 measured at up to 2.9 pLDDT for one cell; a
replicate is the only thing that bounds that.

Usage:
  GLP_RUNS_ROOT=/path/to/runs python3 scripts/plot_so3_dominance_5_2.py
"""
from __future__ import annotations

import argparse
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


def paired(run_dir: Path, n_boot: int, seed: int):
    """(dProp, dPLDDT) means and their paired CIs for one cell, or None.

    Paired on (starting protein, direction) and on the TOP alpha: the arms are matched
    there by construction. One resample index per draw, used for both axes, so the
    interval is of the pair and not of two independent quantities.
    """
    rows = load_cell(run_dir)
    if not rows:
        return None
    top = max(float(r["alpha"]) for r in rows)
    per: dict = {}
    for r in rows:
        if float(r["alpha"]) != top or not r["_plddt"]:
            continue
        key = (r["init_sequence_id"], r["direction"])
        # Steering-attributable sign: `down` gains read as negative property, so flip
        # them, or a cell's two directions cancel and every point lands near zero.
        sign = 1.0 if r["direction"] == "up" else -1.0
        per.setdefault(key, {})[truthy(r["corrected"])] = (
            sign * float(r["delta_gravy"]), float(r["_plddt"]))
    both = [v for v in per.values() if True in v and False in v]
    if len(both) < 8:
        return None
    d = np.array([[v[True][0] - v[False][0], v[True][1] - v[False][1]] for v in both])
    rng = np.random.default_rng(seed)
    draws = np.array([d[rng.integers(0, len(d), len(d))].mean(axis=0)
                      for _ in range(n_boot)])
    return d.mean(axis=0), np.percentile(draws, [2.5, 97.5], axis=0), len(d)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None,
                    help="steer root; default $GLP_RUNS_ROOT/esm8m_1b_stream_d24_steer")
    ap.add_argument("--suffix", default="",
                    help="run-dir suffix, e.g. _s1 for the seed replicate")
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import os
    root = Path(args.root or (Path(os.environ.get("GLP_RUNS_ROOT", "runs"))
                              / "esm8m_1b_stream_d24_steer"))
    pts = []
    for label, m, cov in CELLS:
        got = paired(root / LEAF.format(m=m, suffix=args.suffix), args.n_boot, args.seed)
        if got is None:
            print(f"{label}: no usable rows -- skipped", file=sys.stderr)
            continue
        (dx, dy), ci, n = got
        pts.append((label, cov, dx, dy, ci, n))
        print(f"{label:>5} (cov {cov:4.1f}%, n={n}): dProp {dx:+.3f} "
              f"[{ci[0][0]:+.3f}, {ci[1][0]:+.3f}]   dpLDDT {dy:+6.2f} "
              f"[{ci[0][1]:+6.2f}, {ci[1][1]:+6.2f}]")
    if not pts:
        raise SystemExit("no cells on disk")

    style.apply_style()
    fig, ax = plt.subplots(figsize=(6.2, 5.0), facecolor=style.SURFACE)
    ax.set_facecolor(style.SURFACE)

    xs = [p[2] for p in pts] + [c for p in pts for c in (p[4][0][0], p[4][1][0])]
    ys = [p[3] for p in pts] + [c for p in pts for c in (p[4][0][1], p[4][1][1])]
    xpad, ypad = 0.12 * (max(xs) - min(xs) or 1), 0.12 * (max(ys) - min(ys) or 1)
    x0, x1 = min(xs) - xpad, max(xs) + xpad
    y0, y1 = min(ys) - ypad, max(ys) + ypad
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)

    # The regions. Only the two that have names are shaded; the left half is unshaded
    # because a budget where the correction buys no property needs no further verdict.
    ax.axhspan(0, y1, xmin=(0 - x0) / (x1 - x0), facecolor=style.steering_arm_color(True),
               alpha=0.10, lw=0, zorder=0)
    ax.axhspan(y0, 0, xmin=(0 - x0) / (x1 - x0), facecolor=style.BASELINE,
               alpha=0.18, lw=0, zorder=0)
    ax.axhline(0, color=style.SECONDARY, lw=1.0, zorder=1)
    ax.axvline(0, color=style.SECONDARY, lw=1.0, zorder=1)
    ax.annotate("dominates\nmore property, more foldability", (x1, y1),
                xytext=(-8, -8), textcoords="offset points", ha="right", va="top",
                fontsize=8.5, color=style.steering_arm_color(True), linespacing=1.4)
    ax.annotate("trade-off\nmore property, less foldability", (x1, y0),
                xytext=(-8, 8), textcoords="offset points", ha="right", va="bottom",
                fontsize=8.5, color=style.SECONDARY, linespacing=1.4)

    col = style.steering_arm_color(True)
    for label, cov, dx, dy, ci, _n in pts:
        ax.plot([ci[0][0], ci[1][0]], [dy, dy], color=col, lw=1.3, alpha=0.65, zorder=3)
        ax.plot([dx, dx], [ci[0][1], ci[1][1]], color=col, lw=1.3, alpha=0.65, zorder=3)
        ax.scatter([dx], [dy], s=40 + 1.9 * cov, color=col, edgecolor=style.SURFACE,
                   linewidth=1.3, zorder=5)
        ax.annotate(f"{label}  ({cov:.0f}% rewritten)", (dx, dy), xytext=(10, 9),
                    textcoords="offset points", fontsize=9, fontweight="bold", color=col)

    ax.grid(True, color=style.GRID, lw=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(style.GRID)
    ax.tick_params(colors=style.MUTED, labelsize=9)
    ax.set_xlabel("property the correction buys  ($\\Delta$GRAVY, corrected $-$ naive)",
                  color=style.INK, fontsize=10)
    ax.set_ylabel("what it costs in foldability  ($\\Delta$pLDDT)",
                  color=style.INK, fontsize=10)
    fig.legend(handles=[Line2D([], [], color=col, marker="o", ms=7, lw=1.3,
                               label="one edit budget, paired; bars are 95% CI")],
               loc="lower center", bbox_to_anchor=(0.5, -0.004), frameon=False,
               fontsize=8.5, labelcolor=style.INK)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = Path(args.out or f"docs/figures/so3_dominance_5.2{args.suffix}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, facecolor=style.SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
