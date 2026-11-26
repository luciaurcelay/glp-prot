#!/usr/bin/env python
"""Figure for §59: the correction's dose curve, and the three rules that share one dose.

Drawn by `analyze_targeted_correction.py` (which owns every number and prints the paired
tests); this file only lays them out. Three panels, all at the top alpha, gated rows:

  (a) steering-attributable property change against correction dose m
  (b) pLDDT against the same m
  (c) the two axes against each other, with the chord between the m=0 and m=T ends

The panels state what is plotted. Whether a point sitting on the chord in (c) counts as
a discard is §43's rule and belongs in the caption, not in the PNG.

Error bars are a per-arm bootstrap over that arm's own init proteins, so they are NOT
the intervals the paired contrasts use -- a between-arm difference is paired on the
proteins and is tighter than two absolute bars suggest. Read significance off the
printed contrasts. An arm whose cell did not finish is drawn with an open marker and its
n in the label.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from glp_plm.experiments import style

#: Marker/colour per dose rule. The two chord ends share the neutral reference colour,
#: because they are the baseline the m=3 rules are read against, not candidates.
LOOK = {
    "no correction (naive + random)":     (style.BASELINE,     "o", "m=0 (no correction)"),
    "all corrected (random mask)":        (style.BASELINE,     "s", "m=T (all corrected)"),
    "m=3 off-manifold sites":             (style.PURPLE_DARK,  "^", "m=3 off-manifold"),
    "m=3 on-manifold sites":              (style.PURPLE_LIGHT, "v", "m=3 on-manifold"),
    "m=3 random sites (dose control)":    (style.ORANGE_MID,   "D", "m=3 random (dose control)"),
}


def _boot(p: pd.DataFrame, metric: str, n_boot: int, seed: int) -> Tuple[float, float, float]:
    x = p[metric].to_numpy(float)
    x = x[np.isfinite(x)]
    if not len(x):
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = np.array([np.mean(x[rng.integers(0, len(x), len(x))]) for _ in range(n_boot)])
    lo, hi = np.percentile(draws, (2.5, 97.5))
    return float(np.mean(x)), float(lo), float(hi)


def draw(args, figure_data: Dict[Tuple[float, str], Dict[str, pd.DataFrame]],
         arms_spec: List[Tuple[str, str, str, bool, Optional[int]]],
         m_full: int = 13) -> None:
    """`m_full` is T at this cell -- the proportional r10 x 10% cell masks ceil(0.1*L)
    positions, which is ~13 at the gravy held-out median L=134. It is the x position of
    the `all` end only; nothing is computed from it."""
    alpha = max(a for a, tag in figure_data if tag == "gated")
    arms = figure_data[(alpha, "gated")]
    n_max = max((len(p) for p in arms.values()), default=0)

    doses = {label: (0 if m == 0 else (m_full if m is None else m))
             for label, _r, _s, _c, m in arms_spec}

    style.apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
    ax_eff, ax_fold, ax_plane = axes

    # The three rules that share a dose land on one x, so panels (a)/(b) would draw them
    # on top of each other. Spread them by a fraction of the m axis; the tick stays at
    # the true m, and nothing is computed from the offset.
    at_dose: Dict[int, int] = {}
    for label in arms:
        at_dose[doses[label]] = at_dose.get(doses[label], 0) + 1
    seen: Dict[int, int] = {}

    pts = {}
    for label, p in arms.items():
        c, mk, short = LOOK[label]
        partial = len(p) < n_max
        d0 = doses[label]
        k = seen[d0] = seen.get(d0, 0)
        jitter = (k - (at_dose[d0] - 1) / 2) * 1.0
        pts[label] = {
            "x": d0 + jitter, "c": c, "mk": mk, "partial": partial,
            "short": short + (f"  (n={len(p)})" if partial else ""),
            "eff": _boot(p, "eff", args.boot, args.seed),
            "plddt": _boot(p, "plddt", args.boot, args.seed),
        }

    for ax, key, ylab in ((ax_eff, "eff",
                           f"steering-attributable Δ{args.property}"),
                          (ax_fold, "plddt", "pLDDT (clean rows)")):
        for label, d in pts.items():
            m, lo, hi = d[key]
            ax.errorbar(d["x"], m, yerr=[[m - lo], [hi - m]], color=d["c"],
                        marker=d["mk"], markersize=8, capsize=3, lw=1.2,
                        markerfacecolor="none" if d["partial"] else d["c"],
                        label=d["short"] if ax is ax_eff else None, zorder=3)
        ends = [pts[k] for k in ("no correction (naive + random)",
                                 "all corrected (random mask)") if k in pts]
        if len(ends) == 2:
            ax.plot([ends[0]["x"], ends[1]["x"]], [ends[0][key][0], ends[1][key][0]],
                    color=style.BASELINE, ls="--", lw=1.0, zorder=1)
        ax.set_xlabel("correction dose m (positions repaired of T≈%d masked)" % m_full)
        ax.set_ylabel(ylab)
        ax.set_xticks(sorted(set(doses.values())))

    ax_eff.set_title(f"(a) property change vs dose  (α={alpha:g})", loc="left")
    ax_fold.set_title(f"(b) foldability vs dose  (α={alpha:g})", loc="left")

    for label, d in pts.items():
        e, elo, ehi = d["eff"]
        f, flo, fhi = d["plddt"]
        ax_plane.errorbar(e, f, xerr=[[e - elo], [ehi - e]],
                          yerr=[[f - flo], [fhi - f]], color=d["c"], marker=d["mk"],
                          markersize=8, capsize=3, lw=1.2,
                          markerfacecolor="none" if d["partial"] else d["c"], zorder=3)
    ends = [pts[k] for k in ("no correction (naive + random)",
                             "all corrected (random mask)") if k in pts]
    if len(ends) == 2:
        ax_plane.plot([ends[0]["eff"][0], ends[1]["eff"][0]],
                      [ends[0]["plddt"][0], ends[1]["plddt"][0]],
                      color=style.BASELINE, ls="--", lw=1.0, zorder=1,
                      label="chord m=0 → m=T")
        ax_plane.legend(frameon=False, fontsize=8, loc="best")
    ax_plane.set_xlabel(f"steering-attributable Δ{args.property}")
    ax_plane.set_ylabel("pLDDT (clean rows)")
    ax_plane.set_title(f"(c) both axes, with the dose chord  (α={alpha:g})", loc="left")

    ax_eff.legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle(
        f"Targeted correction at matched dose — {args.property}, "
        f"{args.cell}{args.name_tag}, gated rows; bars are per-arm bootstraps "
        f"(between-arm tests are paired and printed)", fontsize=9, y=1.0)
    fig.tight_layout()
    style.save_fig(fig, args.out)
    print(f"\nwrote {args.out}")
