#!/usr/bin/env python
"""The CORRECTION alone, at matched efficacy: one forest plot over three instruments.

The question this draws is not GPS-0's. GPS-0 is a conjunction of two halves, and the
site-selection half does not transfer to ESM-2-650M (steering_history.md §56, §57). What
is left if the method is defined as **the correction alone** is this contrast:

    corrected minus naive, inside ONE selection rule (uniform random), with the property
    change held fixed -- OLS of the fold metric on efficacy + an arm dummy, bootstrapped
    coherently over the held-out starting proteins.

Three instruments are drawn because they disagree, and the disagreement is the point:

  * **8M, full 9-cell budget grid** -- the estimator as designed. The cells span a range
    of efficacy, which is what a common-slope matched-efficacy fit needs.
  * **8M, 3-cell constant-budget diagonal** (4x8, 8x4, 16x2 = 32 edits) -- the same cells
    that exist at 650M, on the host where the full grid finds an effect. This row is the
    POWER CONTROL: if it is null here, a null at 650M is uninformative.
  * **650M, 3-cell diagonal** -- everything on disk at that host as of 2026-11-23.

Two estimates per instrument. `raw` is the headline. `+comp` adds the cell's mean
composition distance as a second covariate, which §39's decision rule requires because
pLDDT rewards compositionally skewed output (CLAUDE.md finding 3); it is a control, not a
bigger version of the same number, and the two are drawn as separate markers rather than
one with a correction applied.

Nothing here defines the estimator, the gate or the bootstrap: all three are imported
from `plot_hre_matched_efficacy`, which the 8M results already use.

Usage:
    python scripts/plots/plot_correction_matched_efficacy.py
    python scripts/plots/plot_correction_matched_efficacy.py --n-boot 2000 \
        --out docs/figures/correction_matched_efficacy.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import _bootstrap  # noqa: F401

from glp_plm.experiments import style
import plot_hre_matched_efficacy as H

#: (label, steer-root, name-tag, cells). Order is top-to-bottom on the figure.
DIAGONAL = [(4, 8), (8, 4), (16, 2)]
FULL = [(4, 2), (4, 4), (4, 8), (8, 2), (8, 4), (8, 8), (16, 2), (16, 4), (16, 8)]
#: The alpha sweep as an instrument. The budget grid spans efficacy by changing HOW MUCH
#: is rewritten, so the arm dummy is estimated across cells that differ in edit count --
#: the common-slope fit has to carry that. The seven-alpha cells span the same efficacy
#: range by changing only the PUSH, at one fixed budget (R8xT4), so budget is held
#: constant by construction and the dummy answers the matched-efficacy question without
#: it. alpha=0 is excluded: both arms are zero there by the definition of the attributable
#: statistic, so it is a replicated origin, not a point of the sweep.
ONE_CELL = [(8, 4)]
A7_ALPHAS = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0)

#: (label, steer root, name tag, cells, alphas or None for the CLI's)
INSTRUMENTS = [
    ("ESM-2-8M\nfull 9-cell grid", None, "", FULL, None),
    ("ESM-2-8M\n3-cell diagonal\n(power control)", None, "", DIAGONAL, None),
    ("ESM-2-650M\n3-cell diagonal", "runs/esm650m_100m_4096_d24_steer", "_650m", DIAGONAL, None),
    # Appears automatically once chain_logs/chain_me650_randomgrid.sh has folded its six
    # cells; until then it is skipped with a note rather than drawn as a null.
    ("ESM-2-650M\nfull 9-cell grid", "runs/esm650m_100m_4096_d24_steer", "_650m", FULL, None),
    ("ESM-2-8M - prior 500M\n6-alpha sweep, R8xT4", None, "_a7", ONE_CELL, A7_ALPHAS),
    ("ESM-2-8M - prior 1B\n6-alpha sweep, R8xT4",
     "runs/esm8m_1b_stream_d24_steer", "_8m1b_a7", ONE_CELL, A7_ALPHAS),
    ("ESM-2-650M - prior 100M\n6-alpha sweep, R8xT4",
     "runs/esm650m_100m_4096_d24_steer", "_650m_a7", ONE_CELL, A7_ALPHAS),
    ("ESM-2-650M - prior 1B\n6-alpha sweep, R8xT4",
     "runs/esm650m_1b_stream_d24_steer", "_650m1b_a7", ONE_CELL, A7_ALPHAS),
]
RULE = "random"


def estimate(steer_root, name_tag, cells, metric, alphas, n_boot, seed):
    """(raw, +comp) median and 95% interval for the arm contrast, or None if no cells."""
    H.STEER_ROOT = Path(steer_root) if steer_root else Path(
        "runs/uniref50_500m_4096_d24_steering")
    H.NAME_TAG = name_tag
    H.CELLS[:] = list(cells)
    data, comp, inits = H.load(metric, alphas)
    inits = sorted(inits)
    if not inits or not data.get(RULE):
        return None
    # Every cell asked for must be present: a frontier or a common-slope fit over a
    # SUBSET of the requested grid is a different instrument with the same label, which
    # is the one mistake this figure exists to avoid.
    have = {(k, t) for (k, t, _a) in data[RULE]}
    missing = [c for c in cells if c not in have]
    b = H.bootstrap(data, comp, inits, n_boot, seed, arm_rule=RULE)
    out = {"n_inits": len(inits), "missing": missing}
    for key, tag in (("arm_reg", "raw"), ("arm_reg_c", "+comp")):
        out[tag] = H.ci(b[key]) if b[key] else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", default="1,5")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/figures/correction_matched_efficacy.png")
    args = ap.parse_args()

    alphas = tuple(float(a) for a in args.alphas.split(","))
    H.PROP = "gravy"
    H.DELTA_COL = "delta_gravy"

    metrics = [("plddt", "pLDDT"), ("ptm", "pTM")]
    results = {}
    for metric, _ in metrics:
        for label, root, tag, cells, own_alphas in INSTRUMENTS:
            r = estimate(root, tag, cells, metric, own_alphas or alphas,
                         args.n_boot, args.seed)
            results[(metric, label)] = r
            if r is None:
                print(f"  {metric:>6} {label.replace(chr(10), ' '):<48} no cells on disk")
                continue
            if r["missing"]:
                print(f"  {metric:>6} {label.replace(chr(10), ' '):<48} "
                      f"INCOMPLETE, missing {r['missing']} -- skipped")
                results[(metric, label)] = None
                continue
            for tag2 in ("raw", "+comp"):
                v = r[tag2]
                if v:
                    print(f"  {metric:>6} {label.replace(chr(10), ' '):<48} "
                          f"{tag2:>6} {v[0]:+8.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"
                          f"  n_inits={r['n_inits']}")

    drawn = [lab for (lab, *_rest) in INSTRUMENTS
             if any(results.get((m, lab)) for m, _ in metrics)]
    if not drawn:
        raise SystemExit("nothing to draw")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 0.95 * len(drawn) + 2.1), sharey=True)
    fig.patch.set_facecolor(style.SURFACE)
    offs = {"raw": +0.13, "+comp": -0.13}
    cols = {"raw": style.PURPLE_DARK, "+comp": style.MUTED}

    for ax, (metric, mlab) in zip(axes, metrics):
        ax.set_facecolor(style.SURFACE)
        ax.axvline(0, color=style.BASELINE, lw=1.1, zorder=1)
        for i, label in enumerate(drawn):
            y = len(drawn) - 1 - i
            r = results.get((metric, label))
            if r is None:
                ax.text(0.02, y, "not measured", transform=ax.get_yaxis_transform(),
                        va="center", fontsize=7, color=style.MUTED, style="italic")
                continue
            for tag in ("raw", "+comp"):
                v = r[tag]
                if not v:
                    continue
                m, lo, hi = v
                sig = (lo > 0) == (hi > 0)
                ax.plot([lo, hi], [y + offs[tag]] * 2, color=cols[tag],
                        lw=2.0 if tag == "raw" else 1.3, solid_capstyle="round", zorder=3)
                ax.plot([m], [y + offs[tag]], "o" if sig else "o",
                        ms=6.0 if tag == "raw" else 4.5,
                        color=cols[tag] if sig else style.SURFACE,
                        markeredgecolor=cols[tag], markeredgewidth=1.4, zorder=4)
        ax.set_yticks(range(len(drawn)))
        ax.set_yticklabels(list(reversed(drawn)), fontsize=7.5, color=style.INK)
        ax.set_xlabel(f"corrected − naive {mlab} at matched efficacy",
                      fontsize=8, color=style.SECONDARY)
        ax.tick_params(axis="x", labelsize=7.5, colors=style.MUTED)
        ax.grid(axis="x", color=style.GRID, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(style.GRID)

    handles = [
        plt.Line2D([], [], color=cols["raw"], marker="o", lw=2.0, ms=6,
                   label="raw (efficacy held fixed)"),
        plt.Line2D([], [], color=cols["+comp"], marker="o", lw=1.3, ms=4.5,
                   label="+comp (efficacy and composition held fixed)"),
        plt.Line2D([], [], color=style.MUTED, marker="o", lw=0, ms=5,
                   markerfacecolor=style.SURFACE, label="hollow = interval covers zero"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               fontsize=7.5, bbox_to_anchor=(0.5, 0.005))
    # States what is plotted, not what it means (CLAUDE.md): the reading of the power
    # control belongs in the caption.
    fig.suptitle("The correction at matched efficacy, within uniform-random site selection\n"
                 "gravy; alphas 1 and 5; degenerate rows gated; "
                 f"bootstrap over held-out starts (n={args.n_boot})",
                 fontsize=9, color=style.INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.90))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=style.SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
