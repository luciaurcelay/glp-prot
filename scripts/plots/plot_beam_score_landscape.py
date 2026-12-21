#!/usr/bin/env python
"""Every term added to the BEAM's edit score, on the beam's own cell: both axes at once.

The companion to `plot_selector_landscape.py`, and deliberately a SEPARATE figure rather
than more points on that one. Three reasons it cannot be the same panel:

  - different decoder: that landscape is masked Gibbs, these are beam cells;
  - different axis: that one varies WHERE to mask (§45.1's saturated axis), these vary the
    edit score itself, which is where §52 located the beam's efficacy ceiling;
  - different grid, and this one is decisive: `plot_nu_tradeoff.load` computes efficacy as
    the alpha=5 row differenced against alpha=0, and these cells run alpha {0, 0.257, 1}.
    There is no alpha=5 row, so that figure's own statistic is not computable here. Merging
    them would mean one x axis with two definitions inside one panel.

**Both axes are deltas against lambda=0 / mu=0, so the origin IS the criterion point.**
§41 asks a method to move property AND foldability; here that is "up and to the right of
(0,0)", read off the figure rather than argued. The reference arm is not merely co-run: at
lambda=0 the cell is byte-identical to §17.4's pilot over all 480 rows (§50), so the origin
is a known-good baseline.

**Faceted by alpha, never pooled** (§51.1 rule 1). §51 found the correction's foldability
effect changes sign with alpha at alpha~0.25-0.39 relative, and this grid straddles that
crossover: a mean over {0, 0.257, 1} is a weighted average of a cost and a benefit whose
value is set by the grid rather than by the term being plotted. alpha=0 is the leftmost
panel because it is the one to read first (§51.1 rule 2) -- there the term acts with no
steering to assist it.

**Arms stay separate** (§51.1 rule 3), as marker fill: the beam applies both the steering
and the correction inside the marginal matrix (§17.4), so its arms are not exempt from §51.

**The degeneracy gate is an outcome, printed per point, never a filter** (§13 findings 4
and 6). Foldability is computed on clean rows, and the count of rows the gate removed is
annotated, because for GPS-S in particular poly-Leu IS the failure mode by construction --
it has no prior in it.

Intervals are a coherent bootstrap over init proteins -- one resample of the init ids
applied to every arm at once -- so the contrasts against the reference are paired on
proteins and the large protein-to-protein variance cancels.

What this figure does NOT do is rank the terms by height, for the same reason the selector
landscape does not: a term that moves efficacy less should fold better, so the verdict is
the matched-efficacy comparison (§47.1), not a y-coordinate. Read this as the shape.

Usage:
    python scripts/plots/plot_beam_score_landscape.py
    python scripts/plots/plot_beam_score_landscape.py --metric ptm
"""
from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import _bootstrap  # noqa: F401

# One definition per thing (CLAUDE.md): the row loader, the sign convention, the gate and
# the pairing all come from the GPS-O analysis rather than being written again here.
from analyze_gpso_beam import ARMS, STEER, index, load
from analyze_gpsd_decoder import val
from glp_plm.experiments import style

GPSO = r"GPS-O: $\lambda\cdot$z(resid density)"
GPSS = r"GPS-S: $\mu\cdot$z(per-substitution gain)"

#: (label, run leaf, family). The reference cell is listed first and is NOT plotted as a
#: point -- it is the origin. Append-only, like the §44 registry: a label is tied to a cell.
REFERENCE = "steering_diffmean_hydro_beam_e10_gpso_identity"
ARMS_SPEC: List[Tuple[str, str, str]] = [
    (r"$\lambda$=0.5", "steering_diffmean_hydro_beam_e10_gpsresid_lam05_n10", GPSO),
    (r"$\lambda$=1",   "steering_diffmean_hydro_beam_e10_gpsresid_lam1_n10",  GPSO),
    (r"$\lambda$=2",   "steering_diffmean_hydro_beam_e10_gpsresid_lam2_n10",  GPSO),
    # GPS-S (§53), stage 1. Absent until the job lands and folds; missing cells are
    # reported and skipped rather than silently dropped.
    (r"$\mu$=1", "steering_diffmean_hydro_beam_e10_gpss_mu1_n10", GPSS),
    (r"$\mu$=2", "steering_diffmean_hydro_beam_e10_gpss_mu2_n10", GPSS),
    (r"$\mu$=4", "steering_diffmean_hydro_beam_e10_gpss_mu4_n10", GPSS),
    (r"$\mu$=8", "steering_diffmean_hydro_beam_e10_gpss_mu8_n10", GPSS),
]

#: marker per family; colour is a light->dark ramp WITHIN a family, so the knob's value is
#: readable without annotating every point. Annotations were the first version and do not
#: survive GPS-S: 7 cells x 2 arms x 3 panels is 42 labels on one figure.
FAMILY_STYLE = {
    GPSO: ((style.ORANGE_LIGHT, style.ORANGE_DARK), "o"),
    GPSS: ((style.PURPLE_LIGHT, style.PURPLE_DARK), "s"),
}


def ramp(lo: str, hi: str, i: int, n: int) -> str:
    """i-th of n colours between two house hex colours."""
    if n <= 1:
        return hi
    a = tuple(int(lo[j:j + 2], 16) for j in (1, 3, 5))
    b = tuple(int(hi[j:j + 2], 16) for j in (1, 3, 5))
    t = i / (n - 1)
    return "#" + "".join(f"{round(a[j] + (b[j] - a[j]) * t):02x}" for j in range(3))


def paired_deltas(new: Dict[Tuple, dict], base: Dict[Tuple, dict], alpha: str, arm: bool,
                  field: str, inits: Optional[Sequence[str]] = None
                  ) -> Tuple[List[float], List[str]]:
    """(delta, init) pairs for one (alpha, arm), dropping a pair when EITHER side is
    degenerate -- dropping only the degenerate side would compare clean output against
    junk and call it an effect."""
    out, who = [], []
    for k, r in new.items():
        if k[0] != alpha or k[1] != arm:
            continue
        b = base.get(k)
        if b is None or r["_degen"] or b["_degen"]:
            continue
        x = r["_signed"] if field == "_signed" else val(r, field)
        y = b["_signed"] if field == "_signed" else val(b, field)
        if x is None or y is None:
            continue
        out.append(x - y)
        who.append(k[3])
    if inits is None:
        return out, who
    by: Dict[str, List[float]] = {}
    for d, i in zip(out, who):
        by.setdefault(i, []).append(d)
    drawn = [d for i in inits for d in by.get(i, [])]
    return drawn, list(inits)


def mean(xs: Sequence[float]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="plddt", choices=["plddt", "ptm"])
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/figures/beam_score_landscape.png")
    args = ap.parse_args()
    field = "_plddt" if args.metric == "plddt" else "_ptm"
    ylab = "pLDDT" if args.metric == "plddt" else "pTM"

    base_rows = load(REFERENCE)
    if not base_rows:
        raise SystemExit(f"reference cell missing: {STEER / REFERENCE}")
    base = index(base_rows)

    present, missing = [], []
    for label, leaf, fam in ARMS_SPEC:
        rows = load(leaf)
        if rows and (STEER / leaf / "fold_confidence.csv").exists():
            present.append((label, fam, index(rows)))
        else:
            missing.append((label, leaf, "no rows" if not rows else "not folded"))

    print(f"reference: {REFERENCE}  ({len(base_rows)} rows)")
    for label, fam, idx in present:
        print(f"  plotted: {label:12s} {fam.split(':')[0]:7s} {len(idx)} rows")
    for label, leaf, why in missing:
        print(f"  SKIPPED: {label:12s} {why:12s} {leaf}")
    if not present:
        raise SystemExit("nothing to plot")

    alphas = sorted({k[0] for k in base}, key=float)
    inits = sorted({k[3] for k in base})
    rng = random.Random(args.seed)
    # One coherent resample of init ids reused for every arm and both axes, so the error
    # bars are paired on proteins (the selector landscape's convention).
    draws = [[inits[rng.randrange(len(inits))] for _ in inits] for _ in range(args.boot)]

    style.apply_style()
    fig, axes = plt.subplots(1, len(alphas), figsize=(4.6 * len(alphas), 4.5), sharey=True)
    if len(alphas) == 1:
        axes = [axes]

    # position within its own family drives the colour ramp
    fam_order: Dict[str, List[str]] = {}
    for label, fam, _ in present:
        fam_order.setdefault(fam, []).append(label)

    gated_log: List[Tuple[str, str, str, int]] = []
    for ax, alpha in zip(axes, alphas):
        for label, fam, idx in present:
            (lo, hi), marker = FAMILY_STYLE[fam]
            sibs = fam_order[fam]
            col = ramp(lo, hi, sibs.index(label), len(sibs))
            for arm_name, arm in ARMS.items():
                ex, _ = paired_deltas(idx, base, alpha, arm, "_signed")
                fy, _ = paired_deltas(idx, base, alpha, arm, field)
                mx, my = mean(ex), mean(fy)
                if mx is None or my is None:
                    continue
                bx = sorted(filter(None, (mean(paired_deltas(idx, base, alpha, arm,
                                                             "_signed", d)[0])
                                          for d in draws)))
                byv = sorted(filter(None, (mean(paired_deltas(idx, base, alpha, arm,
                                                              field, d)[0])
                                           for d in draws)))
                filled = arm
                if bx:
                    ax.plot([bx[int(.025 * len(bx))], bx[int(.975 * len(bx)) - 1]], [my, my],
                            color=col, lw=1.0, alpha=0.45, zorder=2)
                if byv:
                    ax.plot([mx, mx], [byv[int(.025 * len(byv))], byv[int(.975 * len(byv)) - 1]],
                            color=col, lw=1.0, alpha=0.45, zorder=2)
                ax.scatter([mx], [my], s=58, marker=marker, zorder=3,
                           facecolor=col if filled else "none", edgecolor=col, linewidth=1.4)
                # The gate is an outcome and has to be reported (§13 finding 6), but as a
                # printed count rather than 42 overlapping annotations: a figure states
                # what is plotted, and these counts are a property of the cells, not of
                # the plane.
                n_dropped = sum(1 for k, r in idx.items()
                                if k[0] == alpha and k[1] == arm
                                and (r["_degen"] or base.get(k, {}).get("_degen", False)))
                gated_log.append((alpha, label, arm_name, n_dropped))
        ax.axhline(0.0, color=style.BASELINE, lw=1.0, zorder=1)
        ax.axvline(0.0, color=style.BASELINE, lw=1.0, zorder=1)
        head = rf"$\alpha$={alpha}"
        if float(alpha) == 0.0:
            head += "  (no steering)"
        ax.set_title(head, fontsize=10)
        ax.set_xlabel(r"$\Delta$ property effect vs the reference arm")
    axes[0].set_ylabel(rf"$\Delta$ {ylab} vs the reference arm (clean rows)")

    handles = []
    for f in (GPSO, GPSS):
        sibs = fam_order.get(f)
        if not sibs:
            continue
        (lo, hi), marker = FAMILY_STYLE[f]
        handles.append(plt.Line2D([], [], linestyle="none", label=f.split(":")[0]))
        for i, lab in enumerate(sibs):
            c = ramp(lo, hi, i, len(sibs))
            handles.append(plt.Line2D([], [], marker=marker, color=c, linestyle="none",
                                      markerfacecolor=c, markersize=7, label=f"  {lab}"))
    handles += [plt.Line2D([], [], marker="o", color=style.MUTED, linestyle="none",
                           markerfacecolor=style.MUTED, markersize=7, label="corrected"),
                plt.Line2D([], [], marker="o", color=style.MUTED, linestyle="none",
                           markerfacecolor="none", markersize=7, label="naive")]
    axes[-1].legend(handles=handles, fontsize=7, loc="best", frameon=False,
                    handletextpad=0.6, labelspacing=0.35)

    # States what is plotted, not what it means (CLAUDE.md) -- the interpretation belongs
    # in the paper caption, and a verdict baked into a PNG has gone stale here before.
    fig.suptitle(r"Terms added to the beam's edit score (E=10, B=5): $\Delta$ property "
                 r"and $\Delta$ " + ylab + r" vs the no-term arm", fontsize=11)
    fig.text(0.5, 0.005,
             "origin = the reference arm, byte-identical to §17.4's pilot (§50). "
             "Both axes paired per (direction, init) within each alpha x arm; "
             "never pooled over alpha (§51.1). Bars are a coherent bootstrap over inits. "
             "Degenerate rows are counted, not filtered (§13).",
             ha="center", fontsize=6.5, color=style.MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    out = style.save_fig(fig, args.out)
    print("\nrows removed by the degeneracy gate (either side of a pair), per cell:")
    for alpha in alphas:
        tot = sum(n for a, _, _, n in gated_log if a == alpha)
        detail = ", ".join(f"{lab.strip()} {arm[:4]}={n}"
                           for a, lab, arm, n in gated_log if a == alpha and n)
        print(f"  alpha={alpha:<6} {tot:>3} total" + (f"   ({detail})" if detail else ""))
    print(f"\nwrote {out}")
    if missing:
        print("NOTE: the figure is incomplete — "
              + ", ".join(label for label, _, _ in missing) + " are not on disk yet.")


if __name__ == "__main__":
    main()
