#!/usr/bin/env python
"""Which masking rule folds better at the SAME property change, in Huang et al.'s regime.

The question this figure exists for: their Algorithm 1 ranks sites by cosine similarity to
the steering vector (`relatedness`); ours ranks them by the prior's own per-position
diffusion loss (`off_manifold`). Until now the two had never been compared to each other --
SS28/SS29 measured ours against uniform random only, and the negative verdicts on theirs
(SS13.7, SS17.3) were all measured at 3-12x their published edit budget. This plots them on
one axis at their budget: R x T = {4,8,16} x {2,4,8} sites, where R=8 x T=4 is the cell
their paper uses for thermostability.

Reading it: a rule is better if its curve sits HIGHER at the same x. x is the
steering-attributable up-down divergence at alpha=5 (each row differenced against its own
arm's alpha=0 run, per CLAUDE.md finding 1 -- never the raw corrected-vs-naive gap), y is
clean-row pLDDT, and degenerate rows are excluded by the shared gate, never by a local
copy of it. Both quantities are from the corrected arm.

What the figure does NOT say, and the caption must: pTM does not move between the two
rules (+0.003 at R8xT4, p=0.12), so the separation here is pLDDT-only, and those two
metrics have disagreed before in this project. Composition is printed to stdout beside
each cell for the same reason -- a rule that folds better by wrecking composition is the
known failure mode, not a result.

Usage:
    python scripts/plot_huang_regime.py
    python scripts/plot_huang_regime.py --out docs/figures/huang_regime.png
"""
from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import _bootstrap  # noqa: F401

from glp_plm.experiments import style
from glp_plm.eval.steering_properties import is_degenerate_row

STEER_ROOT = Path("runs/uniref50_500m_4096_d24_steering")
CELLS = [(4, 2), (4, 4), (4, 8), (8, 2), (8, 4), (8, 8), (16, 2), (16, 4), (16, 8)]
PUBLISHED = (8, 4)          # Huang et al. SS4.2.1, thermostability

#: Fixed hue per RULE, never per rank, so adding the composite cannot repaint the others.
#: Checked for separation rather than eyeballed: every pair clears the normal-vision floor
#: (16.8-26.5 OKLab dE x100) and deuteranope/protanope simulation (16.5-28.4). Marker shape
#: and the end-of-line label carry identity too, so the figure never relies on hue alone.
RULES = [
    ("relatedness", "relatedness (Huang)", style.ORANGE_MID, "o"),
    ("off_manifold", "off-manifold (prior)", style.PURPLE_DARK, "s"),
    ("composite", "composite", style.PURPLE_LIGHT, "^"),
]


def cell_stats(rule: str, k: int, t: int) -> Optional[Dict[str, float]]:
    """(efficacy, clean pLDDT, composition) for one cell's corrected arm, or None."""
    d = STEER_ROOT / f"steering_diffmean_hydro_hre_{rule}_gravy_r{k}_t{t}_n20"
    gen, fold = d / "expB_diffmean_gravy.csv", d / "fold_confidence.csv"
    if not (gen.exists() and fold.exists()):
        return None
    rows = list(csv.DictReader(gen.open()))
    conf = {(r["sample_id"], r.get("direction") or "up",
             round(float(r["alpha"]), 4), r["corrected"]): r
            for r in csv.DictReader(fold.open())}

    base = {(r["init_sequence_id"], r["direction"], r["corrected"]): float(r["delta_gravy"])
            for r in rows if float(r["alpha"]) == 0.0}
    per: Dict[str, list] = {}
    plddt, comp = [], []
    for r in rows:
        if r["corrected"] != "True" or float(r["alpha"]) != 5.0:
            continue
        b = base.get((r["init_sequence_id"], r["direction"], "True"))
        if b is not None:
            per.setdefault(r["direction"], []).append(float(r["delta_gravy"]) - b)
        if is_degenerate_row(r):
            continue
        hit = conf.get((r["sample_id"], r.get("direction") or "up", 5.0, "True"))
        if hit and hit.get("plddt"):
            plddt.append(float(hit["plddt"]))
            comp.append(float(r["composition_distance"]))
    if "up" not in per or "down" not in per or not plddt:
        return None
    return {"eff": statistics.fmean(per["up"]) - statistics.fmean(per["down"]),
            "plddt": statistics.fmean(plddt), "comp": statistics.fmean(comp),
            "n": len(plddt)}


def natural_plddt() -> Optional[float]:
    d = STEER_ROOT / "natural_starts_hydro"
    gen = next(iter(sorted(d.glob("natural_starts.csv"))), None)
    fold = d / "fold_confidence.csv"
    if not gen or not fold.exists():
        return None
    rows = list(csv.DictReader(gen.open()))
    conf = {r["sample_id"]: r for r in csv.DictReader(fold.open())}
    vals = [float(conf[r["sample_id"]]["plddt"]) for r in rows
            if r["sample_id"] in conf and conf[r["sample_id"]].get("plddt")
            and not is_degenerate_row(r)]
    return statistics.fmean(vals) if vals else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/figures/huang_regime.png")
    args = ap.parse_args()

    data: Dict[str, Dict[Tuple[int, int], Dict[str, float]]] = {}
    for rule, _, _, _ in RULES:
        got = {(k, t): s for (k, t) in CELLS if (s := cell_stats(rule, k, t))}
        if got:
            data[rule] = got
        missing = [f"{k}x{t}" for (k, t) in CELLS if (k, t) not in got]
        print(f"{rule:>13}: {len(got)}/{len(CELLS)} cells"
              + (f"   missing: {' '.join(missing)}" if missing else ""))
    if not data:
        raise SystemExit("no folded cells for any rule -- nothing to plot")

    print(f"\n{'rule':>13} {'cell':>7} {'eff':>8} {'pLDDT':>7} {'comp':>6} {'n':>5}")
    for rule, _, _, _ in RULES:
        for (k, t), s in sorted(data.get(rule, {}).items(), key=lambda kv: kv[1]["eff"]):
            mark = "  <- published cell" if (k, t) == PUBLISHED else ""
            print(f"{rule:>13} {f'R{k}xT{t}':>7} {s['eff']:+8.3f} {s['plddt']:7.1f} "
                  f"{s['comp']:6.1f} {s['n']:5d}{mark}")

    # The composition cut, from the loaded cells rather than a constant, so it cannot
    # drift away from the data it is drawn over. Same rule as matched_efficacy.png.
    comps = [s["comp"] for r in data.values() for s in r.values()]
    cut = statistics.median(comps) + 6.0
    print(f"\ncomposition cut = median + 6pp = {cut:.1f}pp; "
          f"{sum(c > cut for c in comps)} of {len(comps)} cells over it (drawn hollow)")

    style.apply_style()
    plt.rcParams.update({"font.size": 7.5})
    fig, ax = plt.subplots(figsize=(3.4, 2.6), facecolor=style.SURFACE)
    ax.set_facecolor(style.SURFACE)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(style.GRID)

    nat = natural_plddt()
    if nat:
        ax.axhline(nat, color=style.BASELINE, lw=1.0, ls="--", zorder=1)
        ax.text(0.01, nat - 1.2, f"natural starts ({nat:.0f})", color=style.SECONDARY,
                fontsize=6.5, va="top", ha="left", transform=ax.get_yaxis_transform())

    for rule, label, col, marker in RULES:
        pts = sorted(data.get(rule, {}).items(), key=lambda kv: kv[1]["eff"])
        if not pts:
            continue
        xs = [s["eff"] for _, s in pts]
        ys = [s["plddt"] for _, s in pts]
        ax.plot(xs, ys, color=col, lw=1.6, zorder=3, label=label, alpha=0.85)
        # A cell over the composition cut is drawn hollow. Without it the right-hand
        # upturn reads as a rule recovering its foldability, when it is the known
        # failure mode: pLDDT rewards compositionally skewed output, so the cells that
        # wreck composition score HIGH. This states which cells those are; whether the
        # upturn means anything is for the caption.
        filled = [i for i, (_, s) in enumerate(pts) if s["comp"] <= cut]
        hollow = [i for i, (_, s) in enumerate(pts) if s["comp"] > cut]
        if filled:
            ax.scatter([xs[i] for i in filled], [ys[i] for i in filled], s=22, color=col,
                       marker=marker, zorder=4, edgecolors=style.SURFACE, linewidths=1.0)
        if hollow:
            ax.scatter([xs[i] for i in hollow], [ys[i] for i in hollow], s=26,
                       facecolors=style.SURFACE, edgecolors=col, marker=marker,
                       linewidths=1.2, zorder=4)
        for i, ((k, t), s) in enumerate(pts):
            if (k, t) == PUBLISHED:
                ax.scatter([s["eff"]], [s["plddt"]], s=95, facecolors="none",
                           edgecolors=col, linewidths=1.4, zorder=5)
                # Label below the lower curve and above the upper one, so neither
                # annotation lands on top of a line.
                dy = 9 if s["plddt"] > 64 else -15
                ax.annotate(f"R{k}$\\times$T{t}", (s["eff"], s["plddt"]),
                            textcoords="offset points", xytext=(7, dy),
                            color=col, fontsize=6.5, fontweight="bold")

    ax.set_xlabel("property change  ($\\Delta$GRAVY, up $-$ down, $\\alpha{=}5$)",
                  color=style.INK, fontsize=7.5, labelpad=3)
    ax.set_ylabel("fold confidence (pLDDT)", color=style.INK, fontsize=7.5, labelpad=2)
    ax.tick_params(colors=style.MUTED, labelsize=7)
    ax.legend(frameon=False, fontsize=7, labelcolor=style.SECONDARY, loc="upper right")
    fig.tight_layout(pad=0.3)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=400, facecolor=style.SURFACE, bbox_inches="tight")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
