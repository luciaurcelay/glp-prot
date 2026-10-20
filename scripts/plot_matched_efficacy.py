#!/usr/bin/env python
"""The prior's case, at MATCHED efficacy: the comparison a method claim needs.

Every arm-vs-arm number in the grid figures compares the two arms at a matched
SETTING (same rounds, same mask, same alpha). That is the wrong comparison for a claim
about the method, because the naive arm has knobs too -- it can buy more property gain
by spending more coverage. The question that decides whether the prior earns its place
is: at the SAME property gain, which arm folds better?

Panel A answers it. Every (cell, alpha) operating point is a point in
(property gain, foldability); each arm's Pareto frontier is the best foldability it
can reach at or above a given gain; the two frontiers are plotted against each other
with a bootstrap band.

Panel B is the mechanism, and it is what makes the result explicable rather than
lucky: the corrected arm reaches a given gain at roughly HALF the coverage. Since
foldability is governed by the edit budget (the whole point of the coverage figure),
spending half of it is what folding better is made of. The prior does not protect the
protein; it lets you touch it less for the same effect.

Two things this figure must not hide, both drawn rather than dropped:

  * The frontier is a MAX over ~24 noisy cell means, which is biased upward and not
    necessarily equally for the two arms. The band comes from resampling the 20
    held-out starting proteins (shared across every cell, so a resample perturbs both
    arms coherently) and recomputing each arm's whole frontier inside the resample.
    Where the band crosses zero the result is NOT established, and the panel says so
    on the axis instead of in a caption someone will drop.
  * Two operating points are excluded for wrecked composition (>median+6pp from the
    natural amino-acid distribution) and BOTH are corrected-arm. The prior also
    creates that failure mode at high coverage. They are annotated, not silently
    filtered.

With 20 inits the high-gain levels are underpowered; that is a statement about n, not
about the method, and the figure shows it as a widening band.

Usage:
    python scripts/plot_matched_efficacy.py \
        --out docs/figures/matched_efficacy.png
"""
from __future__ import annotations

import argparse
import random
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import _bootstrap  # noqa: F401

from analyze_rounds_mask_grid import AUTO_CELLS, STEER_ROOT, load_cell, truthy
from glp_plm.eval.steering_properties import is_degenerate_sequence

NAIVE, CORR = "#2a78d6", "#c2521f"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#d9d8d4", "#fcfcfb"
FLAG_MARGIN = 6.0


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)


def load(alphas):
    """cell -> alpha -> arm -> {init: {up/down deltas, plddts}}, plus per-point extras."""
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    comp, cover = {}, {}
    for (k, f), leaf in sorted(AUTO_CELLS.items()):
        d = STEER_ROOT / leaf
        if not d.is_dir():
            continue
        rows = load_cell(d)
        if not rows or "delta_gravy" not in rows[0]:
            continue
        tag = f"{k}x{f*100:g}%"
        cover[tag] = 1.0 - (1.0 - f) ** k
        base = {(r["init_sequence_id"], r["direction"], truthy(r["corrected"])):
                float(r["delta_gravy"]) for r in rows if float(r["alpha"]) == 0.0}
        for r in rows:
            a = float(r["alpha"])
            if a not in alphas or is_degenerate_sequence(r["sequence"]):
                continue
            arm = truthy(r["corrected"])
            if (r["init_sequence_id"], r["direction"], arm) not in base:
                continue
            slot = data[tag][a][arm].setdefault(
                r["init_sequence_id"], {"up": [], "down": [], "pl": []})
            slot[r["direction"]].append(
                float(r["delta_gravy"])
                - base[(r["init_sequence_id"], r["direction"], arm)])
            if r["_plddt"]:
                slot["pl"].append(float(r["_plddt"]))
            if r.get("composition_distance"):
                comp.setdefault((tag, a, arm), []).append(
                    float(r["composition_distance"]))
    return data, {k: statistics.mean(v) for k, v in comp.items()}, cover


def cell_stats(d, sample):
    up, dn, pl = [], [], []
    for i in sample:
        s = d.get(i)
        if s:
            up += s["up"]; dn += s["down"]; pl += s["pl"]
    if not up or not dn or not pl:
        return None
    return statistics.mean(up) - statistics.mean(dn), statistics.mean(pl)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", default="1,5")
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--out", default="docs/figures/matched_efficacy.png")
    args = ap.parse_args()
    random.seed(0)

    alphas = tuple(float(a) for a in args.alphas.split(","))
    data, comp, cover = load(alphas)
    cut = statistics.median(comp.values()) + FLAG_MARGIN
    inits = sorted({i for t in data for a in data[t] for arm in data[t][a]
                    for i in data[t][a][arm]})
    # (tag, alpha, arm) for every point that survives the composition gate.
    keys = [(t, a, arm) for t in data for a in alphas
            for arm in data[t].get(a, {}) if comp.get((t, a, arm), 0) <= cut]
    excluded = [(t, a, arm) for t in data for a in alphas
                for arm in data[t].get(a, {}) if comp.get((t, a, arm), 0) > cut]
    print(f"{len(data)} cells, {len(inits)} inits, cut {cut:.1f}pp, "
          f"{len(keys)} points, {len(excluded)} excluded: "
          + ", ".join(f"{t} a{a:g} {'corr' if arm else 'naive'}"
                      for t, a, arm in excluded))

    levels = [0.2 + 0.05 * i for i in range(22)]      # 0.20 .. 1.25

    def frontiers(sample):
        """{arm: [best pLDDT at each level]} for one (re)sample of inits."""
        stats = {k: cell_stats(data[k[0]][k[1]][k[2]], sample) for k in keys}
        out = {}
        for arm in (False, True):
            pts = [s for k, s in stats.items() if k[2] == arm and s]
            out[arm] = [max((p for g, p in pts if g >= L), default=None)
                        for L in levels]
        return out

    obs = frontiers(inits)
    boot = [frontiers([random.choice(inits) for _ in inits])
            for _ in range(args.n_boot)]

    # Per level: the bootstrap distribution of the GAP, and of each arm's frontier.
    band = {arm: ([], []) for arm in (False, True)}
    gap_lo, gap_hi, established = [], [], []
    for i, _ in enumerate(levels):
        for arm in (False, True):
            vals = sorted(b[arm][i] for b in boot if b[arm][i] is not None)
            if vals:
                band[arm][0].append(vals[int(0.025 * (len(vals) - 1))])
                band[arm][1].append(vals[int(0.975 * (len(vals) - 1))])
            else:
                band[arm][0].append(None); band[arm][1].append(None)
        gaps = sorted(b[True][i] - b[False][i] for b in boot
                      if b[True][i] is not None and b[False][i] is not None)
        if gaps:
            lo, hi = gaps[int(0.025 * (len(gaps) - 1))], gaps[int(0.975 * (len(gaps) - 1))]
        else:
            lo = hi = None
        gap_lo.append(lo); gap_hi.append(hi)
        established.append(lo is not None and lo > 0)

    fig, (axA, axB) = plt.subplots(2, 1, figsize=(10.0, 7.6), sharex=True,
                                   facecolor=SURFACE,
                                   gridspec_kw={"hspace": 0.14, "height_ratios": [1.5, 1]})
    for ax in (axA, axB):
        style(ax)

    # --- A: the two frontiers ------------------------------------------------
    for arm, color, name in ((False, NAIVE, "naive (no prior)"),
                             (True, CORR, "corrected (GLP prior)")):
        xs = [L for L, v in zip(levels, obs[arm]) if v is not None]
        ys = [v for v in obs[arm] if v is not None]
        lo = [v for v, o in zip(band[arm][0], obs[arm]) if o is not None]
        hi = [v for v, o in zip(band[arm][1], obs[arm]) if o is not None]
        if lo and all(v is not None for v in lo):
            axA.fill_between(xs, lo, hi, color=color, alpha=0.13, lw=0, zorder=2)
        axA.plot(xs, ys, color=color, lw=2.6 if arm else 1.9,
                 marker="o", ms=5.0, mec=color, mew=1.4,
                 markerfacecolor=color if arm else SURFACE, zorder=4, label=name)
        if xs:
            axA.annotate(name, (xs[-1], ys[-1]), textcoords="offset points",
                         xytext=(8, 0), color=color, fontsize=9, fontweight="bold",
                         va="center")
    # Shade the stretch where the bootstrap gap stays above zero.
    run = [L for L, ok in zip(levels, established) if ok]
    if run:
        axA.axvspan(min(run), max(run), color="#1baf7a", alpha=0.07, lw=0, zorder=1)
        axA.text(statistics.mean([min(run), max(run)]), axA.get_ylim()[0],
                 "gap CI excludes 0", color="#13815a", fontsize=8.5,
                 ha="center", va="bottom")
    axA.set_ylabel("foldability reachable\n(best clean pLDDT, %)",
                   color=INK, fontsize=10)
    axA.set_title("A  At the same property gain, the prior folds better — "
                  "in the low-gain regime only",
                  color=INK, fontsize=11.5, loc="left")

    # --- B: the mechanism ----------------------------------------------------
    for arm, color, name in ((False, NAIVE, "naive"), (True, CORR, "corrected")):
        xs, ys = [], []
        for L in levels:
            cands = [cover[t] * 100 for (t, a, ar) in keys if ar == arm
                     and (cell_stats(data[t][a][ar], inits) or (0, 0))[0] >= L]
            if cands:
                xs.append(L); ys.append(min(cands))
        axB.plot(xs, ys, color=color, lw=2.6 if arm else 1.9, marker="o", ms=5.0,
                 mec=color, mew=1.4,
                 markerfacecolor=color if arm else SURFACE, zorder=3)
        if xs:
            axB.annotate(name, (xs[-1], ys[-1]), textcoords="offset points",
                         xytext=(8, 0), color=color, fontsize=9, fontweight="bold",
                         va="center")
    axB.set_ylabel("coverage NEEDED\n(min % of residues rewritten)",
                   color=INK, fontsize=10)
    axB.set_xlabel("property gain required (Δgravy divergence, up minus down)",
                   color=INK, fontsize=10)
    axB.set_title("B  Why: the prior reaches the same gain at about half the "
                  "edit budget", color=INK, fontsize=11.5, loc="left")

    # Counted from the data, never written by hand: an earlier draft of this line said
    # "both corrected-arm" and went stale the moment the point set changed.
    n_corr = sum(1 for *_, arm in excluded if arm)
    # The enumeration of which points were dropped goes to stdout, not into the title:
    # inline it stretched the figure to 2890px and squashed both panels.
    note = ("%d operating points excluded for wrecked composition (>%.0fpp from "
            "natural), %d of them corrected-arm"
            % (len(excluded), cut, n_corr))
    fig.suptitle("Does the GLP prior earn its place? Compare at MATCHED efficacy, "
                 "not at matched settings\n"
                 "bands = 95% bootstrap over the 20 held-out starting proteins; "
                 + note,
                 color=INK, fontsize=10.5, x=0.012, ha="left", y=1.005)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    print(f"wrote {out}")
    for L, o_n, o_c, lo, hi in zip(levels, obs[False], obs[True], gap_lo, gap_hi):
        if o_n is not None and o_c is not None and abs(L * 100 % 25) < 1e-6:
            print(f"  gain>={L:.2f}: naive {o_n:.1f}  corrected {o_c:.1f}  "
                  f"gap {o_c-o_n:+.1f} [{lo:+.1f}, {hi:+.1f}]")


if __name__ == "__main__":
    main()
